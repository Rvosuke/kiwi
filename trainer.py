import math
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import datasets
import numpy as np
import torch
import wandb
from diffusers.pipelines.pipeline_utils import numpy_to_pil
from torch import nn
from torch.utils.data import DataLoader, Dataset
from transformers import Trainer, is_datasets_available, TrainerCallback
from transformers.trainer_utils import PREFIX_CHECKPOINT_DIR, SaveStrategy, speed_metrics
from transformers.utils import is_torch_xla_available
import gc

from PIL import Image
from qwen_vl_utils import process_vision_info

from auxiliary.codecs import encode_depth_flow, encode_flow
from auxiliary.utils.sea_raft import SeaRaftFlowEstimator
from trainer_utils import write_auxiliary_manifest
from utils.training_mode import resolve_world_modalities


if is_torch_xla_available():
    import torch_xla.core.xla_model as xm


class KIWITrainer(Trainer):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._flow_estimator = None

    def _get_flow_estimator(self, config):
        if self._flow_estimator is None:
            self._flow_estimator = SeaRaftFlowEstimator(
                config.sea_raft_config_path,
                config.sea_raft_checkpoint_path,
            )
        return self._flow_estimator

    def _model_config(self):
        return self.model.config

    def _prepare_auxiliary_inputs(self, config, inputs):
        _, auxiliary = resolve_world_modalities(config.training_mode)
        if auxiliary not in ("flow", "depth_flow"):
            return inputs
        source = inputs.pop("flow_source_images")
        target = inputs.pop("flow_target_images")
        depth = inputs.pop("auxiliary_depth_m") if auxiliary == "depth_flow" else None
        valid = inputs["auxiliary_target_valid"].to(dtype=torch.bool)
        if valid.ndim != 1 or valid.shape[0] != source.shape[0]:
            raise ValueError("flow auxiliary valid mask must match batch size")
        if target.shape[0] != source.shape[0] or (
            depth is not None and len(depth) != source.shape[0]
        ):
            raise ValueError("joint auxiliary inputs must match batch size")
        encoded = torch.zeros(
            source.shape[0],
            3,
            512,
            512,
            dtype=torch.float32,
            device=source.device,
        )
        if valid.any():
            flow = self._get_flow_estimator(config)(
                source[valid].float(),
                target[valid].float(),
            )
            encoded[valid] = (
                encode_flow(flow)
                if auxiliary == "flow"
                else torch.cat([
                    encode_depth_flow(
                        depth[index].float(),
                        flow[j:j + 1],
                        depth_min_m=config.depth_min_m,
                        depth_max_m=config.depth_max_m,
                    )
                    for j, index in enumerate(valid.nonzero(as_tuple=True)[0].tolist())
                ])
            )
        inputs["target_auxiliary"] = encoded
        return inputs

    def evaluate(
        self,
        eval_dataset: Optional[Union[Dataset, Dict[str, Dataset]]] = None,
        ignore_keys: Optional[List[str]] = None,
        metric_key_prefix: str = "eval",
    ) -> Dict[str, float]:
        # handle multipe eval datasets
        override = eval_dataset is not None
        eval_dataset = eval_dataset if override else self.eval_dataset
        if isinstance(eval_dataset, dict):
            metrics = {}
            for eval_dataset_name, _eval_dataset in eval_dataset.items():
                dataset_metrics = self.evaluate(
                    eval_dataset=_eval_dataset if override else eval_dataset_name,
                    ignore_keys=ignore_keys,
                    metric_key_prefix=f"{metric_key_prefix}_{eval_dataset_name}",
                )
                metrics.update(dataset_metrics)
            return metrics

        previous_eval_log_prefix = getattr(self, "_eval_image_log_prefix", None)
        self._eval_image_log_prefix = metric_key_prefix

        # memory metrics - must set up as early as possible
        self._memory_tracker.start()

        try:
            eval_dataloader = self.get_eval_dataloader(eval_dataset)
            if getattr(self, "is_fsdp_xla_v2_enabled", False):
                from transformers.trainer import tpu_spmd_dataloader

                eval_dataloader = tpu_spmd_dataloader(eval_dataloader)

            start_time = time.time()

            eval_loop = self.evaluation_loop
            output = eval_loop(
                eval_dataloader,
                description="Evaluation",
                # No point gathering the predictions if there are no metrics, otherwise we defer to
                # self.args.prediction_loss_only
                prediction_loss_only=True if self.compute_metrics is None else None,
                ignore_keys=ignore_keys,
                metric_key_prefix=metric_key_prefix,
            )

            total_batch_size = self.args.eval_batch_size * self.args.world_size
            if f"{metric_key_prefix}_jit_compilation_time" in output.metrics:
                start_time += output.metrics[f"{metric_key_prefix}_jit_compilation_time"]
            output.metrics.update(
                speed_metrics(
                    metric_key_prefix,
                    start_time,
                    num_samples=output.num_samples,
                    num_steps=math.ceil(output.num_samples / total_batch_size),
                )
            )
        finally:
            self._eval_image_log_prefix = previous_eval_log_prefix

        self.control = self.callback_handler.on_evaluate(
            self.args, self.state, self.control, output.metrics
        )

        self.log(output.metrics)

        self._memory_tracker.stop_and_update_metrics(output.metrics)

        return output.metrics

    @staticmethod
    def kiwi_eval_data_collator(features):
        batch = {}
        for k in features[0].keys():
            batch[k] = [f[k] for f in features]

        return batch

    def get_eval_dataloader(self, eval_dataset: Optional[Dataset] = None) -> DataLoader:
        if eval_dataset is None and self.eval_dataset is None:
            raise ValueError("Trainer: evaluation requires an eval_dataset.")

        # If we have persistent workers, don't do a fork bomb especially as eval datasets
        # don't change during training
        if (
            hasattr(self, "_eval_dataloader")
            and self.args.dataloader_persistent_workers
        ):
            return self.accelerator.prepare(self._eval_dataloader)
        eval_dataset = eval_dataset if eval_dataset is not None else self.eval_dataset
        if isinstance(eval_dataset, str):
            if not isinstance(self.eval_dataset, dict) or eval_dataset not in self.eval_dataset:
                raise ValueError(f"Trainer: unknown eval dataset '{eval_dataset}'.")
            eval_dataset = self.eval_dataset[eval_dataset]
        data_collator = self.kiwi_eval_data_collator

        if is_datasets_available() and isinstance(eval_dataset, datasets.Dataset):
            eval_dataset = self._remove_unused_columns(
                eval_dataset, description="evaluation"
            )
        elif isinstance(eval_dataset, torch.utils.data.Dataset):
            pass
        else:
            data_collator = self._get_collator_with_removed_columns(
                data_collator, description="evaluation"
            )

        dataloader_params = {
            "batch_size": self.args.eval_batch_size,
            "collate_fn": data_collator,
            "num_workers": self.args.dataloader_num_workers,
            "pin_memory": False,
            "persistent_workers": False,
        }

        if not isinstance(eval_dataset, torch.utils.data.IterableDataset):
            dataloader_params["sampler"] = self._get_eval_sampler(eval_dataset)
            dataloader_params["drop_last"] = self.args.dataloader_drop_last
            dataloader_params["prefetch_factor"] = self.args.dataloader_prefetch_factor

        # accelerator.free_memory() will destroy the references, so
        # we need to store the non-prepared version
        eval_dataloader = DataLoader(eval_dataset, **dataloader_params)
        if self.args.dataloader_persistent_workers:
            self._eval_dataloader = eval_dataloader

        return self.accelerator.prepare(eval_dataloader)

    def log_images(self, logs: Dict[str, float]) -> None:
        logs["step"] = self.state.global_step
        self.control = self.callback_handler.on_log(
            self.args, self.state, self.control, logs
        )

    def prediction_step(
        self,
        model: nn.Module,
        inputs: Dict[str, Union[torch.Tensor, Any]],
        prediction_loss_only: bool,
        ignore_keys: Optional[List[str]] = None,
    ) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor], Optional[torch.Tensor]]:
        if inputs.get("action_cond") is not None:
            inputs["action_cond"] = inputs["action_cond"][0][0]
        inputs = self._prepare_inputs(inputs)

        inputs['input_images'] = [
            [
                img.to(torch.float32) if isinstance(img, torch.Tensor) else img
                for img in (img_list if isinstance(img_list, list) else [img_list])
            ]
            for img_list in inputs['input_images']
        ]

        sample_kwargs = {
            "guidance_scale": 3.0,
            "image_guidance_scale": 1.5,
            "num_inference_steps": 30,
            "return_tensor": True,
            "negative_prompt": "",
        }

        with torch.no_grad():
            samples, samples_depth = model.sample_images(
                caption=inputs["caption"],
                input_images=inputs["input_images"],
                action_cond=inputs["action_cond"] if "action_cond" in inputs else None,
                current_image_index=(
                    inputs["current_image_index"] if "current_image_index" in inputs else None
                ),
                **sample_kwargs,

            )
        samples = self.accelerator.gather_for_metrics(samples)
        samples = samples.cpu().permute(0, 2, 3, 1).float().numpy()
        samples = numpy_to_pil(samples)
        log_prefix = getattr(self, "_eval_image_log_prefix", "eval")
        self.log_images({f"{log_prefix}/images": [wandb.Image(image) for image in samples]})

        _, auxiliary = resolve_world_modalities(model.config.training_mode)
        if auxiliary is not None:
            samples_depth = self.accelerator.gather_for_metrics(samples_depth)
            samples_depth = samples_depth.cpu().permute(0, 2, 3, 1).float().numpy()
            samples_depth = numpy_to_pil(samples_depth)
            self.log_images({f"{log_prefix}/{auxiliary}s": [wandb.Image(image) for image in samples_depth]})

        del samples, samples_depth
        gc.collect()

        return (None, None, None)


    def _accumulate_loss_outputs(self, outputs):
        if not hasattr(self, "accumulated_loss_dict"):
            self.accumulated_loss_dict = {}

        for key, value in outputs.items():
            if value is not None:
                if key not in self.accumulated_loss_dict:
                    self.accumulated_loss_dict[key] = value.detach().clone()
                else:
                    self.accumulated_loss_dict[key] += value.detach()

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        config = self._model_config()
        inputs = self._prepare_auxiliary_inputs(config, inputs)
        outputs = model(**inputs)
        total_loss = outputs["loss"]
        self._accumulate_loss_outputs({key: value for key, value in outputs.items() if key != "loss"})

        return (total_loss, outputs) if return_outputs else total_loss

    def _maybe_log_save_evaluate(
        self,
        tr_loss,
        grad_norm,
        model,
        trial,
        epoch,
        ignore_keys_for_eval,
        start_time,
        learning_rate=None,
    ):
        if (
            self.control.should_log
            and self.state.global_step > self._globalstep_last_logged
        ):
            if is_torch_xla_available():
                xm.mark_step()

            logs: dict[str, float] = {}

            # all_gather + mean() to get average loss over all processes
            tr_loss_scalar = self.accelerator.gather_for_metrics(tr_loss).mean().item()

            # reset tr_loss to zero
            tr_loss -= tr_loss

            logs["loss"] = round(
                tr_loss_scalar
                / (self.state.global_step - self._globalstep_last_logged),
                8,
            )

            if hasattr(self, "accumulated_loss_dict") and self.accumulated_loss_dict:
                for loss_name, loss_value in self.accumulated_loss_dict.items():
                    loss_scalar = self.accelerator.gather_for_metrics(loss_value).mean().item()
                    avg_loss = round(
                        loss_scalar
                        / (self.state.global_step - self._globalstep_last_logged),
                        8,
                    )
                    logs[f"train/{loss_name}"] = avg_loss
                    self.accumulated_loss_dict[loss_name] -= self.accumulated_loss_dict[loss_name]

            if grad_norm is not None:
                logs["grad_norm"] = (
                    grad_norm.item()
                    if isinstance(grad_norm, torch.Tensor)
                    else grad_norm
                )
            if learning_rate is not None:
                logs["learning_rate"] = learning_rate
            else:
                logs["learning_rate"] = self._get_learning_rate()

            self._total_loss_scalar += tr_loss_scalar
            self._globalstep_last_logged = self.state.global_step
            self.store_flos()

            self.log(logs, start_time)

        metrics = None
        if self.control.should_evaluate:
            metrics = self._evaluate(trial, ignore_keys_for_eval)
            is_new_best_metric = self._determine_best_metric(
                metrics=metrics, trial=trial
            )

            if self.args.save_strategy == SaveStrategy.BEST:
                self.control.should_save = is_new_best_metric

        if self.control.should_save:
            self._save_checkpoint(model, trial)
            self.control = self.callback_handler.on_save(
                self.args, self.state, self.control
            )


class SaveCallback(TrainerCallback):
    @staticmethod
    def remove_older_optimizer_states(output_dir, current_step):
        current_checkpoint = f"{PREFIX_CHECKPOINT_DIR}-{current_step}"
        for checkpoint in Path(output_dir).glob(f"{PREFIX_CHECKPOINT_DIR}-*"):
            if not checkpoint.is_dir() or checkpoint.name == current_checkpoint:
                continue
            optimizer = checkpoint / "optimizer.pt"
            if optimizer.is_file():
                optimizer.unlink()
            for optimizer_shard in checkpoint.rglob("*optim_states.pt"):
                optimizer_shard.unlink()

    def on_save(self, args, state, control, model, **kwargs):
        distributed = torch.distributed.is_available() and torch.distributed.is_initialized()
        if distributed:
            torch.distributed.barrier()
        rank = torch.distributed.get_rank() if distributed else 0
        if rank == 0:
            step = state.global_step
            trainer_checkpoint = os.path.join(args.output_dir, f"checkpoint-{step}")
            if os.path.isdir(trainer_checkpoint):
                write_auxiliary_manifest(trainer_checkpoint, model)

                if args.save_optimizer_state_only_for_latest_checkpoint:
                    self.remove_older_optimizer_states(args.output_dir, step)

            if args.save_part_checkpoints:
                epoch = f"{state.epoch:.2f}".replace(".", "_")
                checkpoints_dir = os.path.join(
                    args.base_dir,
                    args.save_dir,
                    "whole_model",
                    f"epoch{epoch}_step{step}",
                )
                os.makedirs(checkpoints_dir, exist_ok=True)
                torch.save(model.state_dict(), os.path.join(checkpoints_dir, "model.pt"))
                write_auxiliary_manifest(checkpoints_dir, model)

        if distributed:
            torch.distributed.barrier()
