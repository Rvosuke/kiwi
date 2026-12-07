import os
import yaml
import torch
import wandb
import shutil
import datasets
import transformers
import PIL.Image

from PIL import PngImagePlugin
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Optional
from accelerate.utils import release_memory
from transformers.trainer_utils import get_last_checkpoint
from torchvision.transforms.functional import to_pil_image

from dataset import get_train_datasets
from models.kiwi import KIWI, KIWIConfig
from models.model import RYNNBRAIN_PATH, SANA_PATH
from trainer import KIWITrainer, SaveCallback
from trainer_utils import (
    find_newest_checkpoint,
    get_full_dirs,
    possible_override_args,
    validate_auxiliary_configuration,
    validate_auxiliary_resume_manifest,
)


def configure_wandb_environment(environment=None):
    environment = os.environ if environment is None else environment
    environment.setdefault("WANDB__SERVICE_WAIT", "300")
    environment.setdefault("WANDB_PROJECT", "KIWI")
    environment.setdefault("WANDB_MODE", "offline")


datasets.disable_caching()
configure_wandb_environment()
import warnings
warnings.filterwarnings("ignore", category=UserWarning)

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True

PIL.Image.MAX_IMAGE_PIXELS = None
PngImagePlugin.MAX_TEXT_CHUNK = 100 * (1024**2)
os.environ["TOKENIZERS_PARALLELISM"] = "false"

@dataclass
class OverrideArguments:
    config_file: str = "configs/robotwin_all_image_action.yaml"
    dataset_root_override: str = ""
    resume_from_checkpoint_override: str = ""
    unnorm_key_override: str = ""
    output_dir_override: str = ""
    save_dir_override: str = ""
    max_steps_override: int = -1


@dataclass
class DiffusionModelConfig:
    cross_attention_dim: int = 2048
    input_embedding_dim: int = 1152
    attention_head_dim: int = 32
    num_attention_heads: int = 36
    dropout: float = 0.0
    final_dropout: bool = False
    interleave_self_attention: bool = True
    norm_type: str = "norm"
    num_layers: int = 28
    output_dim: int = 1152
    positional_embeddings: Optional[str] = None


@dataclass
class ModelArguments:
    _gradient_checkpointing: bool = False
    vae_id: str = SANA_PATH
    in_channels: int = 64
    vae_downsample_f: int = 32
    noise_scheduler_id: str = SANA_PATH
    scheduler_id: str = SANA_PATH
    mllm_id: str = RYNNBRAIN_PATH
    diffusion_model_id: str = SANA_PATH
    num_metaqueries: int = 64
    metaquery_grad_only: bool = False
    modules_to_freeze: tuple[str, ...] = ()
    modules_to_unfreeze: tuple[str, ...] = ()
    max_input_text_tokens: int = 256
    connector_num_hidden_layers: int = 1
    system_prompt: str = (
        ""
    )
    chunk_size: int = 32
    sample_num: int = 1
    use_history_obs: bool = True
    history_obs_step: int = 8
    use_begin_frame_context: bool = False
    auxiliary_drop_thresh: float = 0.0
    max_action_dim: int = 16
    max_state_dim: int = 16

    training_mode: str = "image_action_depth_flow"
    depth_min_m: float = 0.1
    depth_max_m: float = 4.0
    sea_raft_config_path: Optional[str] = None
    sea_raft_checkpoint_path: Optional[str] = None

    num_inference_timesteps: int = 32
    num_target_vision_tokens: int = 0
    add_pos_embed: bool = True
    max_seq_len: int = 1024
    noise_beta_alpha: float = 1.5
    noise_beta_beta: float = 1.0
    num_timestep_buckets: int = 1000
    noise_s: float = 0.999
    repeated_diffusion_steps: int = 16
    keyframe_head_enabled: bool = True
    world_kv_condition_mode: str = "gated"
    world_kv_train_gate: str = "all"
    world_kv_time_strategy: str = "quantile_groups"
    world_kv_solver: str = "euler"
    world_kv_num_inference_steps: int = 32
    world_kv_train_on_repeats: int = 8
    keyframe_loss_weight: float = 0.005
    keyframe_gate_tau: float = 0.7
    key_interval_sidecar_root: str = ""

    diffusion_model_cfg: DiffusionModelConfig = field(
        default_factory=lambda: DiffusionModelConfig()
    )

    instruction_folder_path: str = ""
    action_condition_type: str = "no_action_condition"




MODEL_RUNTIME_FIELDS = {
    "metaquery_grad_only",
    "instruction_folder_path",
    "key_interval_sidecar_root",
}


def get_model_config_kwargs(model_args: ModelArguments) -> dict:
    """Build the model configuration from training arguments."""
    return {
        key: value
        for key, value in asdict(model_args).items()
        if key not in MODEL_RUNTIME_FIELDS
    }


def keep_only_metaquery_token_grad(grad, metaquery_token_ids):
    row_mask = torch.zeros(grad.shape[0], dtype=torch.bool, device=grad.device)
    row_mask[list(metaquery_token_ids)] = True
    grad[~row_mask] = 0
    return grad


def register_metaquery_gradient_hook(model, metaquery_grad_only):
    embedding_weight = model.get_input_embeddings().weight
    trainable_parameters = [
        parameter for parameter in model.parameters() if parameter.requires_grad
    ]
    if len(trainable_parameters) == 1 and trainable_parameters[0] is embedding_weight:
        # Limit embedding updates to the query-token rows.
        # BOI/EOI delimit that block in models/model.py and are not MetaQuery rows.
        tokenizer = model.get_tokenizer().tokenizer
        metaquery_token_ids = tuple(
            tokenizer.convert_tokens_to_ids(f"<img{i}>")
            for i in range(model.config.num_metaqueries)
        )
        embedding_weight.register_hook(
            lambda grad: keep_only_metaquery_token_grad(grad, metaquery_token_ids)
        )
    elif metaquery_grad_only:
        # Keep all 66 added rows, including BOI/EOI, trainable with the original vocabulary frozen.
        embedding_weight.register_hook(
            lambda grad: keep_only_metaquery_token_grad(
                grad, range(model.model.num_embeddings, grad.shape[0])
            )
        )


@dataclass
class DataArguments:
    train_datasets: str = "robotwin"
    eval_dataset: str = ""
    target_image_size: int = 512
    primary_image_size: int = 512
    auxiliary_image_size: int = 256
    dataset_root_dir: str = ""
    robotwin_variant: Optional[str] = None
    norm_stats_path: str = "configs/norm_stats.json"
    unnorm_key: str = ""


@dataclass
class TrainingArguments(transformers.TrainingArguments):
    ddp_timeout: int = 36000
    base_dir: str = "."
    output_dir: str = "output"
    save_dir: str = "checkpoints"
    save_part_checkpoints: bool = False
    data_dir: str = ".cache"
    eval_on_start: bool = False
    eval_strategy: str = "no"
    eval_steps: int = 5000
    eval_delay: int = 0
    per_device_train_batch_size: int = 56
    per_device_eval_batch_size: int = 1
    gradient_accumulation_steps: int = 1
    optim: str = "adamw_torch"
    learning_rate: float = 5e-5
    weight_decay: float = 1.0e-08
    # weight_decay: float = 0.01
    adam_beta1: float = 0.9
    adam_beta2: float = 0.95
    adam_epsilon: float = 1e-8
    gradient_clipping: float = 1.0
    max_grad_norm: float = 1.0
    lr_scheduler_type: str = "cosine_with_min_lr"
    lr_scheduler_kwargs: dict = field(default_factory=lambda: {"min_lr_rate": 0.1})
    logging_steps: int = 10
    max_steps: int = 30000
    warmup_steps: int = 1000
    save_strategy: str = "steps"
    save_steps: int = 5000
    save_total_limit: int = 5
    save_optimizer_state_only_for_latest_checkpoint: bool = True
    restore_callback_states_from_checkpoint: bool = True
    seed: int = 42
    data_seed: int = 42
    bf16: bool = True
    tf32: bool = True
    dataloader_num_workers: int = 32
    dataloader_persistent_workers: bool = True
    dataloader_pin_memory: bool = True
    dataloader_drop_last: bool = True
    remove_unused_columns: bool = False
    run_name: str = "test"
    report_to: str = "wandb"
    ddp_find_unused_parameters: bool = False
    overwrite_output_dir: bool = False
    resume_from_checkpoint: str = ""
    disable_tqdm: bool = True

    def __post_init__(self):
        try:
            possible_override_args(override_args, self, strict=False)
        except (FileNotFoundError, yaml.YAMLError) as exc:
            print(f"Failed to load override config: {exc}")
        super().__post_init__()
        get_full_dirs(self)


def is_trainer_checkpoint(checkpoint_path: str) -> bool:
    return bool(checkpoint_path) and os.path.isfile(
        os.path.join(checkpoint_path, "trainer_state.json")
    )


def prepare_training_output(training_args):
    output = Path(training_args.output_dir) / training_args.run_name
    training_args.output_dir = str(output)
    if training_args.process_index != 0:
        return

    # An existing run may only be continued from its explicitly selected latest
    # Trainer checkpoint. Otherwise stale files can silently resume training.
    resume = training_args.resume_from_checkpoint
    if is_trainer_checkpoint(resume) and output.is_dir():
        latest = get_last_checkpoint(output)
        if latest and Path(latest).resolve() == Path(resume).resolve():
            return
    if training_args.overwrite_output_dir and output.is_dir():
        shutil.rmtree(output)
    output.mkdir(parents=True)


if __name__ == "__main__":
    override_parser = transformers.HfArgumentParser((OverrideArguments))
    override_args = override_parser.parse_args_into_dataclasses(
        return_remaining_strings=True
    )[0]
    parser = transformers.HfArgumentParser(
        (OverrideArguments, ModelArguments, DataArguments, TrainingArguments)
    )
    _, model_args, data_args, training_args = parser.parse_args_into_dataclasses()
    model_args, data_args, training_args = possible_override_args(
        override_args,
        model_args,
        data_args,
        training_args,
        strict=True,
    )
    if override_args.dataset_root_override:
        data_args.dataset_root_dir = override_args.dataset_root_override
    if override_args.resume_from_checkpoint_override:
        training_args.resume_from_checkpoint = (
            override_args.resume_from_checkpoint_override
        )
    if override_args.unnorm_key_override:
        data_args.unnorm_key = override_args.unnorm_key_override
    if override_args.output_dir_override:
        training_args.output_dir = override_args.output_dir_override
    if override_args.save_dir_override:
        training_args.save_dir = override_args.save_dir_override
    if override_args.max_steps_override >= 0:
        training_args.max_steps = override_args.max_steps_override
    validate_auxiliary_configuration(model_args)
    assert (
        data_args.target_image_size % model_args.vae_downsample_f == 0
    ), f"Image size must be divisible by {model_args.vae_downsample_f}"
    input_size = data_args.target_image_size // model_args.vae_downsample_f

    model_config_kwargs = get_model_config_kwargs(model_args)

    # Trainer seeds after model construction; random expert weights need this seed too.
    transformers.set_seed(training_args.seed)
    if training_args.resume_from_checkpoint:
        training_args.resume_from_checkpoint = find_newest_checkpoint(
            training_args.resume_from_checkpoint
        )
        if is_trainer_checkpoint(training_args.resume_from_checkpoint):
            validate_auxiliary_resume_manifest(
                training_args.resume_from_checkpoint,
                model_args,
            )
        training_dtype = (
            torch.float16
            if training_args.fp16
            else torch.bfloat16 if training_args.bf16 else torch.float32
        )
        config = KIWIConfig.from_local_checkpoint(
            training_args.resume_from_checkpoint,
            input_size=input_size,
            **model_config_kwargs,
        )
        model = KIWI.from_pretrained(
            training_args.resume_from_checkpoint,
            config=config,
            ignore_mismatched_sizes=False,
            dtype=training_dtype,
        )
    else:
        model = KIWI(
            config=KIWIConfig(
                input_size=input_size,
                **model_config_kwargs,
            ),
        )

    register_metaquery_gradient_hook(model, model_args.metaquery_grad_only)

    with training_args.main_process_first(local=False):
        train_dataset, eval_dataset, gt_images, src_images, collate_fn = get_train_datasets(
            data_args,
            training_args,
            model_args,
            model.get_tokenize_fn(),
            model.get_tokenizer(),
        )

    prepare_training_output(training_args)
    trainer = KIWITrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        data_collator=collate_fn,
        callbacks=[SaveCallback()],
    )

    if trainer.is_world_process_zero():
        global_batch = (
            training_args.per_device_train_batch_size
            * training_args.world_size
            * training_args.gradient_accumulation_steps
        )
        print(
            "training_batch "
            f"{training_args.per_device_train_batch_size} × "
            f"{training_args.world_size} × "
            f"{training_args.gradient_accumulation_steps} = "
            f"{global_batch}"
        )

    def log_image_collection(log_key, images):
        if not images or "wandb" not in training_args.report_to:
            return
        trainer.log_images({
            log_key: [
                wandb.Image(image) if isinstance(image, PIL.Image.Image) else wandb.Image(to_pil_image(image))
                for image in images
            ]
        })

    log_image_collection("src_images", src_images)
    log_image_collection("gt_images", gt_images)

    if trainer.is_world_process_zero():
        print(f"Training dataset size: {len(train_dataset)}")

    while (
        trainer.state.global_step < training_args.max_steps if training_args.max_steps > 0
        else (
            trainer.state.epoch is None
            or (training_args.num_train_epochs - trainer.state.epoch) > 0.01
        )
    ):
        if trainer.state.epoch is not None:
            trainer.control.should_training_stop = False
            trainer.args.eval_on_start = False
            trainer.model = model
            (trainer.model_wrapped,) = release_memory(trainer.model_wrapped)
            trainer.model_wrapped = trainer.model
        last_checkpoint = None
        if (
            os.path.isdir(training_args.output_dir)
            and not training_args.overwrite_output_dir
        ):
            last_checkpoint = get_last_checkpoint(training_args.output_dir)


        configured_checkpoint = training_args.resume_from_checkpoint
        resume_checkpoint = (
            configured_checkpoint
            if is_trainer_checkpoint(configured_checkpoint)
            else last_checkpoint
        )
        if resume_checkpoint:
            # A plain HF model directory supplies initial weights only. Trainer
            # checkpoints restore optimizer, scheduler, RNG, and global step.
            validate_auxiliary_resume_manifest(resume_checkpoint, model_args)
            trainer.train(resume_from_checkpoint=resume_checkpoint)
        else:
            trainer.train(resume_from_checkpoint=False)


    if torch.distributed.is_available() and torch.distributed.is_initialized():
        torch.distributed.destroy_process_group()
