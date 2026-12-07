import PIL
import torch
import numpy as np

from tqdm import tqdm
from typing import Optional, Union, List
from models.model import MLLMInContextConfig, MLLMInContext, SANA_PATH, resolve_component_path
from models.world_kv import world_kv_quantile_boundaries
from models.key_interval import (
    keyframe_bce, keyframe_gate_from_labels, keyframe_gate_from_logits,
)
from auxiliary.codecs import (
    decode_depth_flow,
    decode_depth,
    decode_flow,
)
from utils.training_mode import resolve_world_modalities

from transformers import PreTrainedModel
from diffusers.models import AutoencoderDC
from diffusers.utils.torch_utils import randn_tensor
from diffusers.pipelines.pipeline_utils import numpy_to_pil
from diffusers.schedulers import (
    DDPMScheduler,
    FlowMatchEulerDiscreteScheduler,
    DPMSolverMultistepScheduler,
)
from diffusers.training_utils import (
    compute_density_for_timestep_sampling,
    compute_loss_weighting_for_sd3,
)


def validate_world_layout(config, world_expert_config, vae_config):
    """Fail fast unless RGB+AUX latents fit the fixed 64-channel Sana world expert."""
    latent_channels = vae_config.latent_channels
    values = {
        config.in_channels,
        world_expert_config.in_channels,
        world_expert_config.out_channels,
        2 * latent_channels,
    }
    if len(values) != 1:
        raise ValueError(f"incompatible RGB+AUX latent layout: {sorted(values)}")


def encode_world_latents(vae, target_images, target_auxiliary, training_mode):
    """Encode supervised targets and zero-fill the other half of `[RGB,AUX]`."""
    supervise_rgb, auxiliary = resolve_world_modalities(training_mode)
    if supervise_rgb:
        if target_images is None:
            raise ValueError("RGB supervision requires target_images")
        rgb = vae.encode(target_images).latent
    else:
        rgb = None
    if auxiliary is not None:
        if target_auxiliary is None:
            raise ValueError("auxiliary supervision requires target_auxiliary")
        if target_images is not None and target_auxiliary.shape != target_images.shape:
            raise ValueError(
                "joint world targets must have matching shapes: "
                f"target_images={tuple(target_images.shape)}, "
                f"target_auxiliary={tuple(target_auxiliary.shape)}"
            )
        reference = target_images if target_images is not None else target_auxiliary
        target_auxiliary = target_auxiliary.to(
            device=reference.device,
            dtype=reference.dtype,
        )
        auxiliary = vae.encode(target_auxiliary).latent
    else:
        auxiliary = None
    reference_latent = rgb if rgb is not None else auxiliary
    rgb = torch.zeros_like(reference_latent) if rgb is None else rgb
    auxiliary = torch.zeros_like(reference_latent) if auxiliary is None else auxiliary
    return torch.cat((rgb, auxiliary), dim=1)


def compute_world_losses(diff, latent_channels, training_mode, valid):
    """Select supervised channels from a fixed `[RGB,AUX]` error tensor."""
    if diff.ndim < 2 or diff.shape[1] != 2 * latent_channels:
        raise ValueError(
            f"world error channel mismatch: expected {2 * latent_channels} "
            f"channels, got {diff.shape[1] if diff.ndim >= 2 else 'no channel axis'}"
        )
    supervise_rgb, auxiliary = resolve_world_modalities(training_mode)
    rgb_loss = diff[:, :latent_channels].mean() if supervise_rgb else None

    auxiliary_loss = None
    valid_fraction = None
    if auxiliary is not None:
        if valid is None:
            raise ValueError("auxiliary supervision requires a valid mask")
        valid = valid.to(device=diff.device, dtype=torch.bool)
        if valid.ndim != 1:
            raise ValueError("valid mask must be one-dimensional")
        if valid.shape[0] != diff.shape[0]:
            raise ValueError("valid mask batch size must match diff batch size")
        valid_fraction = valid.float().mean()
        auxiliary_slice = diff[:, latent_channels:]
        auxiliary_loss = (
            auxiliary_slice[valid].mean()
            if valid.any()
            else auxiliary_slice.sum() * 0.0
        )

    if supervise_rgb and auxiliary is not None:
        # Keep the baseline RGB coefficient when adding auxiliary supervision.
        world_loss = rgb_loss + auxiliary_loss
    elif supervise_rgb:
        world_loss = rgb_loss
    else:
        world_loss = auxiliary_loss

    return {
        "world_loss": world_loss,
        "rgb_loss": rgb_loss,
        "auxiliary_loss": auxiliary_loss,
        "auxiliary_valid_fraction": valid_fraction,
    }


def split_world_latents(latents, latent_channels):
    """Split `[RGB,AUX]` latents at the runtime VAE latent channel count."""
    if latents.shape[1] != 2 * latent_channels:
        raise ValueError(
            f"world latent channel mismatch: expected {2 * latent_channels} "
            f"channels, got {latents.shape[1]}"
        )
    return latents[:, :latent_channels], latents[:, latent_channels:]


def decode_physical_auxiliary(
    image,
    auxiliary,
    depth_min_m,
    depth_max_m,
    pixel_size=None,
):
    """Interpret a decoded auxiliary VAE image as metric depth or pixel flow."""
    if auxiliary == "depth":
        return decode_depth(
            image,
            depth_min_m=depth_min_m,
            depth_max_m=depth_max_m,
        )
    if auxiliary == "flow":
        return decode_flow(image, pixel_size=pixel_size)
    if auxiliary == "depth_flow":
        return decode_depth_flow(
            image,
            depth_min_m=depth_min_m,
            depth_max_m=depth_max_m,
            pixel_size=pixel_size,
        )
    raise ValueError(f"model has no decodable auxiliary modality: {auxiliary}")


class KIWIConfig(MLLMInContextConfig):
    model_type = "kiwi"

    def __init__(
        self,
        vae_id: str = SANA_PATH,
        vae_downsample_f: int = 32,
        noise_scheduler_id: str = SANA_PATH,
        scheduler_id: str = SANA_PATH,
        modules_to_freeze: tuple[str, ...] = (),
        modules_to_unfreeze: tuple[str, ...] = (),
        depth_min_m: float = 0.1,
        depth_max_m: float = 4.0,
        sea_raft_config_path: Optional[str] = None,
        sea_raft_checkpoint_path: Optional[str] = None,
        **kwargs,
    ):
        # The training mode determines the supervised modalities.
        for field in (
            "world_supervision",
            "auxiliary_modality",
            "auxiliary_codec",
            "latent_layout_version",
        ):
            kwargs.pop(field, None)
        super().__init__(**kwargs)
        self.vae_id = vae_id
        self.vae_downsample_f = vae_downsample_f
        self.noise_scheduler_id = noise_scheduler_id
        self.scheduler_id = scheduler_id
        self.modules_to_freeze = modules_to_freeze
        self.modules_to_unfreeze = modules_to_unfreeze

        if not 0 < depth_min_m < depth_max_m:
            raise ValueError("depth range must satisfy 0 < depth_min_m < depth_max_m")
        self.depth_min_m = depth_min_m
        self.depth_max_m = depth_max_m
        self.sea_raft_config_path = sea_raft_config_path
        self.sea_raft_checkpoint_path = sea_raft_checkpoint_path

    @classmethod
    def from_local_checkpoint(cls, checkpoint, **overrides):
        config, _ = cls.get_config_dict(checkpoint, local_files_only=True)
        # Released and earlier Trainer checkpoints share the same tensor layout.
        config["model_type"] = cls.model_type
        config.pop("architectures", None)
        return cls.from_dict({**config, **overrides})


class KIWI(PreTrainedModel):
    config_class = KIWIConfig

    @classmethod
    def from_pretrained(cls, *args, **kwargs):
        # The KIWI checkpoint supplies all backbone, World Expert and VAE tensors.
        return super().from_pretrained(*args, load_component_weights=False, **kwargs)

    def __init__(self, config, *args, load_component_weights=True, **kwargs):
        super().__init__(config, *args, **kwargs)
        self.config = config
        self.model = MLLMInContext(config, load_component_weights)
        vae_path = resolve_component_path(config.vae_id)
        if load_component_weights:
            self.vae = AutoencoderDC.from_pretrained(vae_path, subfolder="vae", use_safetensors=True)
        else:
            self.vae = AutoencoderDC.from_config(AutoencoderDC.load_config(vae_path, subfolder="vae"))
        self.training_mode = config.training_mode
        validate_world_layout(config, self.model.world_expert.config, self.vae.config)

        self.noise_scheduler = FlowMatchEulerDiscreteScheduler.from_pretrained(
            resolve_component_path(config.noise_scheduler_id), subfolder="scheduler", use_safetensors=True
        )

        self.scheduler = DPMSolverMultistepScheduler.from_pretrained(
            resolve_component_path(config.scheduler_id), subfolder="scheduler", use_safetensors=True
        )

        for module_name in config.modules_to_freeze:
            if "." in module_name:
                module = self
                for sub_module_name in module_name.split("."):
                    module = getattr(module, sub_module_name, None)
                    if module is None:
                        break
                else:
                    module.requires_grad_(False)
            else:
                module = getattr(self, module_name, None)
                if module is not None:
                    module.requires_grad_(False)

        for module_name in config.modules_to_unfreeze:
            if "." in module_name:
                module = self
                for sub_module_name in module_name.split("."):
                    module = getattr(module, sub_module_name, None)
                    if module is None:
                        break
                else:
                    module.requires_grad_(True)
            else:
                module = getattr(self, module_name, None)
                if module is not None:
                    module.requires_grad_(True)

    def get_input_embeddings(self):
        return self.model.mllm_backbone.model.language_model.embed_tokens

    def set_input_embeddings(self, value):
        self.model.mllm_backbone.model.language_model.embed_tokens = value

    def get_output_embeddings(self):
        return self.model.mllm_backbone.lm_head

    def set_output_embeddings(self, new_embeddings):
        self.model.mllm_backbone.lm_head = new_embeddings

    def get_sigmas(self, timesteps, device, n_dim=4, dtype=torch.float32):
        sigmas = self.noise_scheduler.sigmas.to(device=device, dtype=dtype)
        schedule_timesteps = self.noise_scheduler.timesteps.to(device)
        timesteps = timesteps.to(device)
        step_indices = [(schedule_timesteps == t).nonzero().item() for t in timesteps]

        sigma = sigmas[step_indices].flatten()
        while len(sigma.shape) < n_dim:
            sigma = sigma.unsqueeze(-1)
        return sigma

    def get_tokenizer(self):
        return self.model.get_tokenizer()

    def get_tokenize_fn(self):
        return self.model.get_tokenize_fn()

    def prepare_world_kv_refresh(self, prompt_embeds, attention_mask, gate):
        # These are views of the training schedule, not a mutable inference scheduler.
        reference = prompt_embeds[0]
        enabled = gate.nonzero(as_tuple=False).flatten()
        boundaries = world_kv_quantile_boundaries(self.config, reference.device)
        indices = (boundaries[:-1] * len(self.noise_scheduler.timesteps)).long()
        sigmas = self.noise_scheduler.sigmas.to(reference.device)[indices]
        sigmas = torch.cat((sigmas, sigmas.new_zeros(1)))
        timesteps = self.noise_scheduler.timesteps.to(reference.device)[indices]
        latents = torch.randn(
            enabled.numel(), self.config.in_channels, self.config.input_size, self.config.input_size,
            device=reference.device, dtype=reference.dtype,
        ).float()
        conditions = [p[enabled] for p in prompt_embeds]
        selected_mask = attention_mask[enabled]
        def refresh(group):
            nonlocal latents
            velocity, kv = self.model(
                hidden_states=latents.to(reference.dtype),
                timestep=timesteps[group].expand(enabled.numel()),
                encoder_hidden_states=conditions, encoder_attention_mask=selected_mask,
                return_world_kv=True,
            )
            latents = latents + (sigmas[group + 1] - sigmas[group]) * velocity.float()
            return kv

        return refresh, enabled

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        pixel_values: torch.Tensor | None = None,
        image_sizes: torch.Tensor | None = None,
        subtask_labels: torch.Tensor | None = None,
        target_images: torch.Tensor | None = None,
        target_auxiliary: torch.Tensor | None = None,
        auxiliary_target_valid: torch.Tensor | None = None,
        action_cond: torch.Tensor | None = None,
        current_image_index: torch.Tensor | None = None,
        states: torch.Tensor | None = None,
        actions: torch.Tensor | None = None,
        action_mask: torch.Tensor | None = None,
        keyframe_labels: torch.Tensor | None = None,
        keyframe_valid: torch.Tensor | None = None,
        compute_world_loss: bool = True,
        compute_action_loss: bool = True,
        require_action_loss: bool = False,
        caption: list[str] | None = None,
        input_images: list | None = None,
    ):
        mllm_labels = subtask_labels if "language" in self.training_mode else None

        mllm_output = self.model.mllm_backbone(
            input_ids=input_ids,
            pixel_values=pixel_values,
            image_grid_thw=image_sizes,
            attention_mask=attention_mask,
            labels=mllm_labels,
            output_hidden_states=True,
            use_cache=False,
        )

        world_loss = None
        action_loss = None
        keyframe_loss = None
        world_kv_gate_fraction = None
        auxiliary_loss = None
        auxiliary_valid_fraction = None
        rgb_loss = None
        language_loss = mllm_output.loss if mllm_labels is not None else None
        supervise_rgb, auxiliary = resolve_world_modalities(self.training_mode)

        use_world_kv = self.config.world_kv_condition_mode != "none"
        supervised_world_kv = None
        world_gate = None
        if use_world_kv and compute_action_loss and actions is not None:
            world_gate = (
                keyframe_gate_from_labels(keyframe_labels, keyframe_valid)
                if self.config.world_kv_condition_mode == "gated" and self.config.world_kv_train_gate == "label"
                else torch.ones(actions.shape[0], device=actions.device, dtype=torch.bool)
            )

        if (supervise_rgb or auxiliary is not None) and compute_world_loss:
            latent_channels = self.vae.config.latent_channels
            latents = encode_world_latents(
                self.vae,
                target_images,
                target_auxiliary,
                self.training_mode,
            )

            if (
                "shift_factor" in self.vae.config
                and self.vae.config.shift_factor is not None
            ):
                latents = latents - self.vae.config.shift_factor
            latents = latents * self.vae.config.scaling_factor

            bsz = latents.shape[0]

            if (
                pixel_values is not None
                and hasattr(self.model, "mllm_type")
                and self.model.mllm_type == "qwenvl"
            ):
                pixel_values = pixel_values.squeeze(0)

            noise = torch.randn_like(latents, device=latents.device)

            weighting_scheme = "uniform"
            u = compute_density_for_timestep_sampling(
                weighting_scheme=weighting_scheme,
                batch_size=bsz,
                logit_mean=0.0,
                logit_std=1.0,
                mode_scale=1.29,
            )
            indices = (u * self.noise_scheduler.config.num_train_timesteps).long()
            timesteps = self.noise_scheduler.timesteps[indices].to(
                device=latents.device
            )

            sigmas = self.get_sigmas(
                timesteps, latents.device, n_dim=latents.ndim, dtype=latents.dtype
            )
            noisy_latents = (1.0 - sigmas) * latents + sigmas * noise

            if action_cond is None and self.config.action_condition_type != "no_action_condition":
                raise ValueError(
                    f"{self.config.action_condition_type} requires action_cond."
                )
            if "raw_action" in self.config.action_condition_type:
                action_cond_features = self.model.action_encoder(action_cond)
            elif "learnable_action_token" in self.config.action_condition_type:
                action_cond_features = self.model.learnable_action_token * action_cond
            elif "no_action_condition" in self.config.action_condition_type:
                action_cond_features = None

            prompt_embeds, attention_mask = self.model.encode_condition(
                input_ids=input_ids,
                attention_mask=attention_mask,
                mllm_output=mllm_output,
                action_cond_features=action_cond_features,
                current_image_index=current_image_index,
            )

            capture_world_kv = use_world_kv and world_gate is not None and bool(world_gate.any())
            world_output = self.model(
                hidden_states=noisy_latents,
                timestep=timesteps,
                encoder_hidden_states=prompt_embeds,
                encoder_attention_mask=attention_mask,
                return_world_kv=capture_world_kv,
                world_kv_indices=(world_gate.nonzero(as_tuple=False).flatten()
                                  if capture_world_kv else None),
            )
            if capture_world_kv:
                model_pred, supervised_world_kv = world_output
            else:
                model_pred = world_output

            target = noise - latents
            weighting = compute_loss_weighting_for_sd3(
                weighting_scheme=weighting_scheme, sigmas=sigmas
            )

            diff = weighting.float() * (model_pred.float() - target.float()) ** 2

            losses = compute_world_losses(
                diff,
                latent_channels,
                self.training_mode,
                auxiliary_target_valid,
            )
            world_loss = losses["world_loss"]
            rgb_loss = losses["rgb_loss"]
            auxiliary_loss = losses["auxiliary_loss"]
            auxiliary_valid_fraction = losses["auxiliary_valid_fraction"]


        has_action_targets = states is not None and actions is not None and action_mask is not None
        if "action" in self.training_mode and compute_action_loss and not has_action_targets and require_action_loss:
            raise ValueError("Action loss was requested, but states/actions/action_mask are missing.")

        if "action" in self.training_mode and compute_action_loss and has_action_targets:
            assert states is not None and actions is not None and action_mask is not None
            states = states.unsqueeze(1)

            action_prompt_embeds = self.model.encode_condition_action(
                input_ids=input_ids,
                mllm_output=mllm_output,
            )

            repeated_diffusion_steps = self.config.repeated_diffusion_steps
            actions_repeated = actions.repeat(repeated_diffusion_steps, 1, 1)
            action_mask_repeated = action_mask.repeat(repeated_diffusion_steps, 1, 1)
            state_repeated = states.repeat(repeated_diffusion_steps, 1, 1)

            world_kv = world_indices = action_time = None
            if use_world_kv:
                enabled = world_gate.nonzero(as_tuple=False).flatten()
                action_time, world_indices = self.model.action_expert.sample_grouped_time(
                    u.to(actions.device), enabled, actions.dtype,
                )
                if supervised_world_kv is not None:
                    world_kv = tuple(tuple(
                        x[enabled] for x in kv
                    ) for kv in supervised_world_kv)
                world_kv_gate_fraction = world_gate.float().mean()

            if self.model.keyframe_head is not None:
                # KIP reads the last-layer queries before diffusion repeats, so its
                # gradient shapes the shared MQ once per sample.
                keyframe_logits = self.model.keyframe_head(action_prompt_embeds[-1])
                keyframe_loss = keyframe_bce(keyframe_logits, keyframe_labels, keyframe_valid)
            action_prompt_embeds_repeated = [h.repeat(repeated_diffusion_steps, 1, 1) for h in action_prompt_embeds]
            action_loss = self.model.action_expert(
                action_prompt_embeds_repeated,
                actions_repeated,
                action_mask_repeated,
                state_repeated,
                world_kv=world_kv,
                world_indices=world_indices,
                action_time=action_time,
            )

        loss_config = {}
        if world_loss is not None:
            world_loss_weight = 0.1 if "action" in self.training_mode else 1.0
            loss_config["world_loss"] = (world_loss, world_loss_weight)
        if action_loss is not None:
            loss_config["action_loss"] = (action_loss, 1.0)
        if keyframe_loss is not None:
            loss_config["keyframe_loss"] = (keyframe_loss, self.config.keyframe_loss_weight)
        if "language" in self.training_mode:
            loss_config["language_loss"] = (language_loss, 0.005)

        total_loss = None
        loss_dict = {}

        for loss_name, (loss_value, weight) in loss_config.items():
            if loss_value is not None:
                weighted_loss = weight * loss_value
                total_loss = weighted_loss if total_loss is None else total_loss + weighted_loss
                loss_dict[loss_name] = loss_value

        if rgb_loss is not None:
            loss_dict["rgb_loss"] = rgb_loss
        if auxiliary_loss is not None:
            loss_dict["auxiliary_loss"] = auxiliary_loss
        if auxiliary_valid_fraction is not None:
            loss_dict["auxiliary_valid_fraction"] = auxiliary_valid_fraction
        if world_kv_gate_fraction is not None:
            loss_dict["world_kv_gate_fraction"] = world_kv_gate_fraction

        outputs = {
            "loss": total_loss,
            **loss_dict
        }
        return outputs

    def _split_world_latents(self, latents):
        return split_world_latents(latents, self.vae.config.latent_channels)

    def _unscale_latents(self, latents):
        latents = latents / self.vae.config.scaling_factor
        if (
            "shift_factor" in self.vae.config
            and self.vae.config.shift_factor is not None
        ):
            latents = latents + self.vae.config.shift_factor
        return latents

    @torch.no_grad()
    def decode_latents(self, latents, normalize=True, return_tensor=False):

        latents = self._unscale_latents(latents)
        rgb_latents, auxiliary_latents = self._split_world_latents(latents)

        samples = self.vae.decode(rgb_latents).sample
        if normalize:
            samples = (samples / 2 + 0.5).clamp(0, 1)
        else:
            samples = samples.clamp(-1, 1)

        samples_depth = self.vae.decode(auxiliary_latents).sample
        if normalize:
            samples_depth = (samples_depth / 2 + 0.5).clamp(0, 1)
        else:
            samples_depth = samples_depth.clamp(-1, 1)

        if return_tensor:
            return samples, samples_depth

        samples = samples.cpu().permute(0, 2, 3, 1).float().numpy()
        samples = numpy_to_pil(samples)

        samples_depth = samples_depth.cpu().permute(0, 2, 3, 1).float().numpy()
        samples_depth = numpy_to_pil(samples_depth)

        return samples, samples_depth

    @torch.no_grad()
    def decode_auxiliary_latents(self, latents, pixel_size=None):
        """Decode the auxiliary half of `[RGB,AUX]` latents into physical units.

        The codec follows the `depth` and `flow` tokens in `training_mode`.
        """
        _, auxiliary = resolve_world_modalities(self.training_mode)
        if auxiliary is None:
            raise ValueError("model has no auxiliary modality")
        _, auxiliary_latents = self._split_world_latents(self._unscale_latents(latents))
        image = self.vae.decode(auxiliary_latents).sample.clamp(-1, 1)
        return decode_physical_auxiliary(
            image,
            auxiliary,
            self.config.depth_min_m,
            self.config.depth_max_m,
            pixel_size=pixel_size,
        )

    def _as_batch_list(self, value, batch_size, default=""):
        if value is None:
            return [default for _ in range(batch_size)]
        if isinstance(value, torch.Tensor):
            value = value.detach().cpu().tolist()
        if isinstance(value, list):
            return value
        return [value for _ in range(batch_size)]

    def _normalize_input_images(self, input_images):
        if input_images is None:
            return None
        if isinstance(input_images, PIL.Image.Image):
            return [[input_images]]
        if isinstance(input_images, list) and (not input_images or not isinstance(input_images[0], list)):
            return [input_images]
        assert isinstance(input_images, list) and all(
            isinstance(sublist, list) for sublist in input_images
        ), "input_images needs to be a nested list"
        return input_images

    @torch.no_grad()
    def generate_subtask(
        self,
        caption: str | list[str] = "",
        input_images: PIL.Image.Image | list | None = None,
        history_subtask_text: str | list[str] | None = None,
        max_new_tokens: int = 256,
    ):
        device = next(self.parameters()).device
        single_caption = not isinstance(caption, list)
        if single_caption:
            caption = [caption]

        input_images = self._normalize_input_images(input_images)
        batch_size = len(caption)
        history_subtask_text = self._as_batch_list(history_subtask_text, batch_size)

        tokenize_func = self.get_tokenize_fn()
        tokenizer = self.get_tokenizer()

        if input_images is not None:
            input_ids, attention_mask, pixel_values, image_sizes = tokenize_func(
                tokenizer,
                caption,
                input_images,
                training_mode=self.training_mode,
                history_subtask_text=history_subtask_text,
                append_metaquery=False,
            )
        else:
            input_ids, attention_mask = tokenize_func(
                tokenizer,
                caption,
                training_mode=self.training_mode,
                history_subtask_text=history_subtask_text,
                append_metaquery=False,
            )
            pixel_values = None
            image_sizes = None

        input_ids = input_ids.to(device=device)
        attention_mask = attention_mask.to(device=device)
        pixel_values = pixel_values.to(device=device) if pixel_values is not None else None
        image_sizes = image_sizes.to(device=device) if image_sizes is not None else None

        generated_ids = self.model.mllm_backbone.generate(
            input_ids=input_ids,
            pixel_values=pixel_values,
            image_grid_thw=image_sizes,
            attention_mask=attention_mask,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=self.model.pad_token_id,
            eos_token_id=self.model.im_end_token_id,
        )
        generated_ids = generated_ids[:, input_ids.shape[1]:]
        decoded = tokenizer.tokenizer.batch_decode(generated_ids, skip_special_tokens=True)
        decoded = [text.split("<|im_end|>")[0].strip() for text in decoded]
        return decoded[0] if single_caption else decoded

    def sample_images(
        self,
        caption: str | list[str] = "",
        input_images: PIL.Image.Image | list | None = None,
        guidance_scale: float = 3.0,
        image_guidance_scale: float = 1.5,
        generator: Optional[Union[torch.Generator, List[torch.Generator]]] = None,
        num_inference_steps: int = 30,
        num_images_per_prompt: int = 1,
        return_tensor: bool = False,
        negative_prompt: str = "",
        enable_progress_bar: bool = False,
        action_cond: torch.Tensor | None = None,
        current_image_index: torch.Tensor | int | list[int] | None = None,
    ):
        device = next(self.parameters()).device
        if action_cond is not None:
            action_cond = action_cond.unsqueeze(0)

        if not isinstance(caption, list):
            caption = [caption]

        input_images = self._normalize_input_images(input_images)

        bsz = len(caption)
        if current_image_index is not None:
            if not isinstance(current_image_index, torch.Tensor):
                current_image_index = torch.tensor(current_image_index, dtype=torch.long)
            else:
                current_image_index = current_image_index.to(dtype=torch.long)
            current_image_index = current_image_index.reshape(-1)
        do_image_classifier_free_guidance = image_guidance_scale > 1.0  # True
        do_image_classifier_free_guidance = False

        tokenize_func = self.get_tokenize_fn()
        tokenizer = self.get_tokenizer()

        if input_images is not None:
            if do_image_classifier_free_guidance:
                if action_cond is not None:
                    action_cond = action_cond.to(device=device).repeat_interleave(
                        3, dim=0
                    )
                caption = [negative_prompt] * bsz * 2 + caption
                input_images_null = [
                    (
                        [
                            PIL.Image.new("RGB", (img.size[0], img.size[1]))
                            for img in images
                        ]
                        if images
                        else None
                    )
                    for images in input_images
                ]
                input_images = input_images_null + input_images * 2
                if current_image_index is not None:
                    current_image_index = current_image_index.repeat(3)
            else:
                if action_cond is not None:
                    action_cond = action_cond.to(device=device).repeat_interleave(
                        2, dim=0
                    )
                caption = [negative_prompt] * bsz + caption
                input_images = input_images * 2
                if current_image_index is not None:
                    current_image_index = current_image_index.repeat(2)

            input_ids, attention_mask, pixel_values, image_sizes = tokenize_func(
                tokenizer, caption, input_images, training_mode="image"
            )
        else:
            do_image_classifier_free_guidance = False
            caption = [negative_prompt] * bsz + caption
            if current_image_index is not None:
                current_image_index = current_image_index.repeat(2)
            input_ids, attention_mask = tokenize_func(tokenizer, caption, training_mode="image")
            pixel_values = None
            image_sizes = None

        latent_size = self.config.input_size
        latent_channels = self.config.in_channels

        latents = randn_tensor(
            shape=(
                bsz * num_images_per_prompt,
                latent_channels,
                latent_size,
                latent_size,
            ),
            generator=generator,
            device=device,
            dtype=torch.float32,
        )

        # set step values
        if isinstance(self.scheduler, FlowMatchEulerDiscreteScheduler):
            sigmas = np.linspace(1.0, 1 / num_inference_steps, num_inference_steps)
            self.scheduler.set_timesteps(num_inference_steps, sigmas=sigmas)
        else:
            self.scheduler.set_timesteps(num_inference_steps)

        # Repeat pixel_values and conditions for each image per prompt
        input_ids = input_ids.to(device=device).repeat_interleave(
            num_images_per_prompt, dim=0
        )

        attention_mask = attention_mask.to(device=device).repeat_interleave(
            num_images_per_prompt, dim=0
        )
        if current_image_index is not None:
            current_image_index = current_image_index.to(device=device).repeat_interleave(
                num_images_per_prompt, dim=0
            )

        if action_cond is not None:
            action_cond = action_cond.to(device=device).repeat_interleave(
                num_images_per_prompt, dim=0
            )

        pixel_values = (
            pixel_values.to(device=device)
            .reshape(bsz, -1, *pixel_values.shape[1:])
            .repeat_interleave(num_images_per_prompt, dim=0)
            .flatten(0, 1)
            if pixel_values is not None
            else None
        )

        image_sizes = (
            image_sizes.to(device=device).repeat_interleave(
                num_images_per_prompt, dim=0
            )
            if image_sizes is not None
            else None
        )

        mllm_output = self.model.mllm_backbone(
            input_ids=input_ids,
            pixel_values=pixel_values,
            image_grid_thw=image_sizes,
            attention_mask=attention_mask,
            output_hidden_states=True,
            use_cache=False,
        )

        if "raw_action" in self.config.action_condition_type:
            action_cond_features = self.model.action_encoder(action_cond) if action_cond is not None else None
        elif "learnable_action_token" in self.config.action_condition_type:
            action_cond_features = action_cond * self.model.learnable_action_token if action_cond is not None else None
        elif "no_action_condition" in self.config.action_condition_type:
            action_cond_features = None
        else:
            action_cond_features = None

        prompt_embeds, attention_mask = self.model.encode_condition(
            input_ids=input_ids,
            attention_mask=attention_mask,
            mllm_output=mllm_output,
            action_cond_features=action_cond_features,
            current_image_index=current_image_index,
        )
        # Convert to float32 before saving
        for t in tqdm(
            self.scheduler.timesteps,
            desc="Sampling images",
            disable=not enable_progress_bar,
        ):
            latent_model_input = torch.cat([latents] * (len(input_ids) // len(latents)))

            ###### Test All Layer ######
            latent_model_input = latent_model_input.to(prompt_embeds[0].dtype if isinstance(prompt_embeds, list) else prompt_embeds.dtype)
            if hasattr(self.scheduler, "scale_model_input"):
                latent_model_input = self.scheduler.scale_model_input(
                    latent_model_input, t
                )

            # predict noise model_output
            noise_pred = self.model(
                hidden_states=latent_model_input,
                timestep=t.unsqueeze(0)
                .expand(latent_model_input.shape[0])
                .to(latents.device),
                encoder_hidden_states=prompt_embeds,
                encoder_attention_mask=attention_mask,
            )

            # perform guidance
            if do_image_classifier_free_guidance:
                noise_pred_uncond, noise_pred_uncond_text, noise_pred = (
                    noise_pred.chunk(3)
                )
                noise_pred = (
                    noise_pred_uncond
                    + image_guidance_scale
                    * (noise_pred_uncond_text - noise_pred_uncond)
                    + guidance_scale * (noise_pred - noise_pred_uncond_text)
                )
            else:
                noise_pred_uncond, noise_pred = noise_pred.chunk(2)
                noise_pred = noise_pred_uncond + guidance_scale * (
                    noise_pred - noise_pred_uncond
                )
                # pass

            # compute previous image: x_t -> x_t-1
            latents = self.scheduler.step(noise_pred, t, latents).prev_sample

        samples, samples_depth = self.decode_latents(
            latents.to(self.vae.dtype) if self.vae is not None else latents,
            return_tensor=return_tensor,
        )
        return samples, samples_depth

    def sample_actions(
        self,
        states: torch.Tensor,
        caption: str | list[str] = "",
        input_images: PIL.Image.Image | list | None = None,
        num_images_per_prompt: int = 1,
        history_subtask_text: str | list[str] | None = None,
        subtask_text: str | list[str] | None = None,
        *,
        world_kv_enabled: bool | None = None,
        return_world_kv_enabled: bool = False,
    ):
        """Sample actions and optionally return the per-sample WE admission."""
        provided_subtask_text = subtask_text
        device = next(self.parameters()).device

        if not isinstance(caption, list):
            caption = [caption]

        input_images = self._normalize_input_images(input_images)
        bsz = len(caption)
        history_subtask_text = self._as_batch_list(history_subtask_text, bsz)
        language_mode = "language" in str(self.config.training_mode)

        if language_mode:
            if provided_subtask_text is None:
                subtask_text = self.generate_subtask(
                    caption=caption,
                    input_images=input_images,
                    history_subtask_text=history_subtask_text,
                )
            else:
                subtask_text = provided_subtask_text
            subtask_text = self._as_batch_list(subtask_text, bsz)
        else:
            subtask_text = None

        tokenize_func = self.get_tokenize_fn()
        tokenizer = self.get_tokenizer()

        input_ids, attention_mask, pixel_values, image_sizes = tokenize_func(
            tokenizer,
            caption,
            input_images,
            training_mode="action",
            history_subtask_text=history_subtask_text if language_mode else None,
            target_subtask_text=subtask_text if language_mode else None,
        )

        # Repeat pixel_values and conditions for each image per prompt
        input_ids = input_ids.to(device=device).repeat_interleave(
            num_images_per_prompt, dim=0
        )
        attention_mask = attention_mask.to(device=device).repeat_interleave(
            num_images_per_prompt, dim=0
        )
        pixel_values = (
            pixel_values.to(device=device)
            .reshape(bsz, -1, *pixel_values.shape[1:])
            .repeat_interleave(num_images_per_prompt, dim=0)
            .flatten(0, 1)
            if pixel_values is not None
            else None
        )
        image_sizes = (
            image_sizes.to(device=device).repeat_interleave(
                num_images_per_prompt, dim=0
            )
            if image_sizes is not None
            else None
        )

        states = states.unsqueeze(1)

        mllm_output = self.model.mllm_backbone(
            input_ids=input_ids,
            pixel_values=pixel_values,
            image_grid_thw=image_sizes,
            attention_mask=attention_mask,
            output_hidden_states=True,
            use_cache=False,
        )

        action_prompt_embeds = self.model.encode_condition_action(
            input_ids=input_ids,
            mllm_output=mllm_output,
        )

        world_kv = world_indices = world_kv_refresh = None
        world_kv_admitted = torch.zeros(bsz, dtype=torch.bool, device=device)
        routing_mode = self.config.world_kv_condition_mode
        if world_kv_enabled is True and routing_mode == "none":
            raise ValueError("This checkpoint does not support World Expert conditioning.")
        if routing_mode != "none" and world_kv_enabled is not False:
            world_gate = (
                keyframe_gate_from_logits(
                    self.model.keyframe_head(action_prompt_embeds[-1]),
                    self.config.keyframe_gate_tau,
                )
                if world_kv_enabled is None and routing_mode == "gated"
                else torch.ones(action_prompt_embeds[0].shape[0], device=device, dtype=torch.bool)
            )
            world_kv_admitted = world_gate
            if world_gate.any():
                prompt_embeds, world_attention_mask = self.model.encode_condition(
                    input_ids=input_ids, attention_mask=attention_mask, mllm_output=mllm_output,
                    action_cond_features=None,
                )
                world_kv_refresh, world_indices = self.prepare_world_kv_refresh(
                    prompt_embeds, world_attention_mask, world_gate,
                )
        pred_actions = self.model.action_expert.predict_action(
            action_prompt_embeds, states,
            world_kv=world_kv, world_indices=world_indices,
            world_kv_refresh=world_kv_refresh,
        )
        actions = pred_actions.detach().cpu().to(torch.float32).numpy()[0]
        if return_world_kv_enabled:
            world_kv_admitted = world_kv_admitted.detach().cpu()
        if return_world_kv_enabled:
            return actions, world_kv_admitted
        return actions
