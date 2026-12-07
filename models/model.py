import contextlib
import math
import os
from pathlib import Path
import torch
from .world_kv import WorldKVCapture, WorldSelfKVProcessor

from torch import nn
from typing import Any, List

from diffusers.models.normalization import RMSNorm
from diffusers import SanaTransformer2DModel
from diffusers.models.modeling_outputs import Transformer2DModelOutput
from transformers import PretrainedConfig, PreTrainedModel, AutoProcessor
from transformers import (
    AutoModelForImageTextToText,
    Qwen3VLConfig,
    Qwen3VLForConditionalGeneration,
    Qwen2Config,
)

from models.transformer_encoder import Qwen2Encoder
from utils.training_mode import resolve_world_modalities
from .action_model.action_model import LayerwiseFlowmatchingActionHead
from .key_interval import KeyFrameHead


RYNNBRAIN_PATH = "checkpoints/rynnbrain-2b"
SANA_PATH = "checkpoints/sana-600m-64ch"


def resolve_component_path(identifier):
    path = Path(identifier).expanduser()
    # Evaluation runs from the simulator checkout with the project on PYTHONPATH.
    if path.parts and path.parts[0] == "checkpoints":
        path = Path(__file__).resolve().parents[1] / path
    return str(path)


class MLLMInContextConfig(PretrainedConfig):
    def __init__(
        self,
        mllm_id: str = RYNNBRAIN_PATH,
        diffusion_model_id: str = SANA_PATH,
        in_channels: int = 64,
        input_size: int = 16,
        num_metaqueries: int = 64,
        _gradient_checkpointing: bool = False,
        max_input_text_tokens: int = 256,
        connector_num_hidden_layers: int = 1,
        system_prompt: str = "",
        action_condition_type: str = "no_action_condition",
        max_action_dim: int = 16,
        max_state_dim: int = 16,
        chunk_size: int = 32,
        use_history_obs: bool = True,
        training_mode: str = "image_action_depth_flow",
        use_begin_frame_context: bool = False,
        num_inference_timesteps: int = 32,
        num_target_vision_tokens: int = 0,
        add_pos_embed: bool = True,
        max_seq_len: int = 1024,
        noise_beta_alpha: float = 1.5,
        noise_beta_beta: float = 1.0,
        num_timestep_buckets: int = 1000,
        noise_s: float = 0.999,
        keyframe_head_enabled: bool = True,
        world_kv_condition_mode: str = "gated",
        world_kv_train_gate: str = "label",
        world_kv_time_strategy: str = "quantile_groups",
        world_kv_solver: str = "euler",
        world_kv_num_inference_steps: int = 8,
        world_kv_train_on_repeats: int = 8,
        keyframe_loss_weight: float = 0.005,
        keyframe_gate_tau: float = 0.7,
        diffusion_model_cfg: dict[str, Any] | None = None,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.mllm_id = mllm_id
        self.diffusion_model_id = diffusion_model_id
        self.in_channels = in_channels
        self.input_size = input_size
        self.num_metaqueries = num_metaqueries
        self._gradient_checkpointing = _gradient_checkpointing
        self.max_input_text_tokens = max_input_text_tokens
        self.connector_num_hidden_layers = connector_num_hidden_layers
        self.system_prompt = system_prompt
        self.action_condition_type = action_condition_type
        self.max_action_dim = max_action_dim
        self.max_state_dim = max_state_dim
        self.chunk_size = chunk_size
        self.use_history_obs = use_history_obs
        self.training_mode = training_mode
        self.use_begin_frame_context = use_begin_frame_context
        self.num_inference_timesteps = num_inference_timesteps
        self.num_target_vision_tokens = num_target_vision_tokens
        self.add_pos_embed = add_pos_embed
        self.max_seq_len = max_seq_len
        self.noise_beta_alpha = noise_beta_alpha
        self.noise_beta_beta = noise_beta_beta
        self.num_timestep_buckets = num_timestep_buckets
        self.noise_s = noise_s
        self.keyframe_head_enabled = keyframe_head_enabled
        self.world_kv_condition_mode = world_kv_condition_mode
        self.world_kv_train_gate = world_kv_train_gate
        if world_kv_time_strategy != "quantile_groups" or world_kv_solver != "euler" or kwargs.get("keyframe_depth_enabled", False):
            raise ValueError("KIWI requires quantile-group Euler conditioning without a depth adapter")
        self.world_kv_time_strategy = world_kv_time_strategy
        self.world_kv_solver = world_kv_solver
        self.world_kv_num_inference_steps = world_kv_num_inference_steps
        self.world_kv_train_on_repeats = world_kv_train_on_repeats
        self.keyframe_loss_weight = keyframe_loss_weight
        self.keyframe_gate_tau = keyframe_gate_tau
        self.diffusion_model_cfg = diffusion_model_cfg or {}

class MLLMInContext(PreTrainedModel):
    def __init__(
        self,
        config: MLLMInContextConfig,
        load_component_weights: bool,
    ) -> None:
        super().__init__(config)
        self._gradient_checkpointing = config._gradient_checkpointing
        self.config = config

        mllm_path = resolve_component_path(config.mllm_id)
        attention = os.environ.get("KIWI_ATTN_IMPLEMENTATION", "flash_attention_2")
        if load_component_weights:
            self.mllm_backbone = Qwen3VLForConditionalGeneration.from_pretrained(
                mllm_path, attn_implementation=attention, dtype=torch.bfloat16
            )
        else:
            self.mllm_backbone = AutoModelForImageTextToText.from_config(
                Qwen3VLConfig.from_pretrained(mllm_path),
                attn_implementation=attention,
            )
        self.mllm_backbone.model.config.use_sliding_window = False
        self.mllm_backbone.model.config.sliding_window = None
        self.num_embeddings = self.mllm_backbone.get_input_embeddings().num_embeddings

        new_vocab_size = (
            self.num_embeddings
            + config.num_metaqueries + 2
        )

        self.mllm_backbone.resize_token_embeddings(new_vocab_size, mean_resizing=load_component_weights)

        self.mllm_hidden_size = self.mllm_backbone.config.text_config.hidden_size
        self.tokenizer = AutoProcessor.from_pretrained(
            mllm_path, min_pixels=224 * 224, max_pixels=960 * 24 * 24
        )
        self.tokenizer.tokenizer.padding_side = "left"
        self.tokenizer.resize_fn = None
        self.tokenizer.max_input_text_tokens = config.max_input_text_tokens
        self.tokenizer.num_metaqueries = config.num_metaqueries
        self.tokenizer.system_prompt = config.system_prompt
        self.tokenizer.use_begin_frame_context = config.use_begin_frame_context
        self.pad_token_id = getattr(
            self.tokenizer, "tokenizer", self.tokenizer
        ).pad_token_id

        tokenizer = getattr(self.tokenizer, "tokenizer", self.tokenizer)
        tokenizer.add_special_tokens(
            {
                "additional_special_tokens": [
                    f"<pad_token_{i}>"
                    for i in range(self.num_embeddings - len(tokenizer))
                ]
            }
        )

        if config.num_metaqueries > 0:
            tokenizer.add_special_tokens(
                {
                    "additional_special_tokens": ["<begin_of_img>", "<end_of_img>"]
                    + [f"<img{i}>" for i in range(self.tokenizer.num_metaqueries)]
                }
            )
            self.boi_token_id = tokenizer.convert_tokens_to_ids("<begin_of_img>")
            self.eoi_token_id = tokenizer.convert_tokens_to_ids("<end_of_img>")

        self.vision_start_token_id = tokenizer.convert_tokens_to_ids("<|vision_start|>")
        self.vision_end_token_id = tokenizer.convert_tokens_to_ids("<|vision_end|>")
        self.im_end_token_id = tokenizer.convert_tokens_to_ids("<|im_end|>")

        sana_path = resolve_component_path(config.diffusion_model_id)
        if load_component_weights:
            self.world_expert = SanaTransformer2DModel.from_pretrained(
                sana_path, subfolder="transformer", torch_dtype=torch.bfloat16, use_safetensors=True
            )
        else:
            self.world_expert = SanaTransformer2DModel.from_config(
                SanaTransformer2DModel.load_config(sana_path, subfolder="transformer")
            )

        input_scale = math.sqrt(5.5)

        self.connector_in_dim = self.mllm_hidden_size
        self.connector_out_dim = (
            getattr(self.world_expert.config, "caption_channels", None)
            or getattr(self.world_expert.config, "encoder_hid_dim", None)
            or getattr(self.world_expert.config, "cross_attention_dim", None)
        )

        norm = RMSNorm(self.connector_out_dim, eps=1e-5, elementwise_affine=True)
        with torch.no_grad():
            norm.weight.fill_(input_scale)

        encoder = Qwen2Encoder(
            Qwen2Config(
                hidden_size=self.connector_in_dim,
                intermediate_size=self.connector_in_dim * 4,
                num_hidden_layers=config.connector_num_hidden_layers,
                num_attention_heads=self.connector_in_dim // 64,
                num_key_value_heads=self.connector_in_dim // 64,
                initializer_range=0.014,
                use_cache=False,
                rope=True,
                qk_norm=True,
            ),
        )
        self.connector = nn.Sequential(
            encoder,
            nn.Linear(self.connector_in_dim, self.connector_out_dim),
            nn.GELU(approximate="tanh"),
            nn.Linear(self.connector_out_dim, self.connector_out_dim),
            norm,
        )

        self.action_expert = LayerwiseFlowmatchingActionHead(
            config=self.config,
            num_vl_layers=self.mllm_backbone.config.text_config.num_hidden_layers,
            vl_hidden_dim=self.mllm_hidden_size,
        )

        if config.world_kv_condition_mode != "none":
            for block in self.world_expert.transformer_blocks:
                block.attn1.set_processor(WorldSelfKVProcessor())

        self.keyframe_head = None
        if config.keyframe_head_enabled:
            # Keep shared module initialization identical across KIP ablations.
            with torch.random.fork_rng(devices=[]):
                self.keyframe_head = KeyFrameHead(
                    hidden=self.mllm_hidden_size, proj=256, num_tokens=config.num_metaqueries,
                    chunk=config.chunk_size, num_heads=4, ffn_dim=512,
                )

        if config._gradient_checkpointing:
            try:
                self.mllm_backbone.gradient_checkpointing_enable({"use_reentrant": False})
            except:
                pass
            if not isinstance(self.connector, nn.Identity):
                for module in self.connector:
                    if isinstance(module, Qwen2Encoder):
                        module.gradient_checkpointing_enable({"use_reentrant": False})
            self.world_expert.enable_gradient_checkpointing()

        if "raw_action" in self.config.action_condition_type:
            self.action_encoder = nn.Sequential(
                nn.Linear(self.config.max_action_dim, 1024),
                nn.ReLU(),
                nn.Linear(1024, self.mllm_hidden_size)
            )
        elif "learnable_action_token" in self.config.action_condition_type:
            self.learnable_action_token = nn.Parameter(torch.zeros(1, self.config.chunk_size, self.mllm_hidden_size))

    def get_tokenizer(self):
        return self.tokenizer

    def get_tokenize_fn(self):
        return self.tokenize

    def get_resize_fn(self):
        return self.resize_fn

    @staticmethod
    @torch.no_grad()
    def tokenize(
        tokenizer,
        caption,
        image=None,
        text_response=None,
        add_generation_prompt=True,
        training_mode="image",
        history_subtask_text=None,
        target_subtask_text=None,
        append_metaquery=True,
        return_subtask_labels=False,
    ):
        if not isinstance(caption, List):
            caption = [caption]

        def as_list(value, default=""):
            if value is None:
                return [default for _ in caption]
            if isinstance(value, List):
                return value
            return [value for _ in caption]

        prefix = (
            [
                {
                    "role": "system",
                    "content": (
                        [{"type": "text", "text": tokenizer.system_prompt}]
                    ),
                },
            ]
            if tokenizer.system_prompt is not None
            else []
        )

        supervise_rgb, auxiliary = resolve_world_modalities(training_mode)
        suffix = ""
        if (
            append_metaquery
            and add_generation_prompt
            and tokenizer.num_metaqueries > 0
            and (
                "action" in training_mode.split("_")
                or supervise_rgb
                or auxiliary is not None
            )
        ):
            suffix = (
                "\n<begin_of_img>"
                + "".join([f"<img{i}>" for i in range(tokenizer.num_metaqueries)])
                + "<end_of_img><|im_end|>"
            )

        caption = [
            tokenizer.decode(
                tokenizer(text=cap, return_tensors="pt", padding=False).input_ids[
                    0, : tokenizer.max_input_text_tokens
                ]
            )
            for cap in caption
        ]

        use_subtask_prompt = (
            history_subtask_text is not None
            or target_subtask_text is not None
            or return_subtask_labels
        )
        if use_subtask_prompt and target_subtask_text is None and text_response is not None:
            target_subtask_text = text_response
        history_subtask_text = as_list(history_subtask_text)
        target_subtask_text = as_list(target_subtask_text)

        if image is not None:
            if not isinstance(image, list):
                image = [image]
            for i, img in enumerate(image):
                if img is not None and not isinstance(img, list):
                    image[i] = [img]
            if tokenizer.resize_fn is not None:
                image = [
                    [tokenizer.resize_fn(sub_img) for sub_img in imgs] if imgs else None
                    for imgs in image
                ]

            kwargs = {"images": [imgs for imgs in image if imgs]}
        else:
            image = [None for _ in caption]
            kwargs = dict()

        conversations = []
        for cap, imgs, history_subtask in zip(caption, image, history_subtask_text):
            if use_subtask_prompt:
                content = [{"type": "text", "text": f"Instruction: {cap}"}]
                if getattr(tokenizer, "use_begin_frame_context", False):
                    image_start = 0
                    if imgs:
                        content.append({"type": "image"})
                        image_start = 1
                    if imgs and history_subtask:
                        content.append({"type": "text", "text": f"Previous subtask: {history_subtask}"})
                        content.append({"type": "image"})
                        image_start = 2
                    if imgs:
                        content += [{"type": "image"} for _ in imgs[image_start:]]
                else:
                    image_start = 0
                    if imgs and history_subtask:
                        content.append({"type": "image"})
                        content.append({"type": "text", "text": f"Previous subtask: {history_subtask}"})
                        image_start = 1
                    if imgs:
                        content += [{"type": "image"} for _ in imgs[image_start:]]
                content.append({"type": "text", "text": "Current subtask:"})
            else:
                content = (
                    [{"type": "image"} for _ in imgs] + [{"type": "text", "text": cap}]
                    if imgs
                    else [{"type": "text", "text": cap}]
                )

            conversations.append(
                prefix
                + [
                    {
                        "role": "user",
                        "content": content,
                    },
                ]
            )

        base_prompts = [
            tokenizer.apply_chat_template(conv, add_generation_prompt=True)
            for conv in conversations
        ]
        if use_subtask_prompt:
            response_prompts = [
                prompt + str(response).strip()
                for prompt, response in zip(base_prompts, target_subtask_text)
            ]
            prompts = [p + suffix for p in response_prompts]
        else:
            prompts = base_prompts
            if text_response is not None:
                prompts = [p + t.strip() for p, t in zip(prompts, text_response)]
            prompts = [p + suffix for p in prompts]


        text_inputs = tokenizer(
            text=prompts,
            return_tensors="pt",
            padding=True,
            do_rescale=False,
            # do_rescale=True,
            **kwargs,
        )

        if "pixel_values" in text_inputs:
            text_inputs["pixel_values"] = text_inputs["pixel_values"].unsqueeze(0)

        subtask_labels = None
        if return_subtask_labels:
            base_tokenizer = getattr(tokenizer, "tokenizer", tokenizer)
            im_end_token_id = base_tokenizer.convert_tokens_to_ids("<|im_end|>")
            base_inputs = tokenizer(
                text=base_prompts,
                return_tensors="pt",
                padding=True,
                do_rescale=False,
                **kwargs,
            )
            response_inputs = tokenizer(
                text=response_prompts,
                return_tensors="pt",
                padding=True,
                do_rescale=False,
                **kwargs,
            )
            labels = torch.full_like(text_inputs["input_ids"], -100)
            full_lengths = text_inputs["attention_mask"].sum(dim=1)
            base_lengths = base_inputs["attention_mask"].sum(dim=1)
            response_lengths = response_inputs["attention_mask"].sum(dim=1)
            seq_len = text_inputs["input_ids"].shape[1]
            for batch_idx in range(text_inputs["input_ids"].shape[0]):
                offset = seq_len - int(full_lengths[batch_idx].item())
                start = offset + int(base_lengths[batch_idx].item())
                end = offset + int(response_lengths[batch_idx].item())
                if end > start:
                    labels[batch_idx, start:end] = text_inputs["input_ids"][batch_idx, start:end]
                    if end < seq_len:
                        labels[batch_idx, end] = im_end_token_id
            subtask_labels = labels


        if "pixel_values" in text_inputs:
            output = (
                text_inputs["input_ids"],
                text_inputs["attention_mask"],
                text_inputs["pixel_values"],
                text_inputs.get("image_grid_thw", text_inputs.get("image_sizes")),
            )
        else:
            output = (
                text_inputs["input_ids"],
                text_inputs["attention_mask"],
            )

        if return_subtask_labels:
            output = output + (subtask_labels,)

        return output


    def extract_metaquery_layers(self, input_ids, mllm_output):
        """Extract all embedding/Transformer MetaQuery slices from an MLLM output."""
        prompt_embeds = mllm_output.hidden_states
        boi_pos = torch.where(input_ids == self.boi_token_id)[1]
        eoi_pos = torch.where(input_ids == self.eoi_token_id)[1]

        batch_size, seq_len = input_ids.shape
        if boi_pos.numel() != batch_size or eoi_pos.numel() != batch_size:
            raise ValueError("every sample must contain exactly one MetaQuery token block")
        indices = torch.arange(seq_len, device=input_ids.device)[None, :].expand(
            batch_size, -1
        )
        mask = (indices > boi_pos[:, None]) & (indices < eoi_pos[:, None])
        mask = mask.to(prompt_embeds[0].device)

        return [
            layer[mask].view(batch_size, -1, layer.size(-1))
            for layer in prompt_embeds
        ]

    def encode_condition_action(
        self, input_ids, mllm_output, metaquery_layers=None, **kwargs
    ):
        prompt_embeds_all_layer = (
            metaquery_layers
            if metaquery_layers is not None
            else self.extract_metaquery_layers(input_ids, mllm_output)
        )
        expected_layers = len(self.action_expert.model.transformer_blocks)
        return prompt_embeds_all_layer[-expected_layers:]


    def encode_condition(
        self, input_ids, attention_mask, mllm_output, action_cond_features,
        current_image_index=None, metaquery_layers=None, **kwargs
    ):
        prompt_embeds = (
            metaquery_layers
            if metaquery_layers is not None
            else self.extract_metaquery_layers(input_ids, mllm_output)
        )  # input embedding plus every Transformer-layer MetaQuery slice.
        embeddings = mllm_output.hidden_states[0]  # the embedding of inputs for Transformer.

        repeats = 1 if action_cond_features is None else action_cond_features.shape[0] // input_ids.shape[0]
        if current_image_index is None:
            current_image_index = torch.full(
                (input_ids.shape[0],),
                1 if self.config.use_history_obs else 0,
                dtype=torch.long,
                device=input_ids.device,
            )
        elif not isinstance(current_image_index, torch.Tensor):
            current_image_index = torch.tensor(current_image_index, dtype=torch.long, device=input_ids.device)
        else:
            current_image_index = current_image_index.to(device=input_ids.device, dtype=torch.long)

        if repeats > 1:
            input_ids = input_ids.repeat_interleave(repeats, dim=0)
            attention_mask = attention_mask.repeat_interleave(repeats, dim=0)
            embeddings = embeddings.repeat_interleave(repeats, dim=0)
            prompt_embeds =[p.repeat_interleave(repeats, dim=0) for p in prompt_embeds]
            current_image_index = current_image_index.repeat_interleave(repeats, dim=0)

        if self.tokenizer.num_metaqueries > 0:
            # Get positions for all sequences in batch at once
            boi_pos = torch.where(input_ids == self.boi_token_id)[1]
            eoi_pos = torch.where(input_ids == self.eoi_token_id)[1]

            def get_vision_positions(input_ids, token_id, image_indices):
                positions = torch.full((input_ids.size(0),), -1, dtype=torch.long, device=input_ids.device)
                rows, cols = torch.where(input_ids == token_id)
                for r in rows.unique():
                    cols_r = cols[rows == r].sort().values
                    image_idx = min(int(image_indices[r].item()), cols_r.numel() - 1)
                    positions[r] = cols_r[image_idx]
                return positions

            vision_start = get_vision_positions(input_ids, self.vision_start_token_id, current_image_index)
            vision_end = get_vision_positions(input_ids, self.vision_end_token_id, current_image_index)


            # Create mask for selecting tokens between BOI and EOI
            batch_size, seq_len = input_ids.shape
            indices = torch.arange(seq_len, device=input_ids.device)[None, :].expand(
                batch_size, -1
            )

            prompt_embeds_mask = (indices > boi_pos[:, None]) & (indices < eoi_pos[:, None])
            embeddings_mask = (indices > vision_start[:, None]) & (indices < vision_end[:, None])

            embeddings = embeddings[embeddings_mask].view(
                batch_size, -1, embeddings.size(-1)
            )

            prefix_tensors =[embeddings, action_cond_features] if action_cond_features is not None else [embeddings]
            prompt_embeds_all_layer = [
                self.connector(torch.cat(prefix_tensors + [prompt_embeds_layer], dim=1))
                for prompt_embeds_layer in prompt_embeds
            ]

            expected_layers = len(self.world_expert.transformer_blocks)

            mid_mask =[
                torch.ones(batch_size, action_cond_features.shape[1], dtype=attention_mask.dtype, device=attention_mask.device)
            ] if action_cond_features is not None else[]

            attention_mask = torch.cat([
                attention_mask[embeddings_mask].view(batch_size, -1),
                *mid_mask,
                attention_mask[prompt_embeds_mask].view(batch_size, -1)
            ], dim=1)

        return prompt_embeds_all_layer[-expected_layers:], attention_mask


    def forward(self, hidden_states, timestep, encoder_hidden_states=None, encoder_attention_mask=None,
                return_world_kv=False, world_kv_indices=None):

        attention_mask = None
        guidance = None
        controlnet_block_samples = None
        hidden_states_dtype = hidden_states[0].dtype

        if attention_mask is not None and attention_mask.ndim == 2:
            attention_mask = (1 - attention_mask.to(hidden_states_dtype)) * -10000.0
            attention_mask = attention_mask.unsqueeze(1)

        if encoder_attention_mask is not None and encoder_attention_mask.ndim == 2:
            encoder_attention_mask = (1 - encoder_attention_mask.to(hidden_states_dtype)) * -10000.0
            encoder_attention_mask = encoder_attention_mask.unsqueeze(1)

        # 1. Input
        batch_size, num_channels, height, width = hidden_states.shape
        p = self.world_expert.config.patch_size
        post_patch_height, post_patch_width = height // p, width // p

        hidden_states = self.world_expert.patch_embed(hidden_states)

        if guidance is not None:
            timestep, embedded_timestep = self.world_expert.time_embed(
                timestep, guidance=guidance, hidden_dtype=hidden_states_dtype
            )
        else:
            timestep, embedded_timestep = self.world_expert.time_embed(
                timestep, batch_size=batch_size, hidden_dtype=hidden_states_dtype
            )

        encoder_hidden_states =[
            self.world_expert.caption_norm(
                self.world_expert.caption_projection(encoder_hidden_state).view(batch_size, -1, hidden_states.shape[-1])
            )
            for encoder_hidden_state in encoder_hidden_states
        ]

        # 2. Transformer blocks
        capture = (
            WorldKVCapture(self.world_expert.transformer_blocks, world_kv_indices)
            if return_world_kv
            else None
        )
        with capture if capture is not None else contextlib.nullcontext() as captured:
            # KV is an autograd side output, so checkpoint replay would detach the
            # World-to-Action path.
            if (
                torch.is_grad_enabled()
                and self.world_expert.gradient_checkpointing
                and not return_world_kv
            ):
                for index_block, block in enumerate(self.world_expert.transformer_blocks):
                    hidden_states = self.world_expert._gradient_checkpointing_func(
                        block,
                        hidden_states,
                        attention_mask,
                        encoder_hidden_states[index_block],
                        encoder_attention_mask,
                        timestep,
                        post_patch_height,
                        post_patch_width,
                    )
                    if controlnet_block_samples is not None and 0 < index_block <= len(controlnet_block_samples):
                        hidden_states = hidden_states + controlnet_block_samples[index_block - 1]

            else:
                for index_block, block in enumerate(self.world_expert.transformer_blocks):
                    hidden_states = block(
                        hidden_states,
                        attention_mask,
                        encoder_hidden_states[index_block],
                        encoder_attention_mask,
                        timestep,
                        post_patch_height,
                        post_patch_width,
                    )
                    if controlnet_block_samples is not None and 0 < index_block <= len(controlnet_block_samples):
                        hidden_states = hidden_states + controlnet_block_samples[index_block - 1]

        # 3. Normalization
        hidden_states = self.world_expert.norm_out(hidden_states, embedded_timestep, self.world_expert.scale_shift_table)

        hidden_states = self.world_expert.proj_out(hidden_states)

        # 5. Unpatchify
        hidden_states = hidden_states.reshape(
            batch_size, post_patch_height, post_patch_width, self.world_expert.config.patch_size, self.world_expert.config.patch_size, -1
        )
        hidden_states = hidden_states.permute(0, 5, 1, 3, 2, 4)
        output = hidden_states.reshape(batch_size, -1, post_patch_height * p, post_patch_width * p)

        if return_world_kv:
            world_kv = captured.values()
            return output, world_kv
        return Transformer2DModelOutput(sample=output).sample
