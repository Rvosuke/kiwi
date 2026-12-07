# Copyright 2025 NVIDIA Corp. and affiliates. All rights reserved.
# Modified by [Junqiu YU/ Fudan University] in [2025].
# Modification: [rm and add some connect adapter to match with starVLA, e.g., "rm "].



from dataclasses import dataclass, field

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.checkpoint import checkpoint
from torch.distributions import Beta
from transformers import PretrainedConfig
from transformers.feature_extraction_utils import BatchFeature

from .action_encoder import (
    SinusoidalPositionalEncoding,
    swish,
)

from .cross_attention_dit import DiT, SelfAttentionTransformer
from ..world_kv import ActionWorldKVProcessor, world_kv_quantile_boundaries

# TODO try to meger DiT Modules with follow_match_head, they are just the same arch, but diff loss, use diffusers package will be simple

class CategorySpecificLinear(nn.Module):
    def __init__(self, num_categories, input_dim, hidden_dim):
        super().__init__()
        self.num_categories = num_categories
        # For each category, we have separate weights and biases.
        self.W = nn.Parameter(0.02 * torch.randn(num_categories, input_dim, hidden_dim))
        self.b = nn.Parameter(torch.zeros(num_categories, hidden_dim))

    def forward(self, x, cat_ids):
        selected_W = self.W[cat_ids]
        selected_b = self.b[cat_ids]
        # import ipdb; ipdb.set_trace()
        return torch.bmm(x, selected_W) + selected_b.unsqueeze(1)


class CategorySpecificMLP(nn.Module):
    def __init__(self, num_categories, input_dim, hidden_dim, output_dim):
        super().__init__()
        self.num_categories = num_categories
        self.layer1 = CategorySpecificLinear(num_categories, input_dim, hidden_dim)
        self.layer2 = CategorySpecificLinear(num_categories, hidden_dim, output_dim)

    def forward(self, x, cat_ids):
        hidden = F.relu(self.layer1(x, cat_ids))
        return self.layer2(hidden, cat_ids)



class MLP(nn.Module):
    def __init__(self, input_dim, hidden_dim=1024, output_dim=2048):
        super().__init__()
        self.layer1 = nn.Linear(input_dim, hidden_dim)
        self.layer2 = nn.Linear(hidden_dim, output_dim)

    def forward(self, x):
        return self.layer2(F.relu(self.layer1(x)))


class ActionEncoder(nn.Module):
    def __init__(self, action_dim, hidden_size):
        super().__init__()
        self.hidden_size = hidden_size
        self.action_dim = action_dim
        self.layer1 = nn.Linear(action_dim, hidden_size)
        self.layer2 = nn.Linear(2 * hidden_size, hidden_size)
        self.layer3 = nn.Linear(hidden_size, hidden_size)
        self.pos_encoding = SinusoidalPositionalEncoding(hidden_size)

    def forward(self, actions, timesteps):
        """
        actions:   shape (B, T, action_dim)
        timesteps: shape (B,)  -- a single scalar per batch item
        returns:   shape (B, T, hidden_size)
        """
        B, T, _ = actions.shape

        # 1) Expand each batch's single scalar time 'tau' across all T steps
        #    so that shape => (B, T)
        #    e.g. if timesteps is (B,), replicate across T
        if timesteps.dim() == 1 and timesteps.shape[0] == B:
            # shape (B,) => (B,T)
            timesteps = timesteps.unsqueeze(1).expand(-1, T)
        else:
            raise ValueError(
                "Expected `timesteps` to have shape (B,) so we can replicate across T."
            )

        # 2) Standard action MLP step for shape => (B, T, w)
        a_emb = self.layer1(actions)

        # 3) Get the sinusoidal encoding (B, T, w)
        tau_emb = self.pos_encoding(timesteps).to(dtype=a_emb.dtype)

        # 4) Concat along last dim => (B, T, 2w), then layer2 => (B, T, w), swish
        x = torch.cat([a_emb, tau_emb], dim=-1)
        x = swish(self.layer2(x))

        # 5) Finally W3 => (B, T, w)
        x = self.layer3(x)
        return x



# DiTConfig = {"num_layers": 36, "input_embedding_dim": 2048, "attention_head_dim": 64, "num_attention_heads": 32}
# DiTConfig = {"num_layers": 36, "input_embedding_dim": 512, "attention_head_dim": 32, "num_attention_heads": 16}

class LayerwiseFlowmatchingActionHead(nn.Module):
    def __init__(
        self,
        config,
        **kwargs,
    ):
        super().__init__()
        diffusion_model_cfg = config.diffusion_model_cfg

        self.model = DiT(**diffusion_model_cfg)
        if config.world_kv_condition_mode != "none":
            for block in self.model.transformer_blocks:
                block.attn1.set_processor(ActionWorldKVProcessor())
        self.model.gradient_checkpointing = config._gradient_checkpointing
        self.input_embedding_dim = diffusion_model_cfg["input_embedding_dim"]
        self.action_dim = config.max_action_dim
        self.action_horizon = config.chunk_size
        self.num_inference_timesteps = config.num_inference_timesteps

        self.state_encoder = MLP(
            input_dim=config.max_state_dim,
            hidden_dim=self.input_embedding_dim,
            output_dim=self.input_embedding_dim,
        ) if config.max_state_dim else None

        self.action_encoder = ActionEncoder(
            action_dim=config.max_action_dim,
            hidden_size=self.input_embedding_dim,
        )
        self.action_decoder = MLP(
            input_dim=self.input_embedding_dim,
            hidden_dim=self.input_embedding_dim,
            output_dim=self.action_dim,
        )

        if config.add_pos_embed:
            self.position_embedding = nn.Embedding(config.max_seq_len, self.input_embedding_dim)
            nn.init.normal_(self.position_embedding.weight, mean=0.0, std=0.02)

        self.beta_dist = Beta(torch.tensor(config.noise_beta_alpha).to(torch.float32), torch.tensor(config.noise_beta_beta).to(torch.float32))
        # self.beta_dist = Beta(config.noise_beta_alpha, config.noise_beta_beta)
        self.num_timestep_buckets = config.num_timestep_buckets
        self.config = config



    def sample_time(self, batch_size, device, dtype):
        sample = self.beta_dist.sample([batch_size]).to(device, dtype=dtype)
        # return (self.config.noise_s - sample) / self.config.noise_s
        return self.config.noise_s * (1 - sample)

    def sample_grouped_time(self, world_quantiles, enabled, dtype):
        batch = world_quantiles.shape[0]
        device = world_quantiles.device
        time = self.sample_time(batch * self.config.repeated_diffusion_steps, device, dtype)
        repeats = (
            self.config.repeated_diffusion_steps
            if self.config.world_kv_condition_mode == "always"
            else self.config.world_kv_train_on_repeats
        )
        copies = torch.arange(repeats, device=device)
        world_indices = (copies[:, None] * batch + enabled[None, :]).flatten()
        boundaries = world_kv_quantile_boundaries(self.config, device)
        groups = torch.bucketize(world_quantiles[enabled], boundaries[1:-1], right=True)
        lower = boundaries[groups].repeat(repeats)
        upper = boundaries[groups + 1].repeat(repeats)
        quantiles = lower + (upper - lower) * torch.rand_like(lower)
        beta = (1 - quantiles).pow(1 / self.config.noise_beta_alpha).to(dtype)
        time[world_indices] = self.config.noise_s * (1 - beta)
        return time, world_indices

    def prepare_input(self, batch: dict) -> BatchFeature:
        return BatchFeature(data=batch)

    def _apply_layerwise_cross_attention(self, saction_embs, vl_embs_list, temb,
                                        world_kv, world_indices):
        """
        Apply layerwise cross-attention between state-action embeddings and vision-language embeddings.

        Args:
            saction_embs: Tensor of shape (B, seq_length, embedding_dim)
            vl_embs_list: List of tensors, each of shape (B, seq_length, embedding_dim)
            temb: Tensor of shape (B, embedding_dim)

        Returns:
            hidden_states: Tensor of shape (B, seq_length, embedding_dim)
        """
        hidden_states = saction_embs
        for layer_idx, block in enumerate(self.model.transformer_blocks):
            layer_world_kv = None if world_kv is None else world_kv[layer_idx]
            if layer_world_kv is not None and layer_world_kv[0].shape[0] != world_indices.shape[0]:
                # Expand only the current layer so all repeated KV copies do not coexist.
                repeats = world_indices.shape[0] // layer_world_kv[0].shape[0]
                layer_world_kv = tuple(x.repeat(repeats, 1, 1, 1) for x in layer_world_kv)
            # cross_and_self_feature = torch.cat((vl_embs_list[layer_idx], hidden_states), dim=1)
            if layer_idx % 2 == 1 and self.model.config.interleave_self_attention:
                def block_forward(hidden, time_embedding, current_block=block, current_world_kv=layer_world_kv):
                    return current_block(
                        hidden_states=hidden,
                        attention_mask=None,
                        encoder_hidden_states=None,
                        encoder_attention_mask=None,
                        temb=time_embedding,
                        world_kv=current_world_kv, world_indices=world_indices,
                    )

                block_inputs = (hidden_states, temb)
            else:
                def block_forward(hidden, encoder_hidden, time_embedding, encoder_mask,
                                  current_block=block, current_world_kv=layer_world_kv):
                    return current_block(
                        hidden_states=hidden,
                        encoder_hidden_states=encoder_hidden,
                        encoder_attention_mask=encoder_mask,
                        temb=time_embedding,
                        world_kv=current_world_kv, world_indices=world_indices,
                    )

                block_inputs = (hidden_states, vl_embs_list[layer_idx], temb, None)
            if self.training and self.model.gradient_checkpointing:
                hidden_states = checkpoint(
                    block_forward,
                    *block_inputs,
                    use_reentrant=False,
                )
            else:
                hidden_states = block_forward(*block_inputs)
        return hidden_states

    def _process_output(self, hidden_states, temb, actions_length):
        """
        Process the output of the transformer blocks.

        Args:
            hidden_states: Tensor of shape (B, seq_length, embedding_dim)
            temb: Tensor of shape (B, embedding_dim)
            actions_length: Length of the actions sequence (T)

        Returns:
            pred_velocity: Tensor of shape (B, T, action_dim)
        """
        # scale, shift = self.model.proj_out_1(F.silu(temb)).chunk(2, dim=1)
        # hidden_states = self.model.norm_out(hidden_states) * (1 + scale[:, None]) + shift[:, None]

        # action_features = self.model.proj_out_2(hidden_states)

        action_features = self.model.norm_out(hidden_states)
        pred = self.action_decoder(action_features)
        pred_velocity = pred[:, -actions_length:]
        return pred_velocity

    def forward(self, vl_embs_list: list, actions: torch.Tensor, action_mask: torch.Tensor, state: torch.Tensor = None,
                world_kv=None, world_indices=None, action_time=None):
        """
        vl_embs: list of torch.Tensor, each shape (B, seq_length, feature_dim)
        actions: shape (B, future_action_window_size, D_action)
        """
        device = actions.device
        B, L, D = vl_embs_list[0].shape
        # Embed noised action trajectory.
        noise = torch.randn(actions.shape, device=actions.device, dtype=actions.dtype)
        t = self.sample_time(actions.shape[0], device=actions.device, dtype=actions.dtype) if action_time is None else action_time
        t = t[:, None, None]  # shape (B,1,1) for broadcast

        noisy_trajectory = (1 - t) * noise + t * actions
        velocity = actions - noise

        # Convert (continuous) t -> discrete if needed
        t_discretized = (t[:, 0, 0] * self.num_timestep_buckets).long()
        action_features = self.action_encoder(noisy_trajectory, t_discretized)

        # Embed state
        state_features = self.state_encoder(state) if state is not None else None

        # Maybe add position embedding.
        if self.config.add_pos_embed:
            pos_ids = torch.arange(action_features.shape[1], dtype=torch.long, device=device)
            pos_embs = self.position_embedding(pos_ids).unsqueeze(0)
            action_features = action_features + pos_embs

        saction_embs = torch.cat((state_features, action_features), dim=1) \
            if state_features is not None else action_features

        # Encode timesteps
        temb = self.model.timestep_encoder(t_discretized)

        # Layerwise cross-attention with vl_embs
        hidden_states = self._apply_layerwise_cross_attention(
            saction_embs, vl_embs_list, temb, world_kv, world_indices
        )

        # Output processing
        pred_velocity = self._process_output(hidden_states, temb, actions.shape[1])

        # Slice out only the action portion of pred and target.
        # loss = (((pred_velocity - velocity) ** 2) * action_mask).mean()

        loss = F.mse_loss(pred_velocity, velocity, reduction='none')
        loss = (loss * action_mask).sum() / action_mask.sum()

        return loss

    @torch.no_grad()
    def predict_action(self, vl_embs_list: list, state: torch.Tensor = None,
                              world_kv=None, world_indices=None, world_kv_refresh=None) -> torch.Tensor:
        # Set initial actions as the sampled noise.
        batch_size = vl_embs_list[0].shape[0]
        device = vl_embs_list[0].device
        actions = torch.randn(
            size=(batch_size, self.action_horizon, self.action_dim),
            dtype=vl_embs_list[0].dtype,
            device=device,
        )

        # num_steps = 10
        num_steps = self.num_inference_timesteps
        dt = 1.0 / num_steps

        state_features = self.state_encoder(state) if state is not None else None

        num_world_steps = self.config.world_kv_num_inference_steps if world_kv_refresh is not None else 0
        # More World steps than Action steps would silently skip refresh groups.
        if world_kv_refresh is not None and not 0 < num_world_steps <= num_steps:
            raise ValueError("World KV refresh requires 1 to num_inference_timesteps groups")

        # Run denoising steps.
        for t in range(num_steps):
            if world_kv_refresh is not None:
                # Floor grouping gives WE12 the 3, 3, 2 pattern over 32 Action steps.
                group = t * num_world_steps // num_steps
                if t == 0 or group != (t - 1) * num_world_steps // num_steps:
                    world_kv = world_kv_refresh(group)
            t_cont = t / float(num_steps)
            t_discretized_int = int(t_cont * self.num_timestep_buckets)
            timesteps_tensor = torch.full(
                size=(batch_size,), fill_value=t_discretized_int, device=device, dtype=torch.long
            )

            # Embed current action trajectory with timestep
            action_features = self.action_encoder(actions, timesteps_tensor)

            # Maybe add position embedding.
            if self.config.add_pos_embed:
                pos_ids = torch.arange(action_features.shape[1], dtype=torch.long, device=device)
                pos_embs = self.position_embedding(pos_ids).unsqueeze(0)
                action_features = action_features + pos_embs

            sa_embs = (
                torch.cat((state_features, action_features), dim=1)
                if state_features is not None
                else action_features
            )

            # Encode timestep
            temb = self.model.timestep_encoder(timesteps_tensor)

            # Layerwise cross-attention with vl_embs_list
            hidden_states = self._apply_layerwise_cross_attention(
                sa_embs, vl_embs_list, temb, world_kv, world_indices
            )

            # Output processing
            pred_velocity = self._process_output(hidden_states, temb, self.action_horizon)

            # Euler integration
            actions = actions + dt * pred_velocity
            if world_kv_refresh is not None and (t + 1) * num_world_steps // num_steps != group:
                world_kv = None
        return actions

    @property
    def device(self):
        return next(iter(self.parameters())).device

    @property
    def dtype(self):
        return next(iter(self.parameters())).dtype



def get_action_model(config=None):
    """
    Factory: build FlowmatchingActionHead from global framework config.

    Args:
        config: Global config (expects config.framework.action_model namespace).

    Returns:
        FlowmatchingActionHead: Initialized FlowMatchingActionHead.
    """
    return LayerwiseFlowmatchingActionHead(
        global_config=config
    )



if __name__ == "__main__":
    # TODO make each backbone.py can be debug independently

    pass
