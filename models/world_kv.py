"""Parameter-free attention processors for the WE-to-AE memory interface."""

import torch
import torch.nn.functional as F
from diffusers.models.attention_processor import AttnProcessor2_0


class WorldKVCapture:
    """Capture projected World Expert KV for one forward call.

    ``batch_indices`` selects and orders the rows exported to the Action Expert.
    ``values`` is ordered by World Expert layer and is available after the scope
    exits, when the processors have been restored to their uncaptured state.
    """

    def __init__(self, blocks, batch_indices=None):
        self._processors = tuple(block.attn1.processor for block in blocks)
        self._batch_indices = batch_indices
        self._values = None

    def __enter__(self):
        try:
            for processor in self._processors:
                processor.capture = True
                processor.capture_indices = self._batch_indices
                processor.kv = None
        except BaseException:
            for processor in self._processors:
                processor.capture = False
                processor.capture_indices = None
                processor.kv = None
            raise
        return self

    def values(self):
        return self._values

    def __exit__(self, exc_type, exc_value, traceback):
        self._values = tuple(processor.kv for processor in self._processors)
        for processor in self._processors:
            processor.capture = False
            processor.capture_indices = None
            processor.kv = None
        return False


def world_kv_quantile_boundaries(config, device):
    """Match World index quantiles to the configured AE time intervals."""
    # The closed-form CDF is defined for Beta(alpha, 1).
    if config.noise_beta_beta != 1.0:
        raise ValueError("quantile_groups requires noise_beta_beta=1")
    edges = torch.linspace(0, 1, config.world_kv_num_inference_steps + 1,
                           device=device, dtype=torch.float32).clamp_max(config.noise_s)
    return 1 - (1 - edges / config.noise_s).pow(config.noise_beta_alpha)


class WorldSelfKVProcessor:
    """Sana's original linear attention, with optional pre-ReLU K/V export."""

    def __init__(self):
        self.capture = False
        self.capture_indices = None
        self.kv = None

    def __call__(self, attn, hidden_states, encoder_hidden_states=None, attention_mask=None):
        original_dtype = hidden_states.dtype
        memory = hidden_states if encoder_hidden_states is None else encoder_hidden_states
        query, key, value = attn.to_q(hidden_states), attn.to_k(memory), attn.to_v(memory)
        if self.capture:
            capture_key, capture_value = key, value
            if self.capture_indices is not None:
                capture_key = capture_key[self.capture_indices]
                capture_value = capture_value[self.capture_indices]
            self.kv = tuple(
                x.unflatten(-1, (attn.heads, -1)).transpose(1, 2)
                for x in (capture_key, capture_value)
            )
        if attn.norm_q is not None:
            query = attn.norm_q(query)
        if attn.norm_k is not None:
            key = attn.norm_k(key)
        query = query.transpose(1, 2).unflatten(1, (attn.heads, -1))
        key = key.transpose(1, 2).unflatten(1, (attn.heads, -1)).transpose(2, 3)
        value = value.transpose(1, 2).unflatten(1, (attn.heads, -1))
        query, key, value = F.relu(query).float(), F.relu(key).float(), value.float()
        value = F.pad(value, (0, 0, 0, 1), mode="constant", value=1.0)
        # Outer FP16 autocast would downcast these accumulations and can overflow.
        with torch.autocast(device_type=query.device.type, enabled=False):
            hidden = (value @ key) @ query
            hidden = hidden[:, :, :-1] / (hidden[:, :, -1:] + 1e-15)
        hidden = hidden.flatten(1, 2).transpose(1, 2).to(original_dtype)
        hidden = attn.to_out[1](attn.to_out[0](hidden))
        return hidden.clip(-65504, 65504) if original_dtype == torch.float16 else hidden


class ActionWorldKVProcessor(AttnProcessor2_0):
    """Append already projected WE memory; OFF samples use native attention."""

    def __call__(self, attn, hidden_states, encoder_hidden_states=None, attention_mask=None,
                 temb=None, world_kv=None, world_indices=None):
        if world_kv is None:
            return super().__call__(attn, hidden_states, encoder_hidden_states, attention_mask, temb)
        batch = hidden_states.shape[0]
        memory = hidden_states if encoder_hidden_states is None else encoder_hidden_states
        query = attn.to_q(hidden_states).unflatten(-1, (attn.heads, -1)).transpose(1, 2)
        key = attn.to_k(memory).unflatten(-1, (attn.heads, -1)).transpose(1, 2)
        value = attn.to_v(memory).unflatten(-1, (attn.heads, -1)).transpose(1, 2)
        if attention_mask is not None:
            attention_mask = attn.prepare_attention_mask(attention_mask, memory.shape[1], batch)
            attention_mask = attention_mask.view(batch, attn.heads, -1, attention_mask.shape[-1])
        selected_mask = None
        if attention_mask is not None:
            selected_mask = F.pad(attention_mask[world_indices], (0, world_kv[0].shape[2]),
                                  value=True if attention_mask.dtype == torch.bool else 0.0)
        selected = F.scaled_dot_product_attention(
            query[world_indices],
            torch.cat((key[world_indices], world_kv[0].to(key.dtype)), dim=2),
            torch.cat((value[world_indices], world_kv[1].to(value.dtype)), dim=2),
            attn_mask=selected_mask, dropout_p=0.0, is_causal=False,
        )
        if world_indices.shape[0] == batch:
            hidden = selected
        else:
            # Compute OFF samples with no extra keys, including no zero-valued keys.
            hidden = F.scaled_dot_product_attention(query, key, value, attn_mask=attention_mask)
            hidden = hidden.index_copy(0, world_indices, selected)
        hidden = hidden.transpose(1, 2).flatten(2).to(query.dtype)
        return attn.to_out[1](attn.to_out[0](hidden))
