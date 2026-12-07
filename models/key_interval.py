"""Last-layer MQ prediction, masked BCE and time-weighted Key Interval gating."""

import torch
import torch.nn.functional as F
from torch import nn


class KeyFrameHead(nn.Module):
    """Last-layer MQ [B,64,2048] -> per-step key logits [B,32]."""

    def __init__(self, hidden, proj, num_tokens, chunk, num_heads, ffn_dim):
        super().__init__()
        self.input_norm = nn.LayerNorm(hidden)
        self.proj = nn.Linear(hidden, proj)
        self.encoder = nn.TransformerEncoderLayer(
            d_model=proj, nhead=num_heads, dim_feedforward=ffn_dim,
            dropout=0.0, activation="gelu", batch_first=True, norm_first=True,
        )
        self.output_norm = nn.LayerNorm(proj)
        self.readout = nn.Linear(num_tokens * proj, chunk)

    def forward(self, last_mq):
        x = self.proj(self.input_norm(last_mq))
        x = self.output_norm(self.encoder(x))
        return self.readout(x.flatten(1))


def _keyframe_weighted_sums(values, valid):
    weights = torch.arange(1, values.shape[1] + 1, device=values.device)
    if valid is not None:
        weights = weights * valid.bool()
    return (values * weights).sum(1), weights.sum(-1)


def keyframe_weighted_score(values, valid):
    """Position-weighted mean; pass valid=None for the full rollout horizon."""
    # Accumulate before rounding to the FP32 probability domain, so a constant
    # probability at tau does not cross the strict gate through summation error.
    weighted_sum, total_weight = _keyframe_weighted_sums(values.double(), valid)
    return (weighted_sum / total_weight.clamp(min=1)).float()


def keyframe_gate_from_logits(logits, threshold, valid=None):
    """Map KIP logits to a strict, position-weighted World Expert gate."""
    return keyframe_weighted_score(torch.sigmoid(logits.float()), valid) > threshold


def keyframe_gate_from_labels(labels, valid):
    """Exact 20% position-weighted label gate; chunks with no valid steps stay off."""
    key, count = _keyframe_weighted_sums(labels.bool(), valid)
    return (5 * key >= count) & (count > 0)


def keyframe_bce(logits, labels, valid):
    valid = valid.float()
    loss = F.binary_cross_entropy_with_logits(logits.float(), labels.float(), reduction="none")
    return (loss * valid).sum() / valid.sum().clamp(min=1.0)
