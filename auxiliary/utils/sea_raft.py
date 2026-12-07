"""Frozen SEA-RAFT spring-L adapter for trainer-owned optical flow targets."""

from __future__ import annotations

import argparse
import contextlib
import importlib
import json
import os
import re
import sys
import threading
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors.torch import load_file


MIN_INFERENCE_SIZE = 128
_GENERIC_MODULE_ROOTS = ("utils", "raft", "corr", "update", "extractor", "layer")
_IMPORT_LOCK = threading.Lock()
_ALLOWED_MISSING_KEY = re.compile(
    r"^(?:cnet|fnet)\.layer[23]\.0\.downsample\.1\."
    r"(?:weight|bias|running_mean|running_var)$"
)


def _load_json_namespace(path: str | Path) -> argparse.Namespace:
    with Path(path).open(encoding="utf-8") as stream:
        return argparse.Namespace(**json.load(stream))


def _belongs_to_generic_vendor_namespace(name: str) -> bool:
    return any(name == root or name.startswith(f"{root}.") for root in _GENERIC_MODULE_ROOTS)


def _load_vendor_raft_class_under_lock(core: Path):
    """Import upstream's absolute modules and restore the training package's imports."""

    # An invalid checkout could otherwise import an unrelated module named raft.
    (core / "raft.py").stat()
    with _IMPORT_LOCK:
        saved = {
            name: module
            for name, module in sys.modules.items()
            if _belongs_to_generic_vendor_namespace(name)
        }
        old_path = list(sys.path)
        try:
            for name in saved:
                sys.modules.pop(name, None)
            sys.path.insert(0, str(core))
            importlib.invalidate_caches()
            raft_module = importlib.import_module("raft")
            return raft_module.RAFT
        finally:
            for name in list(sys.modules):
                if _belongs_to_generic_vendor_namespace(name):
                    sys.modules.pop(name, None)
            sys.modules.update(saved)
            sys.path[:] = old_path
            importlib.invalidate_caches()


@contextlib.contextmanager
def _disable_resnet34_pretrained_download(raft_class):
    """Construct the upstream network without an implicit torchvision download."""

    # Upstream imports torchvision factories locally inside `_init_weights`, so
    # patch their module attributes for the duration of model construction.
    import torchvision.models as torchvision_models

    originals = {
        "resnet18": torchvision_models.resnet18,
        "resnet34": torchvision_models.resnet34,
    }

    def without_weights(factory):
        def construct(*args, **kwargs):
            kwargs["weights"] = None
            kwargs.pop("pretrained", None)
            return factory(*args, **kwargs)

        return construct

    for name, factory in originals.items():
        setattr(torchvision_models, name, without_weights(factory))
    try:
        yield
    finally:
        for name, factory in originals.items():
            setattr(torchvision_models, name, factory)


def _validate_checkpoint_keys(missing: list[str], unexpected: list[str]) -> None:
    invalid_missing = [key for key in missing if not _ALLOWED_MISSING_KEY.fullmatch(key)]
    if invalid_missing or unexpected:
        raise RuntimeError(
            "SEA-RAFT unexpected checkpoint key mismatch: "
            f"missing={invalid_missing}, unexpected={list(unexpected)}"
        )


def _validate_rgb_pair(image1: torch.Tensor, image2: torch.Tensor) -> None:
    if (
        image1.ndim != 4
        or image2.ndim != 4
        or image1.shape != image2.shape
        or image1.shape[1] != 3
    ):
        raise ValueError("SEA-RAFT inputs must have matching BCHW RGB shapes")
    if image1.dtype != torch.float32 or image2.dtype != torch.float32:
        raise ValueError("SEA-RAFT inputs must be float32")
    if not torch.isfinite(image1).all() or not torch.isfinite(image2).all():
        raise ValueError("SEA-RAFT inputs contain NaN or Inf")
    if (
        image1.min().item() < 0.0
        or image1.max().item() > 1.0
        or image2.min().item() < 0.0
        or image2.max().item() > 1.0
    ):
        raise ValueError("SEA-RAFT inputs must be in [0,1]")


class SeaRaftFlowEstimator(torch.nn.Module):
    """Official spring-L inference with fixed fp32, scale and checkpoint semantics."""

    def __init__(
        self,
        config_path: str | Path,
        checkpoint_path: str | Path,
    ) -> None:
        super().__init__()
        if torch.utils.data.get_worker_info() is not None:
            raise RuntimeError("SEA-RAFT must be initialized in the training process")

        source = Path(os.environ["SEA_RAFT_ROOT"]).expanduser().resolve()
        config_path = source / Path(config_path).expanduser()
        checkpoint_path = Path(checkpoint_path).expanduser()
        self.args = _load_json_namespace(config_path)
        self.iters = int(self.args.iters)
        self.scale = int(getattr(self.args, "scale", 0))

        raft_class = _load_vendor_raft_class_under_lock(source / "core")
        with _disable_resnet34_pretrained_download(raft_class):
            model = raft_class(self.args)
        incompatible = model.load_state_dict(load_file(str(checkpoint_path)), strict=False)
        _validate_checkpoint_keys(list(incompatible[0]), list(incompatible[1]))
        self.model = model.requires_grad_(False).eval()
        self.eval()

    @torch.no_grad()
    def forward(self, image1: torch.Tensor, image2: torch.Tensor) -> torch.Tensor:
        _validate_rgb_pair(image1, image2)
        self.model.to(device=image1.device, dtype=torch.float32).eval()

        scale_factor = 2.0**self.scale
        scaled_size = (
            max(1, round(image1.shape[-2] * scale_factor)),
            max(1, round(image1.shape[-1] * scale_factor)),
        )
        scaled1 = F.interpolate(
            image1, size=scaled_size, mode="bilinear", align_corners=False
        )
        scaled2 = F.interpolate(
            image2, size=scaled_size, mode="bilinear", align_corners=False
        )
        pad_height = max(0, MIN_INFERENCE_SIZE - scaled_size[0])
        pad_width = max(0, MIN_INFERENCE_SIZE - scaled_size[1])
        padding = (0, pad_width, 0, pad_height)
        padded1 = F.pad(scaled1, padding, mode="replicate")
        padded2 = F.pad(scaled2, padding, mode="replicate")

        with torch.autocast(device_type=image1.device.type, enabled=False):
            output = self.model(
                padded1.float() * 255.0,
                padded2.float() * 255.0,
                iters=self.iters,
                test_mode=True,
            )
        if not isinstance(output, dict) or not output.get("flow"):
            raise RuntimeError("SEA-RAFT returned an invalid flow tensor")
        flow = output["flow"][-1]
        expected_scaled_shape = (image1.shape[0], 2, *padded1.shape[-2:])
        if flow.shape != expected_scaled_shape or not torch.isfinite(flow).all():
            raise RuntimeError("SEA-RAFT returned an invalid flow tensor")

        flow = flow[..., : scaled_size[0], : scaled_size[1]]
        flow = F.interpolate(
            flow.float(), size=image1.shape[-2:], mode="bilinear", align_corners=False
        ) / scale_factor
        return flow.clone()
