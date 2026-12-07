import os
import json
import yaml
import torch
import random
import numpy as np
from pathlib import Path
from transformers.trainer_utils import get_last_checkpoint
from utils.training_mode import resolve_world_modalities


class ProcessorWrapper:
    def __init__(self, processor):
        self.processor = processor

    def __call__(self, tensor):
        return self.processor(tensor, return_tensors="pt")["pixel_values"].squeeze(0)


def possible_override_args(override_args, *args, strict=False):
    if hasattr(override_args, "config_file") and override_args.config_file is not None:
        requested = Path(override_args.config_file)
        yaml_file = (
            requested
            if requested.is_absolute() or requested.is_file()
            else Path("configs") / requested
        )
        with open(yaml_file, "r") as file:
            config = yaml.safe_load(file)

        matched = set()
        for arg in args:
            for key, value in config.items():
                if hasattr(arg, key):
                    setattr(arg, key, value)
                    matched.add(key)
        if strict:
            unknown = sorted(set(config).difference(matched))
            if unknown:
                raise ValueError(f"unknown configuration keys: {unknown}")
    return args[0] if len(args) == 1 else args


AUXILIARY_MANIFEST_NAME = "auxiliary_manifest.json"


def auxiliary_manifest_from_config(config, latent_channels=None):
    in_channels = int(config.in_channels)
    _, auxiliary = resolve_world_modalities(config.training_mode)
    manifest = {
        "training_mode": config.training_mode,
        "in_channels": in_channels,
        "latent_channels": int(latent_channels or in_channels // 2),
        "chunk_size": int(config.chunk_size),
        "sample_num": int(config.sample_num),
    }
    if auxiliary in ("depth", "depth_flow"):
        manifest.update(
            depth_min_m=float(config.depth_min_m),
            depth_max_m=float(config.depth_max_m),
        )
    return manifest


def write_auxiliary_manifest(directory, model):
    path = Path(directory)
    path.mkdir(parents=True, exist_ok=True)
    manifest = auxiliary_manifest_from_config(
        model.config,
        latent_channels=model.vae.config.latent_channels,
    )
    destination = path / AUXILIARY_MANIFEST_NAME
    destination.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    return destination


def validate_auxiliary_resume_manifest(checkpoint_dir, config):
    _, auxiliary = resolve_world_modalities(config.training_mode)
    if auxiliary is None:
        return
    path = Path(checkpoint_dir) / AUXILIARY_MANIFEST_NAME
    if not path.is_file():
        raise FileNotFoundError(f"missing auxiliary checkpoint manifest: {path}")
    actual = json.loads(path.read_text())
    expected = auxiliary_manifest_from_config(config)
    if actual != expected:
        differing = {
            key: {"checkpoint": actual.get(key), "requested": expected.get(key)}
            for key in sorted(set(actual) | set(expected))
            if actual.get(key) != expected.get(key)
        }
        raise ValueError(f"auxiliary checkpoint manifest mismatch: {differing}")


def validate_auxiliary_configuration(config):
    _, auxiliary = resolve_world_modalities(config.training_mode)
    if auxiliary is None:
        return
    if int(config.in_channels) != 64 or int(config.sample_num) != 1:
        raise ValueError("auxiliary variants require in_channels=64 and sample_num=1")
    if auxiliary in ("depth", "depth_flow"):
        depth_min_m = float(config.depth_min_m)
        depth_max_m = float(config.depth_max_m)
        if not 0 < depth_min_m < depth_max_m:
            raise ValueError("depth range must satisfy 0 < depth_min_m < depth_max_m")
    sea_fields = (
        config.sea_raft_config_path,
        config.sea_raft_checkpoint_path,
    )
    if auxiliary in ("flow", "depth_flow") and not all(sea_fields):
        raise ValueError(
            f"{auxiliary} auxiliary supervision requires a SEA-RAFT config and checkpoint"
        )
    if auxiliary == "depth" and any(sea_fields):
        raise ValueError("depth auxiliary supervision must not configure SEA-RAFT")


def get_full_dirs(training_args):
    if not os.path.isabs(training_args.output_dir):
        training_args.output_dir = os.path.join(
            training_args.base_dir, training_args.output_dir
        )
    if not os.path.isabs(training_args.data_dir):
        training_args.data_dir = os.path.join(
            training_args.base_dir, training_args.data_dir
        )
    if (
        training_args.logging_dir is not None
        and not os.path.isabs(training_args.logging_dir)
    ):
        training_args.logging_dir = os.path.join(
            training_args.base_dir, training_args.logging_dir
        )
    return training_args


def find_newest_checkpoint(checkpoint_path):
    # see if checkpoint_path's child contains pt or safetensors or pth
    if os.path.isdir(checkpoint_path) and any(
        x.endswith(("pt", "safetensors", "pth")) for x in os.listdir(checkpoint_path)
    ):
        return checkpoint_path

    else:
        return get_last_checkpoint(checkpoint_path)


def seed_everything(seed=42):
    seed = int(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
