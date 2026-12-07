"""KIWI policy hooks for the official RoboTwin 2.0 evaluation script."""

import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from torchvision.transforms.functional import to_tensor

from utils.transforms import _make_transform, normalize_and_pad, unnormalize_and_unpad


class RoboTwinPolicy:
    def __init__(self, model, settings, stats):
        self.model = model
        self.stats = stats
        self.routing = settings["routing"]
        self.route_seed = f"{settings['seed']}:{settings['task_name']}:{settings['task_config']}"
        self.device = next(model.parameters()).device
        self.dtype = next(model.parameters()).dtype
        self.transform = _make_transform(settings["image_size"])
        self.measure_latency = settings["measure_latency"]
        self.warmed = False
        reset_model(self)

    @torch.inference_mode()
    def predict(self, observation, instruction, enable_world):
        cameras = observation["observation"]
        head = cameras["head_camera"]["rgb"]
        images = [head, cameras["left_camera"]["rgb"], cameras["right_camera"]["rgb"]]
        if self.model.config.use_history_obs:
            images.insert(0, head if self.history is None else self.history)
        images = [self.transform(to_tensor(image)) for image in images]

        endpose = observation["endpose"]
        state = np.concatenate([
            np.atleast_1d(endpose[f"{side}_{part}"])
            for side in ("left", "right")
            for part in ("endpose", "gripper")
        ])
        state, _ = normalize_and_pad(
            torch.as_tensor(state, dtype=torch.float32),
            self.stats["observation.state"], self.model.config.max_state_dim,
        )
        state = state.unsqueeze(0).to(device=self.device, dtype=self.dtype)
        with torch.autocast(self.device.type, dtype=self.dtype, enabled=self.device.type == "cuda"):
            actions, world_admitted = self.model.sample_actions(
                states=state, caption=instruction, input_images=[images], world_kv_enabled=enable_world,
                return_world_kv_enabled=True,
            )
        if actions.ndim != 2 or actions.shape[0] == 0 or actions.shape[1] < 16:
            raise ValueError(f"Expected a nonempty RoboTwin action chunk with at least 16 columns, got {actions.shape}.")
        actions = unnormalize_and_unpad(torch.as_tensor(actions), self.stats["action"], 16).numpy()
        if not np.isfinite(actions).all():
            raise ValueError("RoboTwin action chunk contains a nonfinite value.")
        for pose in (actions[:, 3:7], actions[:, 11:15]):
            norms = np.linalg.norm(pose.astype(np.float64), axis=1, keepdims=True)
            if np.any(norms == 0):
                raise ValueError("RoboTwin action chunk contains a zero quaternion.")
            pose /= norms
        if world_admitted.numel() != 1:
            raise ValueError("RoboTwin adapter supports one episode per policy call.")
        return actions, bool(world_admitted.item())


def get_model(usr_args):
    from models.kiwi import KIWI, KIWIConfig

    checkpoint = Path(usr_args["checkpoint"]).expanduser().resolve()
    config = KIWIConfig.from_local_checkpoint(checkpoint)
    model, loading = KIWI.from_pretrained(
        checkpoint, config=config, local_files_only=True, use_safetensors=True, output_loading_info=True
    )
    # Transformers can leave missing tensors randomly initialized while still returning a model.
    if any(loading.values()):
        raise ValueError(f"Incomplete or incompatible KIWI checkpoint {checkpoint}: {loading}")
    routing = usr_args["routing"]
    checkpoint_routing = model.config.world_kv_condition_mode
    if routing == "kip" and checkpoint_routing != "gated":
        raise ValueError("KIP routing requires a gated KIWI checkpoint.")
    if routing in ("always_on", "random", "periodic") and checkpoint_routing == "none":
        raise ValueError(f"{routing} routing requires a checkpoint with World Expert conditioning.")
    if usr_args["world_steps"] is not None:
        model.config.world_kv_num_inference_steps = usr_args["world_steps"]

    norm_path = Path(__file__).resolve().parents[2] / Path(usr_args["norm_stats"]).expanduser()
    stats = json.loads(norm_path.read_text())[usr_args["unnorm_key"]]
    # A one-value normalization vector would silently broadcast over 16 actuators.
    if any(len(stats[key][bound]) != 16 for key in ("action", "observation.state") for bound in ("min", "max")):
        raise ValueError("RoboTwin KIWI requires 16-dimensional EEF normalization statistics.")

    del model.vae
    model.to(device=usr_args["device"], dtype=getattr(torch, usr_args["dtype"])).eval()
    print("KIWI_EVAL", json.dumps({**usr_args, "checkpoint": str(checkpoint), "norm_stats": str(norm_path)}), flush=True)
    return RoboTwinPolicy(model, usr_args, stats)


def reset_model(model):
    model.history = None
    model.chunks = 0
    model.world_chunks = 0
    model.total_ms = 0.0


def eval(TASK_ENV, model, observation):
    episode = TASK_ENV.test_num
    if model.chunks == 0:
        model.route_rng = random.Random(f"{model.route_seed}:{episode}")
    if model.routing == "random":
        enable_world = model.route_rng.random() < 0.5
    elif model.routing == "periodic":
        enable_world = (episode + model.chunks) % 2 == 0
    else:
        enable_world = {"kip": None, "always_on": True, "always_off": False}[model.routing]

    instruction = TASK_ENV.get_instruction()
    if model.measure_latency:
        if not model.warmed:
            modes = {
                "kip": (False, True, None),
                "random": (False, True),
                "periodic": (False, True),
                "always_on": (True,),
                "always_off": (False,),
            }[model.routing]
            devices = [model.device.index] if model.device.type == "cuda" else []
            with torch.random.fork_rng(devices=devices):
                for mode in modes:
                    for _ in range(3):
                        model.predict(observation, instruction, mode)
            model.warmed = True
        if model.device.type == "cuda":
            torch.cuda.synchronize(model.device)
        start = time.perf_counter()

    actions, world_admitted = model.predict(observation, instruction, enable_world)
    if model.measure_latency:
        if model.device.type == "cuda":
            torch.cuda.synchronize(model.device)
        model.total_ms += (time.perf_counter() - start) * 1000
    model.chunks += 1
    model.world_chunks += int(world_admitted)

    history_step = max(len(actions) - model.model.config.history_obs_step, 1)
    for step, action in enumerate(actions, start=1):
        TASK_ENV.take_action(action, action_type="ee")
        if TASK_ENV.eval_success or TASK_ENV.take_action_cnt >= TASK_ENV.step_lim:
            print("KIWI_EPISODE", json.dumps({
                "episode_index": episode,
                "instruction": instruction,
                "success": bool(TASK_ENV.eval_success),
                "generated_chunks": model.chunks,
                "world_kv_enabled_chunks": model.world_chunks,
                "total_ms": model.total_ms if model.measure_latency else None,
            }), flush=True)
            break
        # RoboTwin's video writer reads now_obs on every action.
        observation = TASK_ENV.get_obs()
        if step == history_step:
            model.history = observation["observation"]["head_camera"]["rgb"]
