import os
import json
import glob
import torch
import random
import numpy as np

from bisect import bisect_right
from pathlib import Path
from functools import partial
from collections import OrderedDict
from torch.utils.data import ConcatDataset, Subset
from torchvision.transforms import v2
from utils.transforms import _make_transform, resize_with_pad, normalize_and_pad, pad_to_dim
from lerobot.datasets.lerobot_dataset import LeRobotDataset, LeRobotDatasetMetadata
from auxiliary.codecs import encode_depth
from auxiliary.depth_sidecar import DepthSidecarReader
from utils.training_mode import resolve_world_modalities
from utils_dataset.dexjoco import CAMERA_KEYS as DEXJOCO_CAMERA_KEYS, DexJoCoMultiTaskDataset


SUBTASK_ENDINGS = (".", "!", "?", "。", "！", "？")


def _mask_action_padding(action_mask, action_is_pad):
    """Exclude LeRobot's repeated episode-tail actions from action loss."""
    return action_mask * (~action_is_pad.bool()).unsqueeze(-1).expand_as(action_mask)


def _to_int(value):
    if isinstance(value, torch.Tensor):
        return int(value.item())
    return int(value)


def _is_pad(value):
    if isinstance(value, torch.Tensor):
        return bool(value.item())
    return bool(value)


def _has_language_mode(args):
    return "language" in args.training_mode


def _primary_image_offsets(model_args):
    supervise_rgb, auxiliary = resolve_world_modalities(model_args.training_mode)
    offsets = [0]
    if supervise_rgb or auxiliary in ("flow", "depth_flow"):
        offsets.extend(
            model_args.chunk_size * i / model_args.sample_num
            for i in range(1, model_args.sample_num + 1)
        )
        if "raw_action" in model_args.action_condition_type:
            offsets.insert(1, model_args.chunk_size)
    if model_args.use_history_obs:
        offsets.append(-model_args.history_obs_step)
    return offsets


def _normalize_subtask_text(text):
    text = str(text).strip()
    if not text:
        return ""
    return text if text.endswith(SUBTASK_ENDINGS) else f"{text}."


def _join_subtask_texts(texts):
    normalized = []
    for text in texts:
        text = _normalize_subtask_text(text)
        if text and (not normalized or normalized[-1] != text):
            normalized.append(text)
    return " ".join(normalized)


def _iter_lerobot_datasets(dataset):
    if isinstance(dataset, Subset):
        return _iter_lerobot_datasets(dataset.dataset)
    if isinstance(dataset, ConcatDataset):
        return dataset.datasets
    return [dataset]


def _target_query(item, sub_dataset, horizon):
    index = _to_int(item["index"])
    episode_index = _to_int(item["episode_index"])
    episode = sub_dataset.meta.episodes[episode_index]
    unclamped = index + int(horizon)
    target_index = min(int(episode["dataset_to_index"]) - 1, unclamped)
    return target_index, episode_index, unclamped == target_index


def _add_auxiliary_target(result, item, images, wrapper):
    _, auxiliary = resolve_world_modalities(wrapper.model_args.training_mode)
    if auxiliary is None:
        return
    if wrapper.model_args.sample_num != 1:
        raise ValueError("auxiliary supervision requires sample_num=1")

    dataset_index = _to_int(item.get("dataset_index", 0))
    target_index, episode_index, valid = _target_query(
        item,
        wrapper.datasets[dataset_index],
        wrapper.model_args.chunk_size,
    )
    result["auxiliary_target_valid"] = torch.tensor([valid], dtype=torch.bool)

    if auxiliary in ("depth", "depth_flow"):
        depth = wrapper.depth_reader.read(
            dataset_index,
            [target_index],
            expected_episode_indices=[episode_index],
        )
        depth = torch.from_numpy(depth)[:, None]
        if auxiliary == "depth":
            result["target_auxiliary"] = [
                encode_depth(
                    depth,
                    depth_min_m=wrapper.model_args.depth_min_m,
                    depth_max_m=wrapper.model_args.depth_max_m,
                )[0]
            ]
        else:
            result["auxiliary_depth_m"] = [depth[0]]

    if auxiliary in ("flow", "depth_flow"):
        result["flow_source_images"] = [images[0].float()]
        result["flow_target_images"] = [images[1].float()]


class EpisodeBeginFrameCache:
    def __init__(self, base_dataset, image_key, max_size=None):
        self.datasets = list(_iter_lerobot_datasets(base_dataset))
        self.image_key = image_key
        self.max_size = max_size
        self.cache = OrderedDict()

    def get(self, dataset_index, episode_index):
        key = (dataset_index, episode_index)
        if key in self.cache:
            self.cache.move_to_end(key)
            return self.cache[key]

        sub_dataset = self.datasets[dataset_index]
        episode = sub_dataset.meta.episodes[episode_index]
        video_path = sub_dataset.root / sub_dataset.meta.get_video_file_path(
            episode_index,
            self.image_key,
        )
        timestamp = episode[f"videos/{self.image_key}/from_timestamp"]
        from lerobot.datasets.video_utils import decode_video_frames

        frame = decode_video_frames(
            video_path,
            [timestamp],
            sub_dataset.tolerance_s,
            sub_dataset.video_backend,
        ).squeeze(0)

        self.cache[key] = frame
        if self.max_size is not None and len(self.cache) > self.max_size:
            self.cache.popitem(last=False)
        return frame


def _build_subtask_segments(dataset):
    import pandas as pd

    segments_by_dataset = []
    for sub_dataset in _iter_lerobot_datasets(dataset):
        parquet_paths = sorted(sub_dataset.root.glob("data/chunk-*/file-*.parquet"))
        episode_segments = {}
        for parquet_path in parquet_paths:
            df = pd.read_parquet(
                parquet_path,
                columns=["index", "episode_index", "subtask_text"],
            ).sort_values(["episode_index", "index"])

            for episode_index, episode_df in df.groupby("episode_index", sort=False):
                segments = episode_segments.setdefault(
                    int(episode_index),
                    {"start": None, "end": None, "segments": []},
                )

                current_text = None
                current_start = None
                previous_index = None

                for abs_index, _, text_value in episode_df[["index", "episode_index", "subtask_text"]].itertuples(index=False, name=None):
                    abs_index = int(abs_index)
                    text = str(text_value).strip()

                    if segments["start"] is None:
                        segments["start"] = abs_index
                    segments["end"] = abs_index

                    if not text:
                        if current_text:
                            segments["segments"].append((current_start, previous_index, current_text))
                            current_text = None
                            current_start = None
                        previous_index = abs_index
                        continue

                    if text != current_text:
                        if current_text:
                            segments["segments"].append((current_start, previous_index, current_text))
                        current_text = text
                        current_start = abs_index

                    previous_index = abs_index

                if current_text:
                    segments["segments"].append((current_start, previous_index, current_text))

        segments_by_dataset.append(episode_segments)
    return segments_by_dataset


def _aggregate_subtasks(
    subtask_segments,
    dataset_index,
    episode_index,
    start_index,
    end_index,
):
    if not subtask_segments:
        return ""

    episode_info = subtask_segments[dataset_index].get(episode_index)
    if not episode_info:
        return ""

    start_index = max(start_index, episode_info["start"])
    end_index = min(end_index, episode_info["end"])
    if end_index < start_index:
        return ""

    texts = [
        text
        for seg_start, seg_end, text in episode_info["segments"]
        if seg_end >= start_index and seg_start <= end_index
    ]
    return _join_subtask_texts(texts)


def _episode_start_index(subtask_segments, dataset_index, episode_index):
    if not subtask_segments or dataset_index >= len(subtask_segments):
        return None
    episode_info = subtask_segments[dataset_index].get(episode_index)
    if not episode_info:
        return None
    return episode_info["start"]


def _valid_subtask_episodes(repo_id):
    import pandas as pd

    parquet_paths = sorted(glob.glob(os.path.join(repo_id, "data", "chunk-*", "file-*.parquet")))
    if not parquet_paths:
        return None

    valid = set()
    seen = set()
    for parquet_path in parquet_paths:
        df = pd.read_parquet(parquet_path, columns=["episode_index", "subtask_text"])
        nonempty = df["subtask_text"].fillna("").astype(str).str.strip().ne("")
        seen.update(int(ep) for ep in df["episode_index"].unique())
        valid.update(int(ep) for ep in df.loc[nonempty, "episode_index"].unique())

    dropped = len(seen - valid)
    if dropped:
        print(f"Filtered {dropped} empty-subtask episodes from {repo_id}")
    return sorted(valid)


class KeyIntervalSidecar:
    """Per-frame `key_interval` labels of each LeRobot repo, indexed like its frames.

    The sidecar mirrors each repo's last two path segments and stores one row per
    frame in the repo's own `index` order, so `labels[dataset_index][index]` is the frame.
    """

    def __init__(self, sidecar_root, datasets):
        import pyarrow.parquet as pq

        self.labels = []
        for dataset in datasets:
            root = Path(dataset.root)
            data_dir = Path(sidecar_root) / root.parent.name / root.name / "data"
            table = pq.read_table(sorted(data_dir.glob("chunk-*/file-*.parquet")))
            if "index" not in table.column_names or "key_interval" not in table.column_names:
                raise ValueError(f"key-interval sidecar is missing required columns for {root}")
            index = table["index"].to_numpy()
            # The label window uses this global frame order.
            if not np.array_equal(index, np.arange(dataset.meta.total_frames)):
                raise ValueError(f"key-interval sidecar rows are not the frame order of {root}")
            if {"episode_index", "frame_index"} <= set(table.column_names):
                # Published sidecars carry these identities. Validate them before
                # reducing the table to the positional label array.
                episode_index = table["episode_index"].to_numpy()
                frame_index = table["frame_index"].to_numpy()
                expected_episode = np.full(dataset.meta.total_frames, -1, dtype=np.int64)
                expected_frame = np.full(dataset.meta.total_frames, -1, dtype=np.int64)
                for episode_id, episode in _iter_episode_records(dataset):
                    start = _to_int(episode["dataset_from_index"])
                    end = _to_int(episode["dataset_to_index"])
                    expected_episode[start:end] = episode_id
                    expected_frame[start:end] = np.arange(end - start, dtype=np.int64)
                if not np.array_equal(episode_index, expected_episode) or not np.array_equal(
                    frame_index, expected_frame
                ):
                    raise ValueError(f"key-interval sidecar episode/frame identity disagrees with {root}")
            self.labels.append(table["key_interval"].to_numpy().astype(np.bool_))

    def window(self, item, chunk_size):
        """`y[t:t+chunk]` with LeRobot's episode-tail padding marked invalid."""
        labels = self.labels[_to_int(item.get("dataset_index", 0))]
        start = _to_int(item["index"])
        valid = ~item["action_is_pad"].bool().numpy()
        window = np.zeros(chunk_size, dtype=np.float32)
        offsets = np.flatnonzero(valid)
        window[offsets] = labels[start + offsets]
        return torch.from_numpy(window), torch.from_numpy(valid)


class LeRobotTrainDataset(torch.utils.data.Dataset):
    def __init__(
        self,
        base_dataset,
        target_transform,
        primary_image_size,
        auxiliary_image_size,
        primary_image_key,
        auxiliary_image_key,
        norm_stats,
        model_args,
        instruction_dict=None,
    ):
        self.dataset = base_dataset
        self.target_transform = target_transform
        self.primary_image_key = primary_image_key
        self.auxiliary_image_key = auxiliary_image_key
        self.norm_stats = norm_stats
        self.model_args = model_args
        self.instruction_dict = instruction_dict
        self.datasets = list(_iter_lerobot_datasets(base_dataset))
        _, auxiliary = resolve_world_modalities(model_args.training_mode)
        self.depth_reader = (
            DepthSidecarReader([dataset.root for dataset in self.datasets])
            if auxiliary in ("depth", "depth_flow")
            else None
        )
        self.key_interval_sidecar = (
            KeyIntervalSidecar(model_args.key_interval_sidecar_root, self.datasets)
            if model_args.keyframe_head_enabled
            else None
        )
        self.primary_image_transform = _make_transform(primary_image_size)
        self.auxiliary_image_transform = _make_transform(auxiliary_image_size)
        self.subtask_segments = (
            _build_subtask_segments(base_dataset)
            if _has_language_mode(model_args)
            else None
        )
        self.begin_frame_cache = (
            EpisodeBeginFrameCache(base_dataset, primary_image_key)
            if getattr(model_args, "use_begin_frame_context", False)
            else None
        )

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        item = self.dataset[idx]

        task = item.get("task", "")
        if isinstance(self.dataset, DexJoCoMultiTaskDataset):
            caption = task
        else:
            caption = "" if random.random() < 0.05 else (
                random.choice(self.instruction_dict[task])
                if self.instruction_dict and task in self.instruction_dict else task
            )

        result = {'caption': caption}

        images = item[self.primary_image_key]
        use_begin_frame_context = getattr(self.model_args, "use_begin_frame_context", False)
        supervise_rgb, _ = resolve_world_modalities(self.model_args.training_mode)
        if supervise_rgb:
            target_images = [images[1]] if use_begin_frame_context else (
                images[1:-1] if self.model_args.use_history_obs else images[1:]
            )
            result["target_images"] = [
                self.target_transform(img) for img in target_images
            ]
        _add_auxiliary_target(result, item, images, self)

        result["states"], _ = normalize_and_pad(
            item['observation.state'],
            self.norm_stats['observation.state'],
            self.model_args.max_state_dim,
        )
        normalized_actions, action_mask = normalize_and_pad(
            item['action'],
            self.norm_stats["action"],
            self.model_args.max_action_dim,
        )
        action_mask = _mask_action_padding(action_mask, item["action_is_pad"])
        padded_actions = pad_to_dim(item['action'], self.model_args.max_action_dim)[0]
        result["actions"], result["action_mask"] = normalized_actions, action_mask
        if self.key_interval_sidecar is not None:
            result["keyframe_labels"], result["keyframe_valid"] = self.key_interval_sidecar.window(
                item, self.model_args.chunk_size
            )

        sample_num, chunk_size = self.model_args.sample_num, self.model_args.chunk_size

        if "raw_action" in self.model_args.action_condition_type:
            limits = torch.arange(0, sample_num + 1, device=padded_actions.device).unsqueeze(1) * chunk_size // max(1, sample_num)
            result["action_cond"] = padded_actions.unsqueeze(0) * (
                torch.arange(padded_actions.shape[0], device=padded_actions.device) < limits
            ).unsqueeze(-1)

        elif "learnable_action_token" in self.model_args.action_condition_type:
            limits = torch.arange(1, sample_num + 1, dtype=torch.float32).unsqueeze(1) * chunk_size // sample_num
            result["action_cond"] = (torch.arange(chunk_size, dtype=torch.float32) < limits).unsqueeze(-1)

        history_is_pad = False
        if self.model_args.use_history_obs:
            pad_key = f"{self.primary_image_key}_is_pad"
            history_is_pad = pad_key in item and _is_pad(item[pad_key][-1])

        if _has_language_mode(self.model_args):
            dataset_index = _to_int(item.get("dataset_index", 0))
            episode_index = _to_int(item["episode_index"])
            abs_index = _to_int(item["index"])
            history_subtask = ""
            if self.model_args.use_history_obs and not history_is_pad:
                history_start = (
                    _episode_start_index(self.subtask_segments, dataset_index, episode_index)
                    if use_begin_frame_context
                    else abs_index - self.model_args.history_obs_step
                )
                history_end = abs_index - 1 if use_begin_frame_context else abs_index
                if history_start is not None:
                    history_subtask = _aggregate_subtasks(
                        self.subtask_segments,
                        dataset_index,
                        episode_index,
                        history_start,
                        history_end,
                    )
            target_subtask = _aggregate_subtasks(
                self.subtask_segments,
                dataset_index,
                episode_index,
                abs_index,
                abs_index + self.model_args.chunk_size,
            )
            if not target_subtask and "subtask_text" in item:
                target_subtask = _normalize_subtask_text(item["subtask_text"])

            result["history_subtask_text"] = history_subtask
            result["target_subtask_text"] = target_subtask

        if use_begin_frame_context:
            dataset_index = _to_int(item.get("dataset_index", 0))
            episode_index = _to_int(item["episode_index"])
            begin_frame = self.begin_frame_cache.get(dataset_index, episode_index)
            input_imgs = [(begin_frame, self.primary_image_transform)]
            current_image_index = 1
            if self.model_args.use_history_obs and not history_is_pad:
                history_image = item[self.primary_image_key][-1]
                input_imgs.append((history_image, self.auxiliary_image_transform))
                current_image_index = 2
            input_imgs.append((item[self.primary_image_key][0], self.primary_image_transform))
        else:
            input_imgs = [(item[self.primary_image_key][0], self.primary_image_transform)]
            current_image_index = 0
            if self.model_args.use_history_obs:
                history_image = item[self.primary_image_key][-1]
                input_imgs.insert(0, (history_image, self.auxiliary_image_transform))
                current_image_index = 1

        if random.random() >= self.model_args.auxiliary_drop_thresh:
            input_imgs += [
                (
                    item[key],
                    self.auxiliary_image_transform,
                )
                for key in self.auxiliary_image_key if key is not None
            ]

        result["current_image_index"] = current_image_index
        null_mask = torch.rand(len(input_imgs)) < 0
        result["input_images"] = [
            transform(torch.zeros_like(img) if mask and img is not None else img)
            if img is not None else None
            for (img, transform), mask in zip(input_imgs, null_mask)
        ]

        return result


def _iter_episode_records(sub_dataset):
    episodes = sub_dataset.meta.episodes
    if isinstance(episodes, dict):
        for episode_index, record in episodes.items():
            yield int(episode_index), record
        return
    if hasattr(episodes, "iterrows"):
        for episode_index, record in episodes.iterrows():
            yield int(episode_index), record.to_dict()
        return
    for fallback_index in range(len(episodes)):
        record = episodes[fallback_index]
        episode_index = _to_int(record.get("episode_index", fallback_index))
        yield episode_index, record


class LeRobotEvalDataset(torch.utils.data.Dataset):
    def __init__(
        self,
        base_dataset,
        primary_image_size,
        auxiliary_image_size,
        primary_image_key,
        auxiliary_image_key,
        norm_stats,
        model_args,
        instruction_dict,
    ):
        self.dataset = base_dataset
        self.primary_image_key = primary_image_key
        self.auxiliary_image_key = auxiliary_image_key
        self.norm_stats = norm_stats
        self.model_args = model_args
        self.instruction_dict = instruction_dict
        self.datasets = list(_iter_lerobot_datasets(base_dataset))
        _, auxiliary = resolve_world_modalities(model_args.training_mode)
        self.depth_reader = (
            DepthSidecarReader([dataset.root for dataset in self.datasets])
            if auxiliary in ("depth", "depth_flow")
            else None
        )
        self.primary_image_transform = _make_transform(primary_image_size)
        self.auxiliary_image_transform = _make_transform(auxiliary_image_size)
        self.subtask_segments = (
            _build_subtask_segments(base_dataset)
            if _has_language_mode(model_args)
            else None
        )
        self.begin_frame_cache = (
            EpisodeBeginFrameCache(base_dataset, primary_image_key)
            if getattr(model_args, "use_begin_frame_context", False)
            else None
        )

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        item = self.dataset[idx]

        task = item.get("task", "")
        caption = random.choice(self.instruction_dict[task]) if self.instruction_dict and task in self.instruction_dict else task

        result = {'caption': caption}

        images = item[self.primary_image_key]
        use_begin_frame_context = getattr(self.model_args, "use_begin_frame_context", False)
        supervise_rgb, _ = resolve_world_modalities(self.model_args.training_mode)
        if supervise_rgb:
            result["target_images"] = [images[1]] if use_begin_frame_context else (
                images[1:-1] if self.model_args.use_history_obs else images[1:]
            )
        _add_auxiliary_target(result, item, images, self)

        result["states"], _ = normalize_and_pad(
            item['observation.state'],
            self.norm_stats['observation.state'],
            self.model_args.max_state_dim,
        )
        normalized_actions, action_mask = normalize_and_pad(
            item['action'],
            self.norm_stats["action"],
            self.model_args.max_action_dim,
        )
        action_mask = _mask_action_padding(action_mask, item["action_is_pad"])
        padded_actions = pad_to_dim(item['action'], self.model_args.max_action_dim)[0]
        result["actions"], result["action_mask"] = normalized_actions, action_mask

        sample_num, chunk_size = self.model_args.sample_num, self.model_args.chunk_size
        if "raw_action" in self.model_args.action_condition_type:
            limits = torch.arange(0, sample_num + 1, device=padded_actions.device).unsqueeze(1) * chunk_size // max(1, sample_num)
            result["action_cond"] = padded_actions.unsqueeze(0) * (
                torch.arange(padded_actions.shape[0], device=padded_actions.device) < limits
            ).unsqueeze(-1)

        elif "learnable_action_token" in self.model_args.action_condition_type:
            limits = torch.arange(1, sample_num + 1, dtype=torch.float32).unsqueeze(1) * chunk_size // sample_num
            result["action_cond"] = (torch.arange(chunk_size, dtype=torch.float32) < limits).unsqueeze(-1)

        history_is_pad = False
        if self.model_args.use_history_obs:
            pad_key = f"{self.primary_image_key}_is_pad"
            history_is_pad = pad_key in item and _is_pad(item[pad_key][-1])

        if _has_language_mode(self.model_args):
            dataset_index = _to_int(item.get("dataset_index", 0))
            episode_index = _to_int(item["episode_index"])
            abs_index = _to_int(item["index"])
            history_subtask = ""
            if self.model_args.use_history_obs and not history_is_pad:
                history_start = (
                    _episode_start_index(self.subtask_segments, dataset_index, episode_index)
                    if use_begin_frame_context
                    else abs_index - self.model_args.history_obs_step
                )
                history_end = abs_index - 1 if use_begin_frame_context else abs_index
                if history_start is not None:
                    history_subtask = _aggregate_subtasks(
                        self.subtask_segments,
                        dataset_index,
                        episode_index,
                        history_start,
                        history_end,
                    )
            target_subtask = _aggregate_subtasks(
                self.subtask_segments,
                dataset_index,
                episode_index,
                abs_index,
                abs_index + self.model_args.chunk_size,
            )
            if not target_subtask and "subtask_text" in item:
                target_subtask = _normalize_subtask_text(item["subtask_text"])

            result["history_subtask_text"] = history_subtask
            result["target_subtask_text"] = target_subtask

        if use_begin_frame_context:
            dataset_index = _to_int(item.get("dataset_index", 0))
            episode_index = _to_int(item["episode_index"])
            begin_frame = self.begin_frame_cache.get(dataset_index, episode_index)
            input_imgs = [(begin_frame, self.primary_image_transform)]
            current_image_index = 1
            if self.model_args.use_history_obs and not history_is_pad:
                history_image = item[self.primary_image_key][-1]
                input_imgs.append((history_image, self.auxiliary_image_transform))
                current_image_index = 2
            input_imgs.append((item[self.primary_image_key][0], self.primary_image_transform))
        else:
            input_imgs = [(item[self.primary_image_key][0], self.primary_image_transform)]
            current_image_index = 0
            if self.model_args.use_history_obs:
                history_image = item[self.primary_image_key][-1]
                input_imgs.insert(0, (history_image, self.auxiliary_image_transform))
                current_image_index = 1

        if random.random() > self.model_args.auxiliary_drop_thresh:
            input_imgs += [
                (
                    item[key],
                    self.auxiliary_image_transform,
                )
                for key in self.auxiliary_image_key if key is not None
            ]

        result["current_image_index"] = current_image_index
        result["input_images"] = [
            transform(img) if img is not None else None
            for (img, transform) in input_imgs
        ]
        return result


def _collate_fn(batch, tokenize_func, tokenizer, model_args):
    input_images = [example.get("input_images") for example in batch]
    return_dict = {"input_images": input_images}

    supervise_rgb, auxiliary = resolve_world_modalities(model_args.training_mode)
    if supervise_rgb or auxiliary is not None:
        if supervise_rgb:
            return_dict["target_images"] = torch.stack(
                [item for example in batch for item in example["target_images"]]
            )
        if  model_args.action_condition_type in ["raw_action", "learnable_action_token"]:
            return_dict["action_cond"] = torch.cat([torch.as_tensor(example["action_cond"]) for example in batch], dim=0)

        if auxiliary == "depth":
            return_dict["target_auxiliary"] = torch.stack(
                [item for example in batch for item in example["target_auxiliary"]]
            )
        elif auxiliary == "flow":
            return_dict["flow_source_images"] = torch.stack(
                [item for example in batch for item in example["flow_source_images"]]
            )
            return_dict["flow_target_images"] = torch.stack(
                [item for example in batch for item in example["flow_target_images"]]
            )
        elif auxiliary == "depth_flow":
            # Mixed datasets can have different native depth resolutions.
            return_dict["auxiliary_depth_m"] = [
                item for example in batch for item in example["auxiliary_depth_m"]
            ]
            return_dict["flow_source_images"] = torch.stack(
                [item for example in batch for item in example["flow_source_images"]]
            )
            return_dict["flow_target_images"] = torch.stack(
                [item for example in batch for item in example["flow_target_images"]]
            )
        if auxiliary is not None:
            return_dict["auxiliary_target_valid"] = torch.cat(
                [example["auxiliary_target_valid"] for example in batch]
            )

    has_actions = all("actions" in example and "action_mask" in example and "states" in example for example in batch)
    if "action" in model_args.training_mode and has_actions:
        return_dict["actions"] = torch.stack([
            example["actions"] if isinstance(example["actions"], torch.Tensor)
            else torch.tensor(example["actions"])
            for example in batch
        ])
        return_dict["action_mask"] = torch.stack([
            example["action_mask"] if isinstance(example["action_mask"], torch.Tensor)
            else torch.tensor(example["action_mask"])
            for example in batch
        ])
        return_dict["states"] = torch.stack([
            example["states"] if isinstance(example["states"], torch.Tensor)
            else torch.tensor(example["states"])
            for example in batch
        ])
        if "keyframe_labels" in batch[0]:
            return_dict["keyframe_labels"] = torch.stack([example["keyframe_labels"] for example in batch])
            return_dict["keyframe_valid"] = torch.stack([example["keyframe_valid"] for example in batch])

    captions = [example["caption"] for example in batch]
    return_dict["caption"] = captions
    if any("current_image_index" in example for example in batch):
        return_dict["current_image_index"] = torch.tensor(
            [example.get("current_image_index", 0) for example in batch],
            dtype=torch.long,
        )
    language_mode = _has_language_mode(model_args)
    history_subtask_text = [example.get("history_subtask_text", "") for example in batch] if language_mode else None
    target_subtask_text = [example.get("target_subtask_text", "") for example in batch] if language_mode else None


    if any(imgs is not None for imgs in input_images):
        tokenized = tokenize_func(
            tokenizer,
            captions,
            input_images,
            training_mode=model_args.training_mode,
            history_subtask_text=history_subtask_text,
            target_subtask_text=target_subtask_text,
            return_subtask_labels=language_mode,
        )
        (
            return_dict["input_ids"],
            return_dict["attention_mask"],
            return_dict["pixel_values"],
            return_dict["image_sizes"],
        ) = tokenized[:4]
        if len(tokenized) > 4:
            return_dict["subtask_labels"] = tokenized[4]
    else:
        tokenized = tokenize_func(
            tokenizer,
            captions,
            training_mode=model_args.training_mode,
            history_subtask_text=history_subtask_text,
            target_subtask_text=target_subtask_text,
            return_subtask_labels=language_mode,
        )
        return_dict["input_ids"], return_dict["attention_mask"] = tokenized[:2]
        if len(tokenized) > 2:
            return_dict["subtask_labels"] = tokenized[2]
    return return_dict


def _current_input_image(sample, model_args):
    current_image_index = sample.get(
        "current_image_index",
        1 if model_args.use_history_obs else 0,
    )
    return sample["input_images"][current_image_index]


def get_train_datasets(data_args, training_args, model_args, tokenize_func, tokenizer):
    supervise_rgb, _ = resolve_world_modalities(model_args.training_mode)
    target_transform = v2.Compose([
        lambda img: resize_with_pad(img, data_args.target_image_size),
        v2.ToImage(),
        v2.ToDtype(torch.float32, scale=True),
        v2.Normalize([0.5], [0.5]),
    ])
    ground_truth_transform = _make_transform(data_args.primary_image_size)

    collate_fn = partial(
        _collate_fn,
        tokenize_func=tokenize_func,
        tokenizer=tokenizer,
        model_args=model_args,
    )

    base_dataset, norm_stats, instruction_dict, primary_image_key, auxiliary_image_keys = (
        load_robot_dataset(data_args, model_args)
    )
    random.seed(training_args.data_seed)
    eval_subset = torch.utils.data.Subset(
        base_dataset,
        random.sample(range(len(base_dataset)), min(len(base_dataset), training_args.world_size)),
    )
    wrapper_kwargs = dict(
        primary_image_size=data_args.primary_image_size,
        auxiliary_image_size=data_args.auxiliary_image_size,
        primary_image_key=primary_image_key,
        auxiliary_image_key=auxiliary_image_keys,
        norm_stats=norm_stats,
        model_args=model_args,
        instruction_dict=instruction_dict,
    )
    train_dataset = LeRobotTrainDataset(base_dataset, target_transform, **wrapper_kwargs)
    eval_dataset = LeRobotEvalDataset(eval_subset, **wrapper_kwargs)

    src_images = gt_images = None
    # Decoding before DataLoader forks can leave workers with inherited video state.
    if training_args.dataloader_num_workers == 0:
        src_images = [
            ground_truth_transform(_current_input_image(sample, model_args)) for sample in eval_dataset
        ]
        if supervise_rgb:
            gt_images = [ground_truth_transform(sample["target_images"][0]) for sample in eval_dataset]

    return train_dataset, eval_dataset, gt_images, src_images, collate_fn


class RoboTwinDataset(ConcatDataset):
    def __getitem__(self, index):
        item = super().__getitem__(index)
        if index < 0:
            index += len(self)
        item["dataset_index"] = bisect_right(self.cumulative_sizes, index)
        return item


def load_robot_dataset(data_args, model_args):
    dataset_root = Path(data_args.dataset_root_dir).resolve()
    with open(data_args.norm_stats_path) as stream:
        norm_stats = json.load(stream)[data_args.unnorm_key]

    if data_args.train_datasets == "dexjoco_multitask":
        dataset = DexJoCoMultiTaskDataset(
            dataset_root, _primary_image_offsets(model_args), model_args.chunk_size, include_actions=True,
        )
        primary, *wrists = DEXJOCO_CAMERA_KEYS
        return dataset, norm_stats, None, primary, wrists

    if data_args.train_datasets != "robotwin":
        raise ValueError(f"Unknown training dataset: {data_args.train_datasets!r}")

    variant = data_args.robotwin_variant or "aloha-agilex_*"
    candidates = [*dataset_root.glob(variant), *dataset_root.glob(f"*/{variant}")]
    if data_args.robotwin_variant is None or dataset_root.name == variant:
        candidates.append(dataset_root)
    repo_paths = sorted(
        path for path in candidates if (path / "meta").is_dir()
    )
    if not repo_paths:
        raise ValueError(f"No RoboTwin LeRobot repositories matching {variant} under {dataset_root}")

    repo_ids = [str(path.relative_to(dataset_root)) for path in repo_paths]

    # Use explicit local roots instead of a process-global Hugging Face cache.
    ds_meta = LeRobotDatasetMetadata(repo_ids[0], root=repo_paths[0])
    primary_image_key, left_wrist_image_key, right_wrist_image_key = (*ds_meta.camera_keys, None, None, None)[:3]

    common_offsets = _primary_image_offsets(model_args)

    delta_timestamps = {
        primary_image_key: [offset / ds_meta.fps for offset in common_offsets],
        "action": [t / ds_meta.fps for t in range(model_args.chunk_size)],
    }

    tasks = []
    for repo_id, repo_path in zip(repo_ids, repo_paths):
        episodes = _valid_subtask_episodes(repo_path) if _has_language_mode(model_args) else None
        if episodes == []:
            raise ValueError(f"No non-empty subtask episodes found in {repo_path}")
        tasks.append(LeRobotDataset(
            repo_id,
            root=repo_path,
            episodes=episodes,
            delta_timestamps=delta_timestamps,
            video_backend="pyav",
        ))
    dataset = RoboTwinDataset(tasks)

    instruction_dict = None
    if model_args.instruction_folder_path:
        with open(model_args.instruction_folder_path, 'r', encoding='utf-8') as f:
            instruction_dict = json.load(f)

    return dataset, norm_stats, instruction_dict, primary_image_key, [left_wrist_image_key, right_wrist_image_key]
