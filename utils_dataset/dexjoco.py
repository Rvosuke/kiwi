"""Read the complete rand_obj suite through the official multi-task schema."""

from bisect import bisect_right
from pathlib import Path

from torch.utils.data import ConcatDataset
from lerobot.datasets.lerobot_dataset import LeRobotDataset, LeRobotDatasetMetadata

from utils.transforms import pad_to_dim


TASK_CAMERAS = {
    "bimanual_assembly": ("ego", "wrist_left", "wrist_right"),
    "bimanual_hanoi": ("ego", "wrist_left", "wrist_right"),
    "bimanual_microwave_cook": ("ego", "wrist_left", "wrist_right"),
    "bimanual_photograph": ("ego", "wrist_left", "wrist_right"),
    "bimanual_unlock_ipad": ("ego", "wrist_left", "wrist_right"),
    "click_mouse": ("ego_right", "wrist", "wrist"),
    "fold_glasses": ("front", "wrist", "wrist"),
    "hammer_nail": ("front", "wrist", "wrist"),
    "pick_bucket": ("front", "wrist", "wrist"),
    "pinch_tongs": ("front", "wrist", "wrist"),
    "water_plant": ("front", "wrist", "wrist"),
}
CAMERA_KEYS = tuple(f"observation.images.{name}" for name in ("base", "wrist1", "wrist2"))


class DexJoCoMultiTaskDataset(ConcatDataset):
    def __init__(self, root, offsets, chunk_size, include_actions):
        datasets = []
        self.camera_maps = []
        for task, cameras in TASK_CAMERAS.items():
            repo = root / task
            metadata = LeRobotDatasetMetadata(task, root=repo)
            original_keys = tuple(f"observation.images.{name}" for name in cameras)
            timestamps = {original_keys[0]: [t / metadata.fps for t in offsets]}
            if include_actions:
                timestamps["action"] = [t / metadata.fps for t in range(chunk_size)]
            datasets.append(
                LeRobotDataset(task, root=repo, delta_timestamps=timestamps, video_backend="pyav")
            )
            self.camera_maps.append(dict(zip(CAMERA_KEYS, original_keys)))
        super().__init__(datasets)

    def __getitem__(self, index):
        if index < 0:
            index += len(self)
        dataset_index = bisect_right(self.cumulative_sizes, index)
        item = super().__getitem__(index)
        camera_map = self.camera_maps[dataset_index]
        for canonical, original in camera_map.items():
            item[canonical] = item[original]
        item[f"{CAMERA_KEYS[0]}_is_pad"] = item[f"{camera_map[CAMERA_KEYS[0]]}_is_pad"]
        # Pad raw coordinates before the shared normalization, as in the
        # official merged dataset. Keep source indices local for depth lookup.
        item["action"] = pad_to_dim(item["action"], 44)[0]
        item["observation.state"] = pad_to_dim(item["observation.state"], 46)[0]
        item["dataset_index"] = dataset_index
        return item
