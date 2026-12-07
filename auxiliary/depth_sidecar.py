"""Read depth sidecars without sharing HDF5 handles across workers."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path

import h5py
import numpy as np


@dataclass(frozen=True)
class DepthSidecarSpec:
    dataset_id: str
    hdf5_path: Path
    total_frames: int


def _load_and_validate_spec(root: Path) -> DepthSidecarSpec:
    depth_root = root / "depth"
    with (depth_root / "meta" / "info.json").open() as stream:
        metadata = json.load(stream)

    total_frames = int(metadata["total_frames"])
    datasets = metadata.get("datasets", {})
    identity = "dataset_id" if "dataset_id" in metadata else "suite"
    dataset_id = metadata.get(identity)
    if dataset_id != root.name:
        raise ValueError(f"depth sidecar {identity} mismatch")

    depth = datasets.get("depth", {})
    shape = depth.get("shape") if isinstance(depth, dict) else None
    indexed = identity == "dataset_id"
    if (
        not isinstance(shape, list)
        or len(shape) != (3 if indexed else 2)
        or any(type(dimension) is not int or dimension <= 0 for dimension in shape)
        or (indexed and shape[0] != total_frames)
        or depth.get("dtype") != "float16"
    ):
        raise ValueError("depth sidecar shape/dtype mismatch")
    depth_shape = (total_frames, *shape[-2:])
    expected_arrays = {
        "depth": (depth_shape, np.dtype("float16")),
        "index": ((total_frames,), np.dtype("int64")),
        "episode_index": ((total_frames,), np.dtype("int64")),
        "frame_index": ((total_frames,), np.dtype("int64")),
    }

    if indexed:
        optional = {
            "intrinsics": ((total_frames, 3, 3), np.dtype("float32")),
            "extrinsics": ((total_frames, 3, 4), np.dtype("float32")),
            "confidence": (depth_shape, np.dtype("float16")),
        }
        expected_arrays.update({name: spec for name, spec in optional.items() if name in datasets})
        expected_metadata = {
            name: {"shape": list(array_shape), "dtype": dtype.name}
            for name, (array_shape, dtype) in expected_arrays.items()
        }
        if datasets != expected_metadata:
            raise ValueError("depth sidecar datasets do not match metadata")

    hdf5_path = (depth_root if indexed else root) / metadata["hdf5_path"]
    with h5py.File(hdf5_path, "r") as handle:
        if not set(expected_arrays) <= set(handle) or (indexed and set(handle) != set(expected_arrays)):
            raise ValueError("depth sidecar HDF5 datasets do not match metadata")
        for name, (expected_shape, expected_dtype) in expected_arrays.items():
            array = handle[name]
            if array.shape != expected_shape or array.dtype != expected_dtype:
                raise ValueError(
                    f"depth sidecar {name} expected shape {expected_shape} "
                    f"dtype {expected_dtype}, got {array.shape} {array.dtype}"
                )
        if handle.attrs.get(identity) != dataset_id or handle.attrs.get("total_frames") != total_frames:
            raise ValueError("depth sidecar HDF5 identity or frame count mismatch")
        if not np.array_equal(handle["index"][:], np.arange(total_frames, dtype=np.int64)):
            raise ValueError("depth sidecar global index is not contiguous")

    return DepthSidecarSpec(dataset_id, hdf5_path, total_frames)


def _validate_indices(indices: np.ndarray, total_frames: int) -> None:
    if indices.ndim != 1:
        raise ValueError("frame indices must be one-dimensional")
    if indices.size and (indices.min() < 0 or indices.max() >= total_frames):
        raise IndexError("depth sidecar frame index out of range")


class DepthSidecarReader:
    def __init__(self, dataset_roots) -> None:
        self._specs = tuple(
            _load_and_validate_spec(Path(root)) for root in dataset_roots
        )
        self._pid = None
        self._handles = {}

    def _handle(self, dataset_index: int):
        pid = os.getpid()
        if self._pid != pid:
            self.close()
            self._pid = pid
        if dataset_index not in self._handles:
            self._handles[dataset_index] = h5py.File(
                self._specs[dataset_index].hdf5_path,
                "r",
            )
        return self._handles[dataset_index]

    def read(
        self,
        dataset_index: int,
        frame_indices,
        expected_episode_indices=None,
    ) -> np.ndarray:
        indices = np.asarray(frame_indices, dtype=np.int64)
        _validate_indices(indices, self._specs[dataset_index].total_frames)

        unique, inverse = np.unique(indices, return_inverse=True)
        handle = self._handle(dataset_index)
        actual_indices = handle["index"][unique]
        if not np.array_equal(actual_indices, unique):
            dataset_id = self._specs[dataset_index].dataset_id
            raise ValueError(
                f"depth sidecar {dataset_id} index mismatch for requested rows "
                f"{unique.tolist()}"
            )
        if expected_episode_indices is not None:
            actual = handle["episode_index"][unique][inverse]
            expected = np.asarray(expected_episode_indices, dtype=np.int64)
            if not np.array_equal(actual, expected):
                raise ValueError("depth sidecar episode mismatch")
        return handle["depth"][unique][inverse]

    def close(self) -> None:
        for handle in self._handles.values():
            handle.close()
        self._handles = {}
        self._pid = None

    def __getstate__(self):
        state = self.__dict__.copy()
        state["_handles"] = {}
        state["_pid"] = None
        return state
