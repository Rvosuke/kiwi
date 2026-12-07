"""Generate DA3 depth sidecars for one RoboTwin LeRobot repository."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
import json
import multiprocessing
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import h5py
import numpy as np
import pyarrow.parquet as pq
import yaml


ARRAYS = {
    "depth": ((), np.float16),
    "intrinsics": ((3, 3), np.float32),
    "extrinsics": ((3, 4), np.float32),
    "index": ((), np.int64),
    "episode_index": ((), np.int64),
    "frame_index": ((), np.int64),
}


@dataclass(frozen=True)
class Episode:
    index: int
    start: int
    length: int
    video: Path
    first_video_frame: int

    def path_in(self, work: Path) -> Path:
        return work / f"episode-{self.index:06d}"


def read_frame(stream, height: int, width: int) -> np.ndarray | None:
    frame_bytes = height * width * 3
    payload = bytearray(frame_bytes)
    view = memoryview(payload)
    offset = 0
    while offset < frame_bytes:
        count = stream.readinto(view[offset:])
        if not count:
            if offset:
                raise EOFError(f"partial RGB frame: {offset}/{frame_bytes} bytes")
            return None
        offset += count
    return np.frombuffer(payload, dtype=np.uint8).reshape(height, width, 3)


def probe_resolution(video: str) -> tuple[int, int]:
    """Return (height, width) of a video's first stream.

    Keeps rawvideo reshaping correct for datasets whose frames are not the
    default RoboTwin 480x640 resolution.
    """
    probe = subprocess.run(
        [
            "ffprobe", "-v", "error", "-select_streams", "v:0",
            "-show_entries", "stream=height,width", "-of", "json", video,
        ],
        check=True, capture_output=True, text=True,
    )
    stream = json.loads(probe.stdout)["streams"][0]
    return int(stream["height"]), int(stream["width"])


def decode_frames(episode: Episode, *, fps: int, ffmpeg_threads: int):
    video = str(episode.video)
    height, width = probe_resolution(video)
    command = [
        "ffmpeg", "-hide_banner", "-loglevel", "error",
        "-threads", str(ffmpeg_threads), "-ss", f"{episode.first_video_frame / fps:.8f}",
        "-noautorotate", "-i", video, "-map", "0:v:0", "-fps_mode", "passthrough",
        "-frames:v", str(episode.length), "-f", "rawvideo",
        "-pix_fmt", "rgb24", "-threads", str(ffmpeg_threads), "pipe:1",
    ]
    with subprocess.Popen(command, stdout=subprocess.PIPE) as process:
        try:
            for _ in range(episode.length):
                frame = read_frame(process.stdout, height, width)
                if frame is None:
                    raise EOFError(f"early end of video {video}")
                yield frame
            if process.wait():
                raise subprocess.CalledProcessError(process.returncode, command)
        finally:
            process.stdout.close()
            if process.poll() is None:
                process.terminate()


class VideoFrames:
    def __init__(self, episode: Episode, *, fps: int, ffmpeg_threads: int) -> None:
        self.episode = episode
        self.frames = decode_frames(episode, fps=fps, ffmpeg_threads=ffmpeg_threads)
        self.cache: list[np.ndarray] = []
        self.start = 0

    def __len__(self) -> int:
        return self.episode.length

    def __getitem__(self, span: slice) -> list[np.ndarray]:
        start, stop, step = span.indices(len(self))
        if step != 1 or start < self.start:
            raise ValueError("DA3 chunks must advance in contiguous slices")
        self.cache = self.cache[start - self.start :]
        self.start = start
        while len(self.cache) < stop - start:
            self.cache.append(next(self.frames))
        return self.cache[: stop - start]

    def finish(self) -> None:
        if next(self.frames, None) is not None:
            raise ValueError("DA3 did not consume every source frame")

    def close(self) -> None:
        self.frames.close()


def load_episodes(repo: Path, camera: str) -> tuple[list[Episode], int]:
    info = json.loads((repo / "meta/info.json").read_text())
    fps = info["fps"]
    video_key = f"videos/{camera}"
    columns = [
        "episode_index", "dataset_from_index", "length",
        f"{video_key}/chunk_index", f"{video_key}/file_index", f"{video_key}/from_timestamp",
    ]
    metadata = pq.read_table(
        sorted((repo / "meta/episodes").rglob("*.parquet")), columns=columns,
    ).sort_by([("dataset_from_index", "ascending")])

    episodes = []
    next_index = 0
    for row in metadata.to_pylist():
        start, length = row["dataset_from_index"], row["length"]
        # A gap or overlap would associate depth with the wrong dataset rows.
        if start != next_index or length <= 0:
            raise ValueError(f"Episode rows do not cover a contiguous frame grid: {repo}")
        video = repo / info["video_path"].format(
            video_key=camera, chunk_index=row[f"{video_key}/chunk_index"],
            file_index=row[f"{video_key}/file_index"],
        )
        first = round(row[f"{video_key}/from_timestamp"] * fps)
        episodes.append(Episode(row["episode_index"], start, length, video, first))
        next_index += length
    if (not episodes or next_index != info["total_frames"]
            or len({episode.index for episode in episodes}) != len(episodes)):
        raise ValueError(f"Episode metadata does not uniquely cover all source frames: {repo}")
    return episodes, fps


def make_episode_hdf5_runner(base_class: type, *, process_res: int) -> type:
    class EpisodeHDF5Runner(base_class):
        def __init__(self, image_dir, save_dir, config):
            super().__init__(image_dir, save_dir, config)
            self.episode_hdf5 = Path(save_dir) / "episode.h5"

        def process_episode(self, frames: VideoFrames):
            infer = self.model.inference

            def infer_resized(images, **kwargs):
                return infer(images, process_res=process_res,
                             process_res_method="upper_bound_resize", **kwargs)

            self.model.inference = infer_resized
            self.img_list = frames
            try:
                self.process_long_sequence()
                self.img_list.finish()
                # Upstream only saves predictions inside the inter-chunk alignment loop.
                if len(self.chunk_indices) == 1 and not self.episode_hdf5.is_file():
                    predictions = np.load(
                        Path(self.result_unaligned_dir) / "chunk_0.npy", allow_pickle=True
                    ).item()
                    self.save_depth_conf_result(
                        predictions, 0, 1.0, np.eye(3), np.zeros(3)
                    )
                self._write_aligned_extrinsics()
            finally:
                self.img_list.close()

        def save_depth_conf_result(self, predictions, chunk_idx, s, R, T):
            chunk_start, chunk_end = self.chunk_indices[chunk_idx]
            frame_count = chunk_end - chunk_start
            depth = predictions.depth
            if frame_count == 1 and depth.ndim == 2:
                depth = depth[None]
            if len(self.chunk_indices) == 1 or chunk_idx == len(self.chunk_indices) - 1:
                stop = frame_count
            else:
                stop = frame_count - self.overlap_e
            append_frames = self.chunk_size - self.overlap
            if not self.episode_hdf5.exists():
                height, width = depth.shape[-2:]
                with h5py.File(self.episode_hdf5, "x") as handle:
                    handle.create_dataset(
                        "depth", shape=(len(self.img_list), height, width), dtype="float16",
                        chunks=(min(append_frames, len(self.img_list)), height, width),
                        compression="gzip", compression_opts=1, shuffle=True, track_times=False,
                    )
                    handle.create_dataset(
                        "intrinsics", shape=(len(self.img_list), 3, 3), dtype="float32",
                        chunks=(min(append_frames, len(self.img_list)), 3, 3), track_times=False,
                    )
                    handle.create_dataset(
                        "extrinsics", shape=(len(self.img_list), 3, 4), dtype="float32",
                        chunks=(min(append_frames, len(self.img_list)), 3, 4), track_times=False,
                    )
            target = slice(chunk_start, chunk_start + stop)
            with h5py.File(self.episode_hdf5, "r+") as handle:
                handle["depth"][target] = depth[:stop].astype(np.float16, copy=False)
                handle["intrinsics"][target] = predictions.intrinsics[:stop].astype(
                    np.float32, copy=False
                )
                handle["extrinsics"][target] = predictions.extrinsics[:stop].astype(
                    np.float32, copy=False
                )

        # A single chunk has no overlap to trim from its camera-pose sequence.
        def save_camera_poses(self):
            all_poses = [None] * len(self.img_list)
            all_intrinsics = [None] * len(self.img_list)

            first_chunk_range, first_chunk_extrinsics = self.all_camera_poses[0]
            _, first_chunk_intrinsics = self.all_camera_intrinsics[0]
            first_chunk_end = (
                first_chunk_range[1]
                if len(self.all_camera_poses) == 1
                else first_chunk_range[1] - self.overlap_e
            )
            for local_idx, global_idx in enumerate(
                range(first_chunk_range[0], first_chunk_end)
            ):
                w2c = np.eye(4)
                w2c[:3, :] = first_chunk_extrinsics[local_idx]
                all_poses[global_idx] = np.linalg.inv(w2c)
                all_intrinsics[global_idx] = first_chunk_intrinsics[local_idx]

            for chunk_idx in range(1, len(self.all_camera_poses)):
                chunk_range, chunk_extrinsics = self.all_camera_poses[chunk_idx]
                _, chunk_intrinsics = self.all_camera_intrinsics[chunk_idx]
                s, R, t = self.sim3_list[chunk_idx - 1]
                transform = np.eye(4)
                transform[:3, :3] = s * R
                transform[:3, 3] = t
                chunk_end = (
                    chunk_range[1] - self.overlap_e
                    if chunk_idx < len(self.all_camera_poses) - 1
                    else chunk_range[1]
                )
                for local_idx, global_idx in enumerate(
                    range(chunk_range[0] + self.overlap_s, chunk_end)
                ):
                    source_idx = local_idx + self.overlap_s
                    w2c = np.eye(4)
                    w2c[:3, :] = chunk_extrinsics[source_idx]
                    c2w = np.linalg.inv(w2c)
                    transformed_c2w = transform @ c2w
                    transformed_c2w[:3, :3] /= s
                    all_poses[global_idx] = transformed_c2w
                    all_intrinsics[global_idx] = chunk_intrinsics[source_idx]

            output_dir = Path(self.output_dir)
            with (output_dir / "camera_poses.txt").open(
                "w", encoding="utf-8"
            ) as stream:
                for pose in all_poses:
                    stream.write(" ".join(str(value) for value in pose.flatten()))
                    stream.write("\n")
            with (output_dir / "intrinsic.txt").open(
                "w", encoding="utf-8"
            ) as stream:
                for intrinsic in all_intrinsics:
                    stream.write(
                        f"{intrinsic[0, 0]} {intrinsic[1, 1]} "
                        f"{intrinsic[0, 2]} {intrinsic[1, 2]}\n"
                    )

        def _write_aligned_extrinsics(self):
            lines = (Path(self.output_dir) / "camera_poses.txt").read_text().splitlines()
            extrinsics = []
            for line in lines:
                c2w = np.asarray(line.split(), dtype=np.float64).reshape(4, 4)
                extrinsics.append(np.linalg.inv(c2w).astype(np.float32)[:3, :4])
            with h5py.File(self.episode_hdf5, "r+") as handle:
                handle["extrinsics"][:] = np.stack(extrinsics)
                handle.flush()

    return EpisodeHDF5Runner


def run_worker(gpu: str, episodes: list[Episode], work: Path, fps: int,
               args: argparse.Namespace) -> None:
    os.environ["CUDA_VISIBLE_DEVICES"] = gpu
    streaming = args.da3_root / "da3_streaming"
    os.chdir(streaming)
    sys.path.insert(0, str(streaming))
    from da3_streaming import DA3_Streaming

    config = yaml.safe_load((streaming / "configs/base_config.yaml").read_text())
    config["Weights"].update(
        DA3=str(args.model_dir / "model.safetensors"),
        DA3_CONFIG=str(args.model_dir / "config.json"),
    )
    config["Model"].update(
        chunk_size=args.chunk_size, overlap=args.overlap, loop_enable=False,
        align_method="sim3", align_lib="triton", delete_temp_files=True, save_debug_info=False, save_depth_conf_result=True,
    )
    runner_class = make_episode_hdf5_runner(DA3_Streaming, process_res=args.process_res)
    for episode in episodes:
        folder = str(episode.path_in(work))
        runner = runner_class(folder, folder, config)
        try:
            frames = VideoFrames(episode, fps=fps, ffmpeg_threads=args.ffmpeg_threads)
            runner.process_episode(frames)
        finally:
            runner.close()
        del runner


def pack_sidecar(depth_root: Path, work: Path, episodes: list[Episode], recipe: dict) -> None:
    total_frames = sum(episode.length for episode in episodes)
    with h5py.File(episodes[0].path_in(work) / "episode.h5", "r") as first:
        depth_shape = first["depth"].shape[1:]
    arrays = {**ARRAYS, "depth": (depth_shape, np.float16)}
    hdf5_path = Path("data/chunk-000/file-000.h5")
    dataset_id = depth_root.parent.name
    attributes = dict(dataset_id=dataset_id, total_frames=total_frames)

    with TemporaryDirectory(prefix=".da3-", dir=depth_root.parent) as temp:
        staging = Path(temp) / "depth"
        path = staging / hdf5_path
        path.parent.mkdir(parents=True)
        with h5py.File(path, "x") as output:
            for name, (shape, dtype) in arrays.items():
                options = {}
                if name == "depth":
                    options = dict(chunks=(min(8, total_frames), *shape),
                                   compression="gzip", compression_opts=1, shuffle=True)
                output.create_dataset(name, (total_frames, *shape), dtype=dtype, **options)
            output.attrs.update(attributes)
            for episode in episodes:
                with h5py.File(episode.path_in(work) / "episode.h5", "r") as source:
                    if source["depth"].shape != (episode.length, *depth_shape):
                        raise ValueError(f"Inconsistent depth shape in episode {episode.index}")
                    for offset in range(0, episode.length, 120):
                        stop = min(offset + 120, episode.length)
                        target = slice(episode.start + offset, episode.start + stop)
                        for name in ("depth", "intrinsics", "extrinsics"):
                            output[name][target] = source[name][offset:stop]
                        output["index"][target] = np.arange(target.start, target.stop)
                        output["episode_index"][target] = episode.index
                        output["frame_index"][target] = np.arange(offset, stop)
        metadata = {
            **attributes,
            "hdf5_path": hdf5_path.as_posix(),
            "datasets": {
                name: {"shape": [total_frames, *shape], "dtype": np.dtype(dtype).name}
                for name, (shape, dtype) in arrays.items()
            },
            "generation": recipe,
        }
        (staging / "meta").mkdir()
        (staging / "meta/info.json").write_text(json.dumps(metadata, indent=2) + "\n")
        if os.path.lexists(depth_root):
            raise FileExistsError(depth_root)
        staging.rename(depth_root)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", required=True)
    parser.add_argument("--variant", required=True)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--work-root", type=Path, required=True)
    parser.add_argument("--da3-root", type=Path, required=True,
                        help="Path to a Depth Anything 3 source checkout")
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--gpus", default="0")
    parser.add_argument("--ffmpeg-threads", type=int, default=4)
    parser.add_argument("--camera", default="observation.images.cam_high")
    parser.add_argument("--process-res", type=int, default=504)
    parser.add_argument("--chunk-size", type=int, default=120)
    parser.add_argument("--overlap", type=int, default=60)
    args = parser.parse_args()
    repo = (args.dataset_root / args.task / args.variant).resolve()
    depth_root = (args.output_root / args.variant).resolve() / "depth"
    if os.path.lexists(depth_root):
        raise FileExistsError(depth_root)
    args.da3_root = args.da3_root.expanduser().resolve()
    args.model_dir = args.model_dir.expanduser().resolve()
    (args.model_dir / "model.safetensors").stat()
    (args.model_dir / "config.json").stat()
    (args.da3_root / "da3_streaming/da3_streaming.py").stat()

    episodes, fps = load_episodes(repo, args.camera)
    gpus = args.gpus.split(",")
    # Assign the longest episodes first to balance worker frame counts.
    assigned = {gpu: [] for gpu in gpus}
    for episode in sorted(episodes, key=lambda value: -value.length):
        gpu = min(assigned, key=lambda key: sum(value.length for value in assigned[key]))
        assigned[gpu].append(episode)
    assigned = {gpu: group for gpu, group in assigned.items() if group}
    recipe = dict(
        camera=args.camera, fps=fps, process_res=args.process_res,
        process_res_method="upper_bound_resize", chunk_size=args.chunk_size,
        overlap=args.overlap, align_method="sim3", align_backend="triton",
    )
    print(json.dumps(recipe), flush=True)
    args.work_root.mkdir(parents=True, exist_ok=True)
    depth_root.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="da3-", dir=args.work_root.resolve()) as temp:
        work = Path(temp)
        with ProcessPoolExecutor(
            max_workers=len(assigned), mp_context=multiprocessing.get_context("spawn"),
            max_tasks_per_child=1,
        ) as pool:
            jobs = [pool.submit(run_worker, gpu, group, work, fps, args)
                    for gpu, group in assigned.items()]
            for job in jobs:
                job.result()
        pack_sidecar(depth_root, work, episodes, recipe)
    print(f"Published {depth_root}")


if __name__ == "__main__":
    main()
