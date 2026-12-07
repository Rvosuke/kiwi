"""Generate Dense key-interaction labels and frame-aligned LeRobot sidecars."""

import argparse
import base64
from concurrent.futures import ThreadPoolExecutor, as_completed
from decimal import Decimal
from fractions import Fraction
import io
import json
import math
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import av
import httpx
import numpy as np
from jsonschema import Draft202012Validator
from openai import OpenAI
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from prompts.runtime import PromptTemplate


INDICES = ["index", "episode_index", "frame_index"]
GENERATOR_TEMPLATE = PromptTemplate("generator")
SCHEMA = GENERATOR_TEMPLATE.schema
VALIDATOR = Draft202012Validator(SCHEMA)


def source_images(repo, info, episode, camera, sampling_fps, max_input_images):
    key = f"observation.images.{camera}"
    video = repo / info["video_path"].format(
        video_key=key, chunk_index=episode[f"videos/{key}/chunk_index"],
        file_index=episode[f"videos/{key}/file_index"])
    fps = info["fps"]
    stride = Fraction(fps, sampling_fps)
    # Truncating a fractional stride would silently use a different sampling rate.
    if stride.denominator != 1:
        raise ValueError("sampling_fps must divide the source frame rate")
    requested = range(0, episode["length"], int(stride))
    if max_input_images is not None and len(requested) > max_input_images:
        raise ValueError(f"{video}: episode needs {len(requested)} images at {sampling_fps} FPS")
    wanted = set(requested)
    first = round(episode[f"videos/{key}/from_timestamp"] * fps)
    content, seen = [], []
    with av.open(str(video)) as source:
        stream = source.streams.video[0]
        source.seek(int(Fraction(first, fps) / stream.time_base), stream=stream, backward=True)
        for frame in source.decode(stream):
            index = round(float(frame.pts * stream.time_base) * fps) - first
            if index >= episode["length"]:
                break
            if index in wanted:
                with io.BytesIO() as buffer:
                    frame.to_image().save(buffer, format="JPEG", quality=90)
                    encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
                content.extend([
                    {"type": "input_text", "text":
                     f"{camera}: frame_index={index}, episode_time={index / fps:.6f} seconds."},
                    {"type": "input_image", "image_url": "data:image/jpeg;base64," + encoded},
                ])
                seen.append(index)
    # An incomplete clip must not produce apparently complete episode labels.
    if seen != list(requested):
        raise ValueError(f"Missing or duplicated source frames: {video}")
    return content


def interval_mask(labels, length, fps):
    VALIDATOR.validate(labels)
    mask = np.zeros(length, dtype=np.bool_)
    previous_end = 0.0
    duration = length / fps
    rounded_duration = float(f"{duration:.6f}")
    for interval in labels["key_intervals"]:
        start, end = interval["start"], interval["end"]
        confidence = interval["confidence"]
        # Accept the displayed duration or its exact rounding to 3–5 decimals.
        if start < end and (end == rounded_duration or (end > duration and end in {round(rounded_duration, n) for n in (3, 4, 5)})):
            end = duration
        # Slicing would silently clip malformed external predictions or accept reversed spans.
        if not (math.isfinite(start) and math.isfinite(end)
                and previous_end <= start < end <= duration
                and math.isfinite(confidence) and 0 <= confidence <= 1):
            raise ValueError("Predicted intervals violate episode bounds, order, or confidence")
        begin = math.floor(Decimal(str(start)) * fps)
        finish = length if end == duration else math.ceil(Decimal(str(end)) * fps)
        mask[begin:finish] = True
        previous_end = end
    return mask


def label_episode(config, client, model, prompt_template, repo, info, episode):
    source = repo / info["data_path"].format(
        chunk_index=episode["data/chunk_index"], file_index=episode["data/file_index"])
    table = pq.read_table(source, columns=INDICES)
    table = table.filter(pc.equal(table["episode_index"], episode["episode_index"]))
    # Episode-local predictions would otherwise attach to the wrong source rows.
    if table["frame_index"].to_pylist() != list(range(episode["length"])):
        raise ValueError(f"Source episode frame order disagrees with metadata: {source}")
    sampling_fps = config["sampling_fps"]
    inputs = {
        "task": episode["tasks"][0],
        "video": {"fps": sampling_fps, "duration": f"{episode['length'] / info['fps']:.6f} seconds"},
        "previous": [],
    }
    content = [{"type": "input_text", "text": prompt_template.render(inputs)}]
    camera = config["camera"]
    if camera is None:
        (camera,) = (key.removeprefix("observation.images.") for key in info["features"]
                     if key.startswith("observation.images.") and "wrist" not in key)
    content.extend(source_images(repo, info, episode, camera, sampling_fps, config["max_input_images"]))
    options = {}
    if config["reasoning_effort"] is not None:
        options["reasoning"] = {"effort": config["reasoning_effort"]}
    if config["thinking"] is not None:
        options["extra_body"] = {"thinking": config["thinking"]}
    response = client.responses.create(
        model=model, input=[{"role": "user", "content": content}],
        text=prompt_template.response_format(),
        max_output_tokens=config["max_output_tokens"], store=config["store"], **options)
    stem = f"episode-{episode['episode_index']:06d}"
    output = Path(config["output_root"])
    repo_name = repo.relative_to(Path(config["dataset_root"]))
    response_path = output / "responses" / repo_name / f"{stem}.json"
    response_path.parent.mkdir(parents=True, exist_ok=True)
    response_path.write_text(response.model_dump_json(indent=2) + "\n")
    # Truncated responses can contain parseable JSON but omit later changes.
    if response.status != "completed":
        raise RuntimeError(f"Labeling response did not complete: {response_path}")
    mask = interval_mask(json.loads(response.output_text), episode["length"], info["fps"])
    table = table.append_column("key_interval", pa.array(mask, type=pa.bool_()))
    mask_path = output / "masks" / repo_name / f"{stem}.parquet"
    mask_path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(table, mask_path)
    print(json.dumps({"repo": str(repo_name), "episode_index": episode["episode_index"],
                      "frames": len(mask), "key_frames": int(mask.sum()),
                      "camera": camera, "sampling_fps": sampling_fps}), flush=True)
    return source, table


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True, help="Path to the labeling JSON config")
    config = json.loads(parser.parse_args().config.read_text())
    dataset = Path(config["dataset_root"])
    output = Path(config["output_root"])
    model = os.environ[config["model_env"]]
    api_key = os.environ[config["api_key_env"]]
    config["api_base_url"] = config["api_base_url"] or os.environ["OPENAI_BASE_URL"]
    # A fresh run must not mix its predictions with a previous run's files.
    output.mkdir(parents=True)
    root = Path(__file__).resolve().parents[1]
    prompt_template = PromptTemplate(
        "generator",
        prompt_path=root / config["prompt_path"],
        definition_path=root / config["interaction_definition_path"],
    )
    (output / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    (output / "prompt.txt").write_text(prompt_template.render(
        {"task": "<task>", "video": {"fps": 10, "duration": "<duration>"}, "previous": []}
    ))
    jobs = []
    for path in sorted(dataset.glob(f"*/{config['variant']}/meta/info.json")):
        repo = path.parent.parent
        info = json.loads(path.read_text())
        episodes = pq.read_table(sorted((repo / "meta/episodes").rglob("*.parquet")))
        jobs.extend((repo, info, episode) for episode in episodes.to_pylist())
    # Empty discovery must not be reported as a successful labeling run.
    if not jobs:
        raise ValueError("No episodes found under dataset_root for the configured variant")
    groups = {}
    with OpenAI(api_key=api_key, base_url=config["api_base_url"],
                timeout=httpx.Timeout(config["request_timeout_second"],
                                      connect=config["connect_timeout_second"]),
                max_retries=config["sdk_max_retries"]) as client:
        with ThreadPoolExecutor(max_workers=config["concurrency"]) as pool:
            futures = [pool.submit(label_episode, config, client, model, prompt_template, *job) for job in jobs]
            for future in as_completed(futures):
                source, table = future.result()
                groups.setdefault(source, []).append(table)
    frames = 0
    for source, tables in sorted(groups.items()):
        merged = pa.concat_tables(tables).sort_by([("index", "ascending")])
        # Missing or duplicated episode rows would silently corrupt training supervision.
        if not merged.select(INDICES).equals(pq.read_table(source, columns=INDICES)):
            raise ValueError(f"Sidecar rows disagree with the source shard: {source}")
        target = output / "sidecars" / source.relative_to(dataset)
        target.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(merged, target)
        frames += merged.num_rows
    print(json.dumps({"episodes": len(jobs), "source_shards": len(groups), "frames": frames}), flush=True)


if __name__ == "__main__":
    main()
