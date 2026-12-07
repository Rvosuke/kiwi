# Prepare RoboTwin training inputs

Run the commands from the KIWI root with `KIWI_ROOT` set to that directory.

## RoboTwin inputs

Download the model files needed to load KIWI checkpoints.

```bash
hf download Alibaba-DAMO-Academy/RynnBrain-2B \
  --include '*.json' --include '*.txt' --include '*.jinja' --local-dir checkpoints/rynnbrain-2b
hf download SJTU-DENG-Lab/Sana_600M_512px_diffusers_64channels \
  transformer/config.json vae/config.json scheduler/scheduler_config.json \
  --local-dir checkpoints/sana-600m-64ch
```

To train from the base models, omit the RynnBrain filters. For Sana, replace the file list with `--include 'transformer/*' --include 'vae/*' --include 'scheduler/*'`.

```bash
export DATASET_ROOT="$KIWI_ROOT/datasets/RoboTwin-LeRobot"
hf download SJTU-DENG-Lab/RoboTwin-LeRobot --repo-type dataset \
  --include '*/aloha-agilex_clean_50/**' --local-dir "$DATASET_ROOT"
hf download SJTU-DENG-Lab/robotwin_seen_instruction robotwin_seen_instruction.json \
  --repo-type dataset --local-dir configs
```

Put each task's depth files in `depth/` next to its LeRobot `meta/`, `data/` and `videos/` directories. Put key-interval labels under `datasets/KIWI-labels/robotwin/sidecars/`, mirroring the source Parquet paths.

## Depth

On a Linux machine with an NVIDIA GPU, download `config.json` and `model.safetensors` for a nested metric depth model into `checkpoints/da3/`. [Depth Anything 3 models](https://huggingface.co/depth-anything)

```bash
export DA3_ROOT="$(dirname "$KIWI_ROOT")/Depth-Anything-3"
git clone --recurse-submodules https://github.com/ByteDance-Seed/Depth-Anything-3.git "$DA3_ROOT"
conda env create -f configs/environment_da3.yml
conda activate kiwi-da3
python -m pip install -e "$DA3_ROOT"
```

Run for each training task. Set `task` to the task directory name.

```bash
task=click_bell
python scripts/robotwin_da3/pipeline.py \
  --dataset-root "$DATASET_ROOT" \
  --task "$task" \
  --variant aloha-agilex_clean_50 \
  --output-root "$DATASET_ROOT/$task" \
  --work-root "$KIWI_ROOT/runs/da3" \
  --da3-root "$DA3_ROOT" \
  --model-dir "$KIWI_ROOT/checkpoints/da3"
```

## Optical flow

Keep `SEA_RAFT_ROOT` set in the shell that launches training.

```bash
conda activate kiwi-train
export SEA_RAFT_ROOT="$(dirname "$KIWI_ROOT")/SEA-RAFT"
git clone https://github.com/princeton-vl/SEA-RAFT.git "$SEA_RAFT_ROOT"
hf download MemorySlices/Tartan-C-T-TSKH-spring540x960-M model.safetensors \
  --local-dir "$KIWI_ROOT/.cache/sea_raft"
```

## Key-interval labels

To generate labels, copy the labeling config and set `dataset_root` to your RoboTwin LeRobot directory, `output_root` to a fresh directory and `api_base_url` to your Responses-compatible service. Set the environment variables named by `api_key_env` and `model_env`. [Labeling config](../configs/key_interval_labeling.json)

```bash
conda activate kiwi-train
mkdir -p runs
cp configs/key_interval_labeling.json runs/key_interval_labeling.json
# Edit runs/key_interval_labeling.json before launching.
python -m scripts.label_key_intervals --config runs/key_interval_labeling.json
```

Point the training config's `key_interval_sidecar_root` to `<output_root>/sidecars`.
