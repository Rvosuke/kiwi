# DexJoCo training

Use the `rand-obj` LeRobot data with one repository per task under `datasets/DexJoCo-LeRobot/dexjoco_lerobot_datasets/`. Place the depth sidecar in `<task>/depth/` and the key-interval labels in `datasets/KIWI-labels/dexjoco/sidecars/dexjoco_lerobot_datasets/<task>/data/`.

Prepare the base models, SEA-RAFT and training environment using the [shared setup](../../README.md#installation) and [input preparation guide](../../auxiliary/README.md). From the KIWI root, launch training.

```bash
torchrun --standalone --nproc-per-node=8 train.py --config_file configs/dexjoco.yaml
```
