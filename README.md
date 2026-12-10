# KIWI

**An Adaptive Robot Policy with Key-Interval World Imagination**

[![Project Page](https://img.shields.io/badge/Project-Page-2563eb?style=for-the-badge)](https://baizey.rvosuke.com/kiwi/)
[![Downloads](https://img.shields.io/badge/Hugging_Face-Weights-f59e0b?style=for-the-badge)](https://huggingface.co/Rvosuke/KIWI)
[![Paper](https://img.shields.io/badge/arXiv-Paper-b31b1b?style=for-the-badge)](https://arxiv.org/pdf/2612.08995)

KIWI uses a Key-Interval Predictor to decide when its robot policy should call the World Expert during manipulation.

![KIWI architecture showing the Key-Interval Predictor and the two action paths](assets/kiwi-figure2.png)

KIWI achieves **68.20% average success** across clean and randomized scenes on the 50-task RoboTwin 2.0 benchmark. It invokes the World Expert on 47.34% of chunks and reduces the additional latency over direct-action inference by 55.0% relative to always-on world conditioning.

## Pretrained weights

Download the RoboTwin weights and the RoboTwin and DexJoCo key-interval annotations from [Hugging Face](https://huggingface.co/Rvosuke/KIWI).

## Installation

Install the CUDA toolkit on a Linux machine with an NVIDIA GPU before setting up the training environment.

```bash
git clone https://github.com/Rvosuke/kiwi.git
cd kiwi
export KIWI_ROOT="$PWD"
conda env create -f configs/environment_lerobot.yml
conda activate kiwi-train
python -m pip install deepspeed
MAX_JOBS=4 python -m pip install flash-attn --no-build-isolation
```

## Training

Follow the [input preparation guide](auxiliary/README.md#robotwin-inputs) to set up the base models, demonstrations, depth, key-interval labels and SEA-RAFT. From the repository root, launch training with the [default RoboTwin configuration](configs/robotwin_all_image_action.yaml).

```bash
torchrun --standalone --nproc-per-node=8 train.py
```

For DexJoCo, see the [training guide](experiments/dexjoco/README.md).

## Evaluation

See the [RoboTwin guide](experiments/robotwin/README.md) to load the policy and connect it to the simulator.

## License

The original KIWI code is released under the [MIT License](LICENSE). Third-party components retain their respective license terms and notices.

## Citation

```bibtex
@misc{bai2026kiwi,
      title={KIWI: An Adaptive Robot Policy with Key-Interval World Imagination},
      author={Zeyang Bai and Kaichen Zhou and Xinhai Chang and Feng Chen and Nan Huang and Mengyu Wang and Fangneng Zhan},
      year={2026},
      eprint={2612.08995},
      archivePrefix={arXiv},
      primaryClass={cs.RO},
      url={https://arxiv.org/abs/2612.08995},
}
```
