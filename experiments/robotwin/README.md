# RoboTwin evaluation

Install the simulator and assets using the [RoboTwin guide](https://robotwin-platform.github.io/doc/usage/robotwin-install.html). The [KIWI policy adapter](policy.py) takes a RoboTwin observation and task instruction and returns end-effector actions.

In the GPU environment that runs KIWI, install its dependencies from the KIWI root.

```bash
python -m pip install -r experiments/robotwin/robotwin_requirements.txt
MAX_JOBS=4 python -m pip install flash-attn --no-build-isolation
```

Download the [processor and model configurations](../../auxiliary/README.md#robotwin-inputs) and put the weights under `checkpoints/KIWI-RoboTwin/`. To load the policy from the KIWI root, use the supplied [evaluation configuration](eval.yaml).

```python
from pathlib import Path

import yaml
from experiments.robotwin.policy import get_model

settings = yaml.safe_load(Path("experiments/robotwin/eval.yaml").read_text())
settings["checkpoint"] = "checkpoints/KIWI-RoboTwin"
policy = get_model(settings)
```

For closed-loop evaluation, connect the KIWI adapter to the simulator through the [RoboTwin policy evaluation interface](https://github.com/RoboTwin-Platform/RoboTwin#5-evaluate-policies-via-xpolicylab).
