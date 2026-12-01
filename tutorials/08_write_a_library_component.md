# Write a reusable observation encoder

[`observation_encoder.py`](../library/layers/feature/observation_encoder.py)
defines one component. The
`width` field is its only setting. `build(context)` infers how many inputs it
needs from the task. The runtime class applies a linear layer and `tanh`.

In the [two scenarios](../library/config/scenario/observation_encoder.py),
`cartpole_encoder()` uses the imported encoder at width `8` before its
categorical head, and `pendulum_encoder()` uses it at width `16` before its
continuous head. Each scenario wires the TensorDict keys; the component
does not choose a task or learner.

## One-time setup

After syncing the public environment from the [CartPole walkthrough](09_cartpole_local_and_ray.md),
install this tutorial library into that same environment. The encoder uses the
already-installed reinforcement dependencies; it does not need the audio or
DALI examples' dependencies.

```bash
uv pip install --no-deps --python "$UV_PROJECT_ENVIRONMENT/bin/python" /path/to/NexuMLTutorial
```

## Run and inspect the component

```bash
uv run --no-sync nexuml train tutorial-cartpole-encoder
uv run --no-sync nexuml train tutorial-pendulum-encoder
```

Inspect the feature tensors on a fixed input:

```bash
uv run --no-sync python - <<'PY'
import torch
from tensordict import TensorDict
from nexuml.core.compiler import compile
from nexuml.core.scenario_registry import get_scenario_registry

registry = get_scenario_registry()
for task, inputs in [("cartpole", 4), ("pendulum", 3)]:
    scenario = registry.get(f"tutorial-{task}-encoder")()
    features, _ = compile(scenario)(TensorDict({"observation": torch.zeros(1, inputs)}, [1]))
    print(task, features["encoded_observation"].shape[-1])
PY
```

Expect `cartpole 8` and `pendulum 16`. In `cartpole_encoder()`, change the
first argument of `_encode(8, ...)` to `12`. Reinstall your edited tutorial
library with the command above and rerun the probe: it should print
`cartpole 12` and `pendulum 16`. The library's existing `nexuml.libraries`
entry point discovers both scenarios and the encoder. There is no
per-component registration or lock.

If a plain PyTorch module already knows its input size and just transforms one
tensor, use `nn_module(...)` instead. Use a typed layer definition when the
component needs NexuML's build context, as this encoder does.
