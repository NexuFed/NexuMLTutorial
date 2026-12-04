# Record episodes, fit a policy, and evaluate in Isaac

This exercise uses the public RGB CartPole task and two environments from the
NexuML workspace. Isaac records six short scripted force sweeps. The offline
environment converts the recordings and fits a small image-and-state policy.
The exported policy runs in Isaac on new seeds. The sweeps test the workflow;
they are not expert demonstrations of cart balance.

Set `NEXUML_ROOT` and `TUTORIAL_ROOT` to checkouts containing this workflow.
Run from the NexuML root. `ISAAC_PYTHON` is the interpreter in your prepared
[Isaac runtime](https://nexufed.github.io/NexuML/how-to/isaac-native-configuration/).
Use a new absolute directory for each run.

```bash
cd "$NEXUML_ROOT"
export NEXUML_EPISODE_ROOT="$PWD/runs/cartpole-episodes"
export NEXUML_LOGS_ROOT="$NEXUML_EPISODE_ROOT/logs"
export UV_PROJECT_ENVIRONMENT="$PWD/.venv-episodes"
unset VIRTUAL_ENV
uv sync --locked --python 3.12 --extra library --extra hdf5 --extra lerobot-lance --extra ray
```

## 1. Collect and convert

```bash
"$ISAAC_PYTHON" "$TUTORIAL_ROOT/examples/cartpole_episodes.py" collect "$NEXUML_EPISODE_ROOT"
uv run --no-sync python "$TUTORIAL_ROOT/examples/cartpole_episodes.py" convert "$NEXUML_EPISODE_ROOT"
```

The recorder saves RGB and state just before each command. The converter reads
`native/dataset.hdf5` and writes `lerobot/` and `lerobot_lance/`. It assigns the
first four episodes to training and the last two to test. Both outputs retain
the episode IDs, timestamps and split metadata.

Inspect two-step action windows without editing either dataset:

```bash
uv run --no-sync python - <<'PY'
import os
from pathlib import Path
from nexuml_library.data.lerobot import LeRobotDataSource

for name in ("lerobot", "lerobot_lance"):
    source = LeRobotDataSource(
        root=str(Path(os.environ["NEXUML_EPISODE_ROOT"]) / name),
        repo_id="local/recording",
        split_episodes={"train": (0, 1, 2, 3)},
        delta_timestamps={"action": (0.0, 1 / 60)},
    )
    train = source.build()
    _, targets = train[15]
    print(name, len(train), targets["action"].shape, targets["action_is_pad"].tolist())
PY
```

At the last frame of an episode the next action is padded. Its mask is `True`;
an action-chunk learner should exclude that value from the loss.
Reading Lance RGB uses TorchCodec and needs shared FFmpeg libraries and the
CUDA NPP runtime matching the installed wheel. The standard export uses PyAV.

## 2. Fit and export

```bash
uv run --no-sync nexuml train --scenario-file "$TUTORIAL_ROOT/examples/cartpole_imitation.py"
```

This example uses single-frame RGB and state from the standard LeRobot export to predict a
bounded scalar command. Look for optimizer steps, a test-set action MSE, and
the `policy/` output. The inference package is separate from the trainer
checkpoint.

On Ray, create the recording on a path visible to the workers and use the same
absolute `NEXUML_EPISODE_ROOT` when submitting. The worker must be able to write
to that path. Use this in place of the local training command, with the
dashboard address set to your Ray Jobs service. The job syncs the workspace
lock into its own worker environment; Isaac is unnecessary on that worker.

```bash
uv run --no-sync nexuml train --scenario-file "$TUTORIAL_ROOT/examples/cartpole_imitation.py" \
  --execution-profile configs/execution/ray.yaml \
  -O "execution.runtime_env.env_vars.NEXUML_LOGS_ROOT=$NEXUML_LOGS_ROOT" \
  -O 'execution.setup_command=["uv","sync","--locked","--python","3.12","--extra","library","--extra","lerobot-lance","--extra","ray"]'
```

The submission prints a job ID; wait for success before evaluating the policy.
The dataset stays on the shared path. Ray stages source/configuration files,
not the dataset.

## 3. Evaluate the package in a fresh simulator

```bash
"$ISAAC_PYTHON" -m nexuml evaluate "$NEXUML_EPISODE_ROOT/policy" --device cuda:0 \
  -O policy_evaluation.episodes=2
```

Evaluation uses seeds `11000` and `11001` and never uses the recorded test
frames to drive the scene. The returns and horizon counts check execution;
they do not measure learned balance. This package evaluates against the
native CartPole task. For Arena, use a task with the matching observation,
action, and success contract, then follow [Compose a headless Arena task](https://nexufed.github.io/NexuML/how-to/isaac-native-configuration/#compose-a-headless-arena-task).

To watch the policy, run playback separately in the Isaac environment:

```bash
"$ISAAC_PYTHON" -m nexuml play "$NEXUML_EPISODE_ROOT/policy" \
  --scenario-file "$TUTORIAL_ROOT/examples/cartpole_imitation.py" \
  --device cuda:0 --viewer viser --steps 3600 --real-time
```

Open the loopback address printed by Viser in a WebGL-capable browser.
For remote playback, forward that port over your existing private connection
while the process runs. This read-only viewer is only enabled during playback.

To adapt the example, see [Write a library component](08_write_a_library_component.md).
