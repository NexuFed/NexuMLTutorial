# Record episodes, fit a policy, and evaluate in Isaac

This exercise uses the public RGB CartPole task and one locked Physical AI
environment. Isaac records six short scripted force sweeps. Offline processes
use the same interpreter to convert the recordings and fit an image-and-state policy.
The exported policy runs in Isaac on new seeds. The sweeps test the workflow;
they are not expert demonstrations of cart balance.

Set `NEXUML_ROOT` and `TUTORIAL_ROOT` to checkouts containing this workflow.
Run from the NexuML root on a CUDA workstation. Use a new absolute directory
for each run. Follow the [installation prerequisites](https://nexufed.github.io/NexuML/how-to/isaac-native-configuration/#install-from-the-workspace-lock).
This example uses Newton MJWarp and the Newton renderer. It needs no Kit
launch settings.

```bash
cd "$NEXUML_ROOT"
export NEXUML_EPISODE_ROOT="$PWD/runs/cartpole-episodes"
export NEXUML_LOGS_ROOT="$NEXUML_EPISODE_ROOT/logs"
uv run --no-project --python 3.12 scripts/sync_physical_ai.py "$PWD/.venv"
export PYTHON="$PWD/.venv/bin/python"
```

## 1. Collect and convert

```bash
"$PYTHON" "$TUTORIAL_ROOT/examples/cartpole_episodes.py" collect "$NEXUML_EPISODE_ROOT"
"$PYTHON" "$TUTORIAL_ROOT/examples/cartpole_episodes.py" convert "$NEXUML_EPISODE_ROOT"
```

The recorder saves RGB and state just before each command. The converter reads
`native/dataset.hdf5` and writes `lerobot/` and `lerobot_lance/`. It assigns the
first four episodes to training and the last two to test. Both outputs retain
the episode IDs, timestamps and split metadata.

Inspect two-step action windows without editing either dataset:

```bash
"$PYTHON" - <<'PY'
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
On Linux without system FFmpeg, run the snippet above from the NexuML root
with `bash scripts/physical_ai_video.sh "$PWD/.venv" -` in place of
`"$PYTHON" -` to use the locked PyAV wheel's libraries.

## 2. Fit and export

```bash
"$PYTHON" -m nexuml train --scenario-file "$TUTORIAL_ROOT/examples/cartpole_imitation.py"
```

This example uses single-frame RGB and state from the standard LeRobot export to predict a
bounded scalar command. Look for optimizer steps, a test-set action MSE, and
the `policy/` output. The inference package is separate from the trainer
checkpoint.

To continue locally, set `CHECKPOINT` to the **Resumable trainer checkpoint**
path printed by training. Move the first export aside before writing the new
one. The epoch limit is the total, including the two completed epochs.

```bash
mv "$NEXUML_EPISODE_ROOT/policy" "$NEXUML_EPISODE_ROOT/policy-16"
"$PYTHON" -m nexuml train --scenario-file "$TUTORIAL_ROOT/examples/cartpole_imitation.py" \
  --trainer-checkpoint "$CHECKPOINT" -O training.max_epochs=3
```

With 64 training frames and batches of eight, the optimizer advances from
step 16 to 24. Use the new `policy/` for the following commands.

On Ray, create the recording on a path visible to the workers and use the same
absolute `NEXUML_EPISODE_ROOT` when submitting. The worker must be able to write
to that path. Use this in place of the local training command, with the
`RAY_JOBS_URL` set to the HTTPS dashboard URL. The job syncs the workspace
lock into a per-run environment. The offline fit does not load Isaac.
The worker needs Git and access to Arena and AutoData, including submodules.

```bash
env -u RAY_ADDRESS -u RAY_API_SERVER_ADDRESS "$PYTHON" -m nexuml train \
  --scenario-file "$TUTORIAL_ROOT/examples/cartpole_imitation.py" \
  --execution-profile configs/execution/ray.yaml \
  -O "execution.address=${RAY_JOBS_URL:?Set the Ray Jobs dashboard URL}" \
  -O "execution.runtime_env.env_vars.NEXUML_LOGS_ROOT=$NEXUML_LOGS_ROOT" \
  -O 'execution.setup_command=["sh","-ec","python3 scripts/sync_physical_ai.py \"$UV_PROJECT_ENVIRONMENT\""]' \
  -O 'execution.project_files=["pyproject.toml","uv.lock","scripts/sync_physical_ai.py","README.md","LICENSE","src/nexuml","library/pyproject.toml","library/README.md","library/LICENSE","library/src"]'
```

The submission prints a job ID; wait for success before evaluating the policy.
The dataset stays on the shared path. Ray stages source/configuration files,
not the dataset.

## 3. Evaluate the package in a fresh simulator

```bash
"$PYTHON" -m nexuml evaluate "$NEXUML_EPISODE_ROOT/policy" --device cuda:0 \
  -O policy_evaluation.episodes=2
```

Evaluation uses seeds `11000` and `11001` and never uses the recorded test
frames to drive the scene. The returns and horizon counts check execution;
they do not measure learned balance. This package evaluates against the
native CartPole task. For Arena, use a task with the matching observation,
action, and success contract, then follow [Compose a headless Arena task](https://nexufed.github.io/NexuML/how-to/isaac-native-configuration/#compose-a-headless-arena-task).
For a complete scored example, see [SO-101 joint reach](13_so101_arena_policy.md).

Append `--watch 18371` to `evaluate` for a read-only loopback view of
the scored run. These short episodes can finish before you connect.
For a longer unscored session, run playback separately:

```bash
"$PYTHON" -m nexuml play "$NEXUML_EPISODE_ROOT/policy" \
  --scenario-file "$TUTORIAL_ROOT/examples/cartpole_imitation.py" \
  --device cuda:0 --viewer viser --steps 3600 --seed 11000 --real-time
```

Playback reuses loopback port 18371 after evaluation exits. If it is busy,
choose a free `ViserSpec` port in `cartpole_imitation.py` before playback.
Open the address printed by Viser in a WebGL-capable browser.
For remote playback, forward that port over your existing private connection
while the process runs. For headless checkpoint playback, use:

```bash
"$PYTHON" -m nexuml play --trainer-checkpoint "$CHECKPOINT" \
  --scenario-file "$TUTORIAL_ROOT/examples/cartpole_imitation.py" \
  --device cuda:0 --steps 32 --seed 11000
```

Use the step-24 checkpoint path to play the resumed model. `--record` needs
headless single-environment Kit PhysX playback and is unavailable here.

To adapt the example, see [Write a library component](08_write_a_library_component.md).
