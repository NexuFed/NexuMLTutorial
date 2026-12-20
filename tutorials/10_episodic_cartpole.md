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
mkdir -p "$PWD/runs"
RUN=$(mktemp -d "$PWD/runs/cartpole.XXXXXX")
export NEXUML_LOGS_ROOT="$RUN/logs"
uv run --no-project --python 3.12 scripts/sync_physical_ai.py "$PWD/.venv"
export PYTHON="$PWD/.venv/bin/python"
RECIPE="$TUTORIAL_ROOT/examples/cartpole_imitation.py"
RECIPE_ARGS=(--scenario-file "$RECIPE" --param "run_root=$RUN")
```

## 1. Collect and convert

```bash
"$PYTHON" "$TUTORIAL_ROOT/examples/cartpole_episodes.py" collect "$RUN"
"$PYTHON" "$TUTORIAL_ROOT/examples/cartpole_episodes.py" convert "$RUN"
```

The recorder saves RGB and state just before each command. The converter reads
`native/dataset.hdf5` and writes `lerobot/` and `lerobot_lance/`. It assigns the
first four episodes to training and the last two to test. Both outputs retain
the episode IDs, timestamps and split metadata.

Inspect two-step action windows without editing either dataset:

```bash
"$PYTHON" - "$RUN" <<'PY'
import sys
from pathlib import Path
from nexuml_library.data.lerobot import LeRobotDataSource

for name in ("lerobot", "lerobot_lance"):
    source = LeRobotDataSource(
        root=str(Path(sys.argv[1]) / name),
        repo_id="local/recording",
        split_episodes={"train": (0, 1, 2, 3)},
        delta_timestamps={"action": (0.0, 1 / 60)},
    )
    train = source.build()
    last = train.meta.index[train.meta["episode_index"] == 0][-1]
    _, targets = train[last]
    print(name, len(train), targets["action"].shape, targets["action_is_pad"].tolist())
PY
```

At the last frame of an episode the next action is padded. Its mask is `True`;
an action-chunk learner should exclude that value from the loss.
Reading Lance RGB uses TorchCodec and needs shared FFmpeg libraries and the
CUDA NPP runtime matching the installed wheel. The standard export uses PyAV.
On Linux without system FFmpeg, run the snippet above from the NexuML root
with `bash scripts/physical_ai_video.sh "$PWD/.venv" - "$RUN"` in place of
`"$PYTHON" - "$RUN"` to use the locked PyAV wheel's libraries.

## 2. Fit and export

```bash
"$PYTHON" -m nexuml train "${RECIPE_ARGS[@]}"
POLICY="$RUN/policy"
```

This example uses single-frame RGB and state from the standard LeRobot export to predict a
bounded scalar command. Look for optimizer steps, a test-set action MSE, and
the `policy/` output. The inference package is separate from the trainer
checkpoint.

To continue locally, set `CHECKPOINT` to the **Resumable trainer checkpoint**
path printed by training. Use a new export directory. The epoch limit is the
total, including the two completed epochs.

```bash
"$PYTHON" -m nexuml train "${RECIPE_ARGS[@]}" \
  --trainer-checkpoint "$CHECKPOINT" -O training.max_epochs=3 \
  -O "exports=[{\"output\":\"$RUN/resumed-policy\"}]"
POLICY="$RUN/resumed-policy"
```

With four full 16-frame training episodes and batches of eight, the optimizer
advances from step 16 to 24. Early terminations can shorten episodes. Use
`resumed-policy/` for the following commands.

On Ray, set `RUN` to an absolute path visible and writable to the workers
before recording. Use this in place of the local training command, with the
`RAY_JOBS_URL` set to the HTTPS dashboard URL. The job syncs the workspace
lock into a per-run environment. The offline fit does not load Isaac.
The worker needs Git and access to Arena and AutoData, including submodules.

```bash
env -u RAY_ADDRESS -u RAY_API_SERVER_ADDRESS "$PYTHON" -m nexuml train \
  "${RECIPE_ARGS[@]}" \
  --execution-profile configs/execution/ray.yaml \
  -O "execution.address=${RAY_JOBS_URL:?Set the Ray Jobs dashboard URL}" \
  -O "execution.runtime_env.env_vars.NEXUML_LOGS_ROOT=$NEXUML_LOGS_ROOT" \
  -O 'execution.setup_command=["sh","-ec","python3 scripts/sync_physical_ai.py \"$UV_PROJECT_ENVIRONMENT\""]' \
  -O 'execution.project_files=["pyproject.toml","uv.lock","scripts/sync_physical_ai.py","README.md","LICENSE","src/nexuml","library/pyproject.toml","library/README.md","library/LICENSE","library/src"]'
POLICY="$RUN/policy"
```

The submission prints a job ID; wait for success before evaluating the policy.
The dataset stays on the shared path. Ray stages source/configuration files,
not the dataset.

## 3. Evaluate the package in a fresh simulator

```bash
"$PYTHON" -m nexuml evaluate "$POLICY" --device cuda:0 \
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
"$PYTHON" -m nexuml play "$POLICY" "${RECIPE_ARGS[@]}" \
  --device cuda:0 --viewer viser --steps 3600 --seed 11000 --real-time
```

Playback reuses loopback port 18371 after evaluation exits. If it is busy,
choose a free `ViserSpec` port in the recipe before playback.
Open the address printed by Viser in a WebGL-capable browser.
For remote playback, forward that port over your existing private connection
while the process runs. For headless checkpoint playback, use:

```bash
"$PYTHON" -m nexuml play --trainer-checkpoint "$CHECKPOINT" \
  "${RECIPE_ARGS[@]}" \
  --device cuda:0 --steps 32 --seed 11000
```

Use the resumed run's printed checkpoint path to play its model. `--record` needs
headless single-environment Kit PhysX playback and is unavailable here.

To adapt the example, see [Write a library component](08_write_a_library_component.md).
