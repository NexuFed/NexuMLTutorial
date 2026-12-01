# Train and watch CartPole locally or on Ray

From a NexuML checkout that includes these recipes, use `uv` with Python 3.12
on Linux x86-64. Start with Gymnasium, or swap the recipe, extra, and GPU
count together to use a different backend.

| Recipe | Extra | Native environment | Learner GPUs |
|---|---|---|---:|
| [`cartpole-ppo`](https://github.com/NexuFed/NexuML/blob/main/library/src/nexuml_library/scenarios/reinforcement/gymnasium.py) | `reinforcement` | Gymnasium `CartPole-v1` | 0 |
| [`mujoco-cartpole-ppo`](https://github.com/NexuFed/NexuML/blob/main/library/src/nexuml_library/scenarios/reinforcement/simulation.py) | `mujoco` | MuJoCo `InvertedPendulum-v5` | 0 |
| [`isaac-cartpole-ppo`](https://github.com/NexuFed/NexuML/blob/main/library/src/nexuml_library/scenarios/reinforcement/isaaclab.py) | `isaac` | Isaac Lab `Isaac-Cartpole` | 1 |

These are different tasks, not interchangeable checkpoints. Classic CartPole
chooses left or right; the native MuJoCo and Isaac tasks accept continuous input.
The clean install below is for Gymnasium or MuJoCo. For Isaac, use an already
prepared [Isaac runtime](https://nexufed.github.io/NexuML/how-to/isaac-native-configuration/)
locally and the [Isaac launch profile](https://nexufed.github.io/NexuML/how-to/isaac-cartpole/)
on Ray.

## 1. Train locally

```bash
RECIPE=cartpole-ppo
EXTRA=reinforcement
GPUS=0
export UV_PROJECT_ENVIRONMENT="$PWD/.venv"
unset VIRTUAL_ENV
uv sync --locked --python 3.12 --extra library --extra ray --extra "$EXTRA" --extra spectator
uv run --no-sync nexuml train "$RECIPE" \
  -O training.total_frames=512 -O training.frames_per_batch=64 \
  -O training.algorithm.minibatch_size=32
```

Look for `Physical training frames`, `Optimizer steps`, and the trainer
checkpoint path. This short run checks the workflow, not learned balance.

## 2. Watch the same task

```bash
uv run --no-sync nexuml train "$RECIPE" --watch 8081
```

When `Viser host:` appears, open <http://127.0.0.1:8081>. The view follows one
environment that is collecting the run's samples. Closing the tab does not stop
training. Leaving out `--watch` keeps the run headless. MuJoCo RGB viewing on a
headless Linux GPU host needs a working EGL runtime; select it with `MUJOCO_GL=egl`.

## 3. Submit the same recipe to Ray

Use the address of an existing Ray Jobs dashboard. Workers need `uv`, a matching
Ray version, and any native graphics libraries or GPU required by the extra you
chose. No NexuLibrary checkout, private image or particular VPN is needed.

```bash
export RAY_API_SERVER_ADDRESS=https://your-ray-jobs.example.org
uv run --no-sync nexuml train "$RECIPE" --watch 8081 \
  --execution-profile configs/execution/ray.yaml \
  -O "execution.entrypoint_num_gpus=$GPUS" \
  -O "execution.setup_command=[\"uv\",\"sync\",\"--locked\",\"--python\",\"3.12\",\"--extra\",\"library\",\"--extra\",\"ray\",\"--extra\",\"$EXTRA\",\"--extra\",\"spectator\"]"
```

For MuJoCo on a headless EGL worker, append
`-O execution.runtime_env.env_vars.MUJOCO_GL=egl`.

Use `uv run --no-sync ray job logs <submission-id>` to find `Viser host:` and
`uv run --no-sync ray job status <submission-id>` to check completion. If your
site offers SSH access to the named worker, run
`ssh -N -L 8081:127.0.0.1:8081 <worker>` and open
<http://127.0.0.1:8081>. Forward to the collecting worker, not merely the
dashboard host. For a headless job, leave out `--watch`.

Next: [Write a reusable observation encoder](08_write_a_library_component.md).
Install the tutorial library once; the exercise changes a single reusable
component's width in two scenarios, without editing the trainer or the tasks.
