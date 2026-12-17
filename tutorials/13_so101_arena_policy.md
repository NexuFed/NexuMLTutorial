# SO-101 joint reach: train and score a saved policy

This simulation-only example uses the continuous-goal PPO, SAC and TD3 recipes.
The actor observes five joint positions, five velocities and five explicit
joint goals; it commands five position targets while the gripper stays fixed.
It needs no demonstrations. This is joint reaching, not object manipulation
or permission to operate a physical robot.

The scenario is in the **internal** sibling NexuLibrary checkout, not this
public tutorial repository. Access to it and a supported CUDA/Isaac runtime
are prerequisites. Use NexuML's Python 3.12 Physical AI environment and its
workspace lock; do not make a separate Arena environment. Follow the
[runtime prerequisites](https://nexufed.github.io/NexuML/how-to/isaac-native-configuration/#install-from-the-workspace-lock).
The scenario and report fields below correspond to [NexuML `1293caee`](https://github.com/NexuFed/NexuML/tree/1293caee)
and [NexuLibrary `fb7a20e`](https://github.com/NexuFed/NexuLibrary/tree/fb7a20e).

Set `NEXUML_ROOT` and `NEXULIBRARY` to absolute checkout paths. The sync
prepares the shared environment; install the sibling into that interpreter
afterward. A later sync can remove the sibling installation.

```bash
cd "$NEXUML_ROOT"
python3 scripts/sync_physical_ai.py "$PWD/.venv"
uv pip install --python "$PWD/.venv/bin/python" --no-deps -e "$NEXULIBRARY"
export PATH="$PWD/.venv/bin:$PATH"
cd "$NEXULIBRARY/configs/robotics"
```

## Train and export PPO

Use a fresh run directory for each training seed. This runs 32 PhysX lanes
for 262,144 frames and exports the complete policy to `policy/`.

```bash
seed=17
export NEXUML_SO101_ALGORITHM=ppo NEXUML_SO101_REWARD_SCALE=1
export NEXUML_SO101_RUN="$PWD/reach-ppo-$seed"
export NEXUML_LOGS_ROOT="$NEXUML_SO101_RUN"
mkdir "$NEXUML_SO101_RUN" || exit 1
nexuml train --scenario-file so101/joint_reach/continuous.py -O training.seed="$seed"
policy="$NEXUML_SO101_RUN/policy"
```

To resume an interrupted fit, set `CHECKPOINT` to its trainer `.ckpt` and
keep the target cumulative. Export to a fresh path, not over the original:

```bash
nexuml train --trainer-checkpoint "$CHECKPOINT" -O training.total_frames=262144 \
  -O "exports=[{\"output\":\"$NEXUML_SO101_RUN/resumed-policy\"}]"
policy="$NEXUML_SO101_RUN/resumed-policy"
```

## Alternative learners with replay

Choose SAC or TD3 in Bash. Both scale the training penalty by 3,000 and
use a 256-frame rollout batch. The position tolerance and hold duration
in Arena stay fixed. Only TD3 overrides the target policy noise.

```bash
algo=sac  # or td3
seed=17
export NEXUML_SO101_ALGORITHM="$algo" NEXUML_SO101_REWARD_SCALE=3000
export NEXUML_SO101_RUN="$PWD/reach-$algo-$seed"
export NEXUML_LOGS_ROOT="$NEXUML_SO101_RUN"
mkdir "$NEXUML_SO101_RUN" || exit 1
options=()
if [ "$algo" = td3 ]; then options=(-O training.algorithm.policy_noise=0.05); fi
nexuml train --scenario-file so101/joint_reach/continuous.py \
  -O training.seed="$seed" "${options[@]}"
```

Set `CHECKPOINT` to the trainer checkpoint printed **by this run**.
The [SAC and TD3 references](https://github.com/NexuFed/NexuLibrary/blob/fb7a20e/reports/robotics/so101/curriculum-controls.md#independent-continuous-joint-td3)
continue from 262,144 to 524,288 cumulative frames. Resume restores
replay and optimizer state. Isaac starts a fresh simulator.

```bash
export NEXUML_LOGS_ROOT="$NEXUML_SO101_RUN/continued"
policy="$NEXUML_LOGS_ROOT/policy"
nexuml train --trainer-checkpoint "${CHECKPOINT:?Set the trainer checkpoint path}" \
  -O training.total_frames=524288 -O "exports=[{\"output\":\"$policy\"}]"
```

## Independent Arena evaluation

In a separate process, score the saved package, not the live learner.
Validation uses 50 distinct goals, seeds 9000–9049; `legacy` checks the
three original goals. Use the same `policy` directory for both suites.

```bash
for suite in validation legacy; do
  NEXUML_SO101_SUITE="$suite" nexuml evaluate "$policy" \
    --scenario-file so101/joint_reach/evaluation.py --device cuda:0 || exit 1
done
```

For qualification, repeat training with seeds 17, 42 and 73 in separate
directories. After selection on validation, evaluate each saved policy in
fresh processes with `benchmark`, `confirmation`, `control` and `shoulder`
in place of `validation`; do not select on these reserved suites. Benchmark
uses 11500–11549, confirmation 11600–11649, and paired control/shoulder
11700–11749. Shoulder changes the initial pan by ±0.02 rad, not the goals.
Success requires all five joint errors ≤0.05 rad for 0.25 s within four
seconds. For each training seed the [D9 criteria](https://github.com/NexuFed/NexuML/blob/1293caee/openspec/changes/add-episodic-physical-ai-learning-workflows/design.md#d9-what-counts-as-a-working-scenario)
require at least 95% nominal (48/50) and 90% perturbed (45/50) success,
plus all three legacy goals. Keep the scores for each suite separate.

## Match the score to the export

The local MLflow database is `$NEXUML_LOGS_ROOT/.experiments/robotics.db`.
List the evaluation artifacts and set `REPORT` to one of the returned
`evaluation-episodes.json` paths. Keep the adjacent `evaluation/` tree
when copying the report. It contains Arena's native records.

```bash
find "$NEXUML_LOGS_ROOT/.experiments/mlflow_artifacts" -name evaluation-episodes.json
```

Check the package and both weight files before comparing scores. The
printed revision distinguishes `2-validation` from `1` (legacy). The
example reads the logged metrics without starting Isaac.

```bash
python - "$policy" "${REPORT:?Select one evaluation report}" <<'PY'
import hashlib
import json
import sys
from pathlib import Path

policy, report = map(Path, sys.argv[1:])
result = json.loads(report.read_bytes())
files = {"pipeline.package": result["source_package_sha256"],
         **result["source_policy_files_sha256"]}
for name in ("pipeline.package", "state_dict.pt", "action_adapter_state.pt"):
    with (policy / name).open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != files[name]:
            raise SystemExit(f"Report and export disagree on {name}")
metrics = result["metrics"]
print(result["suite"], result["suite_revision"], result["source_training_frames"], "frames")
print(int(metrics["eval/rl/task_successes"]), "/", result["completed_episodes"])
print("95% Wilson interval", metrics["eval/rl/success_wilson95_low"],
      metrics["eval/rl/success_wilson95_high"])
for goal, row in result["conditions"].items():
    if row["successes"] < row["episodes"]:
        print("Inspect", goal, row["seed"], report.parent / row["native_episodes"])
PY
```

## Separate development playback

Headless playback uses the packaged continuous-goal environment. The
Viser command switches to the three poses in the supplied scenario.
Both use development seed 166 and are separate from Arena scoring.

```bash
nexuml play "$policy" --viewer headless --steps 32 --seed 166 --device cuda:0
nexuml play "$policy" --scenario-file so101/joint_reach/evaluation.py \
  --viewer viser --steps 120 --seed 166 --device cuda:0
```

The [source recipe](https://github.com/NexuFed/NexuLibrary/blob/6136a24/configs/robotics/README.md#so-101)
and [recorded PPO results and artifact digests](https://github.com/NexuFed/NexuLibrary/blob/6136a24/reports/robotics/so101/curriculum-controls.md#independent-continuous-joint-ppo)
describe prior runs. Their scores are evidence for those artifacts, not
guarantees for a new run or proof of physical-robot readiness.
