# SO-101 joint reach: train and score a saved policy

This simulation-only example uses the qualified continuous-goal PPO recipe.
The actor observes five joint positions, five velocities and five explicit
joint goals; it commands five position targets while the gripper stays fixed.
It needs no demonstrations. This is joint reaching, not object manipulation
or permission to operate a physical robot.

The scenario is in the **internal** sibling NexuLibrary checkout, not this
public tutorial repository. Access to it and a supported CUDA/Isaac runtime
are prerequisites. Use NexuML's Python 3.12 Physical AI environment and its
workspace lock; do not make a separate Arena environment. Follow the
[runtime prerequisites](https://nexufed.github.io/NexuML/how-to/isaac-native-configuration/#install-from-the-workspace-lock).
The reference revisions are [NexuML `a7cc53f7`](https://github.com/NexuFed/NexuML/tree/a7cc53f7)
and [NexuLibrary `6136a24`](https://github.com/NexuFed/NexuLibrary/tree/6136a24).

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

## Train and export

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
```

## Independent Arena evaluation

In a separate process, score the saved package, not the live learner.
Validation uses 50 distinct goals, seeds 9000–9049; `legacy` checks the
three original goals. Set `policy` to the resumed export if used.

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
seconds. The [D9 criteria](https://github.com/NexuFed/NexuML/blob/a7cc53f7/openspec/changes/add-episodic-physical-ai-learning-workflows/design.md#d9-what-counts-as-a-working-scenario)
require 95% nominal and 90% perturbed success per training seed, plus all
three legacy goals.

The scenario defaults to local MLflow at `.experiments/robotics.db`.
Read the evaluation run's `artifacts/evaluation-episodes.json` and its
linked per-condition `episodes.jsonl`; retain the package and report
identities alongside the results. A training completion or short replay
is not an Arena score.

## Separate development playback

This uses the scenario's three training poses and development seed 166.
It is for inspection, not qualification:

```bash
nexuml play "$policy" --scenario-file so101/joint_reach/evaluation.py \
  --viewer viser --steps 120 --seed 166 --device cuda:0
```

The [source recipe](https://github.com/NexuFed/NexuLibrary/blob/6136a24/configs/robotics/README.md#so-101)
and [recorded PPO results and artifact digests](https://github.com/NexuFed/NexuLibrary/blob/6136a24/reports/robotics/so101/curriculum-controls.md#independent-continuous-joint-ppo)
describe prior runs. Their scores are evidence for those artifacts, not
guarantees for a new run or proof of physical-robot readiness.
