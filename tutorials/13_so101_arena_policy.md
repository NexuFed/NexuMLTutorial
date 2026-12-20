# SO-101 joint reach: train, watch and score a saved policy

This simulation-only exercise trains a five-joint arm to hold randomly
sampled targets. The actor sees joint positions, velocities and the target.
No demonstrations are required.

The recipes are in the private sibling NexuLibrary checkout. For a first
local run, follow the [workstation walkthrough](https://github.com/NexuFed/NexuLibrary/blob/cleanup/nex-212-library-configs/configs/robotics/WORKSTATION.md).
Use the [shared locked setup](https://github.com/NexuFed/NexuLibrary/blob/cleanup/nex-212-library-configs/configs/robotics/EXPERIMENTS.md#set-up-once)
in the same shell for this exercise. Remote workers use the
[private forwarding instructions](https://github.com/NexuFed/NexuLibrary/blob/cleanup/nex-212-library-configs/configs/robotics/README.md#remote-viewing-and-results).
Without private access, follow the [standalone RGB CartPole example](10_episodic_cartpole.md).

For manipulation instead of joint reach, start with the
[SO-101 object push walkthrough](https://github.com/NexuFed/NexuLibrary/blob/cleanup/nex-212-library-configs/configs/robotics/EXPERIMENTS.md#so-101-object-push).
It uses the same runtime and CLI, with a manipulation scene and a recording
step for camera ACT.

## What to check

Train a bounded PPO smoke, then extend the named run. `R` and `RUNS` come
from the shared setup:

```bash
RUN="$(mktemp -d "$RUNS/so101-reach.XXXXXX")/fit"
TASK="$R/so101/joint_reach"

nexuml train --scenario-file "$TASK/continuous.py" --run-dir "$RUN" \
  -O training.total_frames=1024
nexuml train --resume "$RUN" -O training.total_frames=2048
```

Set `POLICY` to the package directory printed by the fit you want to inspect.
Resume preserves the first package at `$RUN/policy`. Play the chosen package
in the continuous-goal environment, then score it on three independent Arena
development starts:

```bash
nexuml play "$POLICY" --viewer viser --real-time --device cuda:0 --seed 91 --episodes 3
nexuml evaluate "$POLICY" --scenario-file "$TASK/evaluation.py" \
  --param suite=development --run-dir "$RUN" --device cuda:0
```

Check the reported episode count and measured successes. These budgets check
the software lifecycle; refer to D9 for learned qualification.

For SAC or TD3, use the same recipe with `--param algorithm=sac` or
`--param algorithm=td3`, plus `--param reward_scale=3000`. The
[reference settings](https://github.com/NexuFed/NexuLibrary/blob/cleanup/nex-212-library-configs/configs/robotics/README.md#successful-training-references)
give the full training budget and TD3 target noise. Use the same Arena
scenario. Previous runs and policy identities are in the
[continuous joint results](https://github.com/NexuFed/NexuLibrary/blob/29310e2c/reports/robotics/so101/curriculum-controls.md#independent-continuous-joint-ppo).

## Match the score to the export

The CLI prints the MLflow evaluation run ID. Use `$RUN/.experiments/robotics.db`
or the site's configured tracking URI. Download
`evaluation-episodes.json` and the `evaluation/` artifact directory using the
commands in the quickstart.

```bash
sha256sum "$POLICY/pipeline.package"
jq '{suite, suite_revision, source_package_sha256, completed_episodes,
     successes: .metrics["eval/rl/task_successes"]}' "$REPORT"
```

Set `POLICY` to the package path from the receipt, and `REPORT` to the
downloaded `evaluation-episodes.json`. Its package digest
must match the export digest. The condition map points to native episode
records, including the actual start, target, final error and failure trace
when available. Use those records to inspect a scored failure.

The three `development` goals check the workflow. Choose `--param suite=validation`
for 50 distinct goals, or `--param suite=legacy` for the three original
poses. [D9](https://github.com/NexuFed/NexuML/blob/rg/clean_robotics/openspec/changes/add-episodic-physical-ai-learning-workflows/design.md#d9-what-counts-as-a-working-scenario)
defines the separate reserved suites, seeds, robustness checks and success
floors for learned qualification.
