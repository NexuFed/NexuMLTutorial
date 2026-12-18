# SO-101 joint reach: train, watch and score a saved policy

This simulation-only exercise trains a five-joint arm to hold randomly
sampled targets. The actor sees joint positions, velocities and the target.
No demonstrations are required.

The recipes are in the private sibling NexuLibrary checkout. For a first
local run, follow the [workstation walkthrough](https://github.com/NexuFed/NexuLibrary/blob/cleanup/nex-212-library-configs/configs/robotics/WORKSTATION.md).
For the checkpoint exercise below and for remote workers, use the
[robotics quickstart and workflow matrix](https://github.com/NexuFed/NexuLibrary/blob/cleanup/nex-212-library-configs/configs/robotics/README.md).
Without private access, follow the [standalone RGB CartPole example](10_episodic_cartpole.md).

## What to check

1. Run the checked-in `so101/joint_reach/continuous.py` to 32,768
   cumulative frames.
   Record the checkpoint path and optimizer step count. Resume to 262,144
   frames and export to a fresh `policy` directory. Resume restores
   training state; a policy export contains what inference needs.
2. Play the exported package with Viser and `--real-time` at development
   seed 91. Keep the continuous-goal playback environment from training.
   Watch several complete resets, then stop playback. If the worker is
   remote, forward the port from that pod through your private API access.
3. Use a separate `nexuml evaluate` invocation on the same package and
   the checked-in `so101/joint_reach/evaluation.py`. It selects the three
   Arena development starts. Check the episode count and measured
   successes. Add `--watch 8081` to repeat the same score read-only.
   Playback and scoring use separate processes and starts.

For SAC or TD3, use the same recipe with the explicit Python choices
`algorithm="sac"` or `"td3"` and `reward_scale=3000`. The
[reference settings](https://github.com/NexuFed/NexuLibrary/blob/cleanup/nex-212-library-configs/configs/robotics/README.md#successful-training-references)
give the full training budget and TD3 target noise. Use the same Arena
scenario. Previous runs and policy identities are in the
[continuous joint results](https://github.com/NexuFed/NexuLibrary/blob/29310e2c/reports/robotics/so101/curriculum-controls.md#independent-continuous-joint-ppo).

## Match the score to the export

The CLI prints the MLflow evaluation run ID. Use the default database
under `NEXUML_LOGS_ROOT` or the site's configured tracking URI. Download
`evaluation-episodes.json` and the `evaluation/` artifact directory using the
commands in the quickstart.

```bash
sha256sum "$RUN/policy/pipeline.package"
jq '{suite, suite_revision, source_package_sha256, completed_episodes,
     successes: .metrics["eval/rl/task_successes"]}' "$REPORT"
```

Set `REPORT` to the downloaded `evaluation-episodes.json`. Its package digest
must match the export digest. The condition map points to native episode
records, including the actual start, target, final error and failure trace
when available. Use those records to inspect a scored failure.

The three `development` goals check the workflow. Choose `validation` in the
Python scenario for 50 distinct goals, or `legacy` for the three original
poses. [D9](https://github.com/NexuFed/NexuML/blob/rg/clean_robotics/openspec/changes/add-episodic-physical-ai-learning-workflows/design.md#d9-what-counts-as-a-working-scenario)
defines the separate reserved suites, seeds, robustness checks and success
floors for learned qualification.
