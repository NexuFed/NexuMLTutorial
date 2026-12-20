# Run two SO-101 SITE campaigns

Start with an authenticated CPU coordinator and enrolled workers on a
compatible headless Isaac runtime. Workers need access to the approved
NexuLibrary package that supplies `isaac-so101-placement-ppo-20-lane`,
and approved `nexuml-actor-info` and `nexuml-actor-fit` roles. Enroll the
`nexuml-actor-evaluate` role with permission for every task in the held-out
suite. No demonstration dataset is required.

Copy `configs/nexuml_so101_site.py` and `configs/nexuml_so101_ppo.py` from the
NexuFL checkout into your workspace. Follow the
[actor study guide at the verified NexuFL revision](https://github.com/NexuFed/NexuFL/blob/c4993723d90f464ed2de3fe7c4d148f4b4620006/docs/src/content/docs/research/model-data.mdx#queue-a-simulated-actor-study)
to put the approved model, profile and namespace references in `site-study.json`.
On a worker configured for continuation, `nexufl-client --prepare-site`
emits the acquisition program in `info.pb` alongside `fit.pb`. Use those
manifests for the coordinator approval; keep `site.json` on the worker.
Use `expected_version: "initial"` for each fresh namespace. Submit from that
workspace:

```bash
"$NEXUFL_ENV/bin/nexufl" --endpoint "$NEXUFL_ENDPOINT" \
  --token-file "$NEXUFL_TOKEN_FILE" run --file nexuml_so101_site.py --watch
```

The example records each round. Wait for the queue to settle and confirm
resource release. In Studio, open **Participants → Read
accepted state versions** and note each client's last accepted version.
The SDK can read the same receipts with `results.state_versions(run_id, round_number)`.
Keep the original worker stores, then restart the workers and update
`site-study.json` with those exact `expected_version` values and a fresh `seed`.
If a client skipped the final round, use its version from its last
participating round. Submit the same study file again.

Verify that each client's first accepted round in the second campaign
lists the predecessor you supplied. Compare the task-suite reports for
the accepted shared actors.
If the approved tracking profile records client runs, use **Participants →
Read client metrics** to inspect assigned and collected transitions for an
exact client, task and round. A skipped round has no task counts.
In NexuFL Studio, open the completed run and use **Artifacts → Read recorded
artifacts → Inspect evaluation lineage** to check each report's candidate,
training parent, and held-out task set. This view does not select a policy
for deployment.
The numerical checkpoints stay on the workers. A missing checkpoint or
unknown acceptance prevents continuation; use a different approved key only
to start fresh.

This simulator example verifies run and restart behavior. The four recorded
reports each had zero successes in six attempts; the example does not
qualify a learned policy for deployment.

## Collect fresh rollouts across three clients

The [mixed PPO study](https://github.com/NexuFed/NexuFL/blob/e3d223e56c2377ca661e9da4a294411cd0d0621e/configs/nexuml_so101_ppo_mixed.py)
rotates the primary goal across clients `a`, `b`, and `c`. Follow the
[operator setup and run instructions](https://github.com/NexuFed/NexuFL/blob/e3d223e56c2377ca661e9da4a294411cd0d0621e/docs/src/content/docs/research/model-data.mdx#queue-a-simulated-actor-study)
for the approved actor and task grants. The Local example runs three logical
clients on one Isaac GPU. Check the two accepted rounds for 2,560 fresh
transitions per client per round and the held-out report for each accepted
actor.

## Fit a shared subset from private recordings

Use the [connected SO-101 push example](https://github.com/NexuFed/NexuFL/blob/e3d223e56c2377ca661e9da4a294411cd0d0621e/docs/src/content/docs/research/studies.mdx#run-the-connected-so-101-push-example)
to train from recorded demonstrations instead of collecting PPO rollouts.
Copy `configs/nexuml_so101_episodes.py` and `configs/nexuml_so101_ppo.py`
from NexuFL. Ask the coordinator operator for `episode-study.json` with the
approved push BC base, operational profile and shared parameter names.
Enroll workers `a` and `b` with disjoint push training views. Give `b` the
held-out simulator evaluation grant for push, pick/place and stack.

```bash
"$NEXUFL_ENV/bin/nexufl" --endpoint "$NEXUFL_ENDPOINT" \
  --token-file "$NEXUFL_TOKEN_FILE" run --file nexuml_so101_episodes.py --watch
```

In Studio, check the assigned and consumed windows for each worker. The
study requests 16 distinct draws per worker and caps each fit at two
optimizer steps. After round two, inspect evaluation lineage for the
accepted shared subset and `b`'s accepted local endpoint. Both use the same
suite but have distinct candidate identities. The coordinator receives
the selected tensors and permitted reports; the recordings stay on their
workers.

The verified run committed two rounds and released resources. Both
endpoints scored zero successes in three attempts. Only push
demonstrations were used, so this run verifies the workflow and leaves
multitask transfer unqualified.

The [offline study guide](https://github.com/NexuFed/NexuFL/blob/c4993723d90f464ed2de3fe7c4d148f4b4620006/docs/src/content/docs/research/studies.mdx#fit-a-subset-on-offline-demonstrations)
also describes opt-in private episode continuation. An installed CPU ACT
reference resumed from its settled SITE version after worker restart.
Optimizer state and private parameters stayed on the worker.
