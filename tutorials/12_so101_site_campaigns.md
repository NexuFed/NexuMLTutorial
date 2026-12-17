# Run two SO-101 SITE campaigns

Start with an authenticated CPU coordinator and enrolled workers on a
compatible headless Isaac runtime. Workers need access to the approved
NexuLibrary package that supplies `isaac-so101-placement-ppo-20-lane`,
and approved `nexuml-actor-info` and `nexuml-actor-fit` roles. Enroll the
`nexuml-actor-evaluate` role with permission for every task in the held-out
suite. No demonstration dataset is required.

Copy `configs/nexuml_so101_site.py` and `configs/nexuml_so101_ppo.py` from the
NexuFL checkout into your workspace. Follow the
[actor study guide](https://docs.nexufed.ai/nexufl/research/model-data/#continue-an-approved-site-campaign)
to put the approved model, profile and namespace references in `site-study.json`.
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
