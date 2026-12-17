# Run two SO-101 SITE campaigns

Start with an operator-approved `site_study.py` for simulated SO-101 placement,
authenticated CPU coordinator, and enrolled workers on a compatible headless
Isaac runtime. The workers need the installed NexuML scenario and approved
`nexuml-actor-info` and `nexuml-actor-fit` roles. Enroll the
`nexuml-actor-evaluate` role with permission for every task in the held-out
suite.

In the study, use `Federation(client_state="site", ...)` with a
`ContinuationRef(key="placement", expected_version="initial")` for each logical
client. Use the actual namespace key granted by your operator. Submit the study
from its workspace:

```bash
"$NEXUFL_ENV/bin/nexufl" --endpoint "$NEXUFL_ENDPOINT" \
  --token-file "$NEXUFL_TOKEN_FILE" run --file site_study.py --watch
```

Enable `RemoteExecution(record_rounds=True)` in the study. Wait for the queue to
settle and confirm resource release. In Studio, open **Participants → Read
accepted state versions** and note each client's last accepted version.
The SDK can read the same receipts with `results.state_versions(run_id, round_number)`.
Keep the original worker stores, then restart the workers and submit a new
study with the same keys and those exact `expected_version` values. If a
client skipped the final round, use its version from its last participating
round. Choose a new campaign seed for fresh assignments.

The second campaign's first FIT for each client should report the expected
predecessor. Compare the task-suite reports for the accepted shared actors.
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

See the [NexuFL actor study guide](https://docs.nexufed.ai/nexufl/research/model-data/)
for the model and task handoff.
