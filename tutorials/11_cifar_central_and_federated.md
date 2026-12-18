# Run the same CIFAR-10 learner centrally and with FedAvg

The installed `cifar10-groupnorm-resnet` scenario owns the model, transforms,
Adam optimizer, and loss. A NexuFL study chooses the clients, their sample
views, the step budget, and how to average the returned weights.

Install the [NexuLibrary matched CIFAR scenario](https://github.com/NexuFed/NexuLibrary/tree/b561c505cae1db0d56f1289a5f2cb4875ed65078/configs/cifar)
in both environments and make the official CIFAR files available under the
scenario's `NEXUML_DATA_ROOT`. The scenario declares the fixed train,
validation, and test splits.

## 1. Start with the central recipe

In the locked NexuML workspace environment:

```bash
"$NEXUML_ENV/bin/nexuml" train cifar10-groupnorm-resnet \
  -O training.accelerator=cpu -O training.devices=1 -O training.max_steps=1
```

This checks the ordinary trainer. For a comparison of actual state changes,
use the matched reference's bounded central check, which loads the same initial
tensors and lets you compare the same ordered rows. Adam retains optimizer history in
an uninterrupted central run; the first native FedAvg profile resets it for
each client fit.

## 2. Run two federated rounds

Use the NexuFL server with its native learner environment and
the same NexuLibrary scenario. The server operator approves that installed
scenario by name. Set these variables before starting the Local server:

```bash
export NEXUML_DATA_ROOT=/mnt/data
export NEXUFL_NATIVE_SCENARIOS='["cifar10-groupnorm-resnet"]'
"$NEXUFL_ENV/bin/nexufl" run --file "$NEXUFL_ROOT/configs/nexuml_native_fedavg.py" --watch
```

The study names the scenario and uses its declared data. Two simulated clients
receive ordered views from the 45,000 training rows. The example makes 129
rows available per client and uses batches of 32 for one local epoch per round.
The server weights their contributions by eligible rows and reports the
accepted global model's loss on all 5,000 validation rows.

To compare learners, have the operator approve the matching prepared export
and common initial weights. Change only `Scenario.backend` to `"pytorch"` in
the same study (or change **Local learner** in Studio), then submit it again.
Compare client sample counts, optimizer steps and accepted validation loss.
Repeat the pair with `DistributionRef(id="dirichlet", parameters={"alpha": 0.5,
"seed": 42})` for label-skewed clients. Within each pair, leave the same base,
assignments, budget, seed and held-out data in place.
