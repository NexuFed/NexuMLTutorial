# Run the same CIFAR-10 learner centrally and with FedAvg

The installed `cifar10-groupnorm-resnet` scenario owns the model, transforms,
Adam optimizer, and loss. A NexuFL study chooses the clients, their sample
views, the step budget, and how to average the returned weights.

Use the [NexuLibrary matched CIFAR reference](https://github.com/NexuFed/NexuLibrary/tree/7e24b4529399000bff3756e27dd4b9ce08d3375d/configs/cifar)
to prepare the official train, validation, and test splits and the numeric
initial weights. Set `NEXUML_DATA_ROOT` to the same parent data directory in
both environments.

## 1. Start with the central recipe

In the locked NexuML workspace environment used for reference preparation:

```bash
"$NEXUML_ENV/bin/nexuml" train cifar10-groupnorm-resnet \
  -O training.accelerator=cpu -O training.devices=1 -O training.max_steps=1
```

This checks the ordinary trainer. For a comparison of actual state changes,
use the reference's bounded central check, which loads the same initial tensors
and lets you compare the same ordered rows. Adam retains optimizer history in
an uninterrupted central run; the first native FedAvg profile resets it for
each client fit.

## 2. Run one federated round

Use the approved installed NexuFL server, the native learner revision from the
NexuFL client lock, and the same NexuLibrary scenario. The NexuFL checkout must
include `scripts/prepare_native_cifar_study.py`. Set `CIFAR_REFERENCE` to the
prepared directory and `CIFAR_WORKSPACE` to a new directory.

```bash
"$NEXUFL_ENV/bin/python" "$NEXUFL_ROOT/scripts/prepare_native_cifar_study.py" \
  --reference "$CIFAR_REFERENCE" --workspace "$CIFAR_WORKSPACE"

cd "$CIFAR_WORKSPACE"
"$NEXUFL_ENV/bin/nexufl" run --file .nexufl/native-cifar.yaml --watch
```

Two simulated clients each get 32 ordered training rows and one optimizer
step. The server weights their contributions by the visible rows and evaluates
the accepted global model on the 5,000 validation rows. Look for one committed
round and the recorded validation loss and accuracy. This small CPU run
checks the workflow; it does not measure trained CIFAR accuracy.
