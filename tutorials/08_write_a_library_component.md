# Write a reusable observation encoder

`library/layers/feature/observation_encoder.py` defines one component. The
`width` field is its only setting. `build(context)` infers how many inputs it
needs from the task. The runtime class applies a linear layer and `tanh`.

In `library/config/scenario/observation_encoder.py`, CartPole uses the encoder
at width `8` before its categorical head. Pendulum uses the same component
at width `16` before its continuous head. The scenario wires the TensorDict
keys; the component does not choose a task or learner.

With the project's public reinforcement dependencies and this tutorial library
installed, run:

```bash
nexuml train tutorial-cartpole-encoder
nexuml train tutorial-pendulum-encoder
```

Change one width in the scenario file and rerun. The encoder's
`encoded_observation` output has the new width without an edit to the
component, task, or policy action space. The library's existing
`nexuml.libraries` entry point discovers the layer and scenarios. No separate
entry point or dependency lock is needed for each component.

If a plain PyTorch module already knows its input size and just transforms one
tensor, use `nn_module(...)` instead. Use a typed layer definition when the
component needs NexuML's build context, as this encoder does.
