"""Use the same library encoder in two different experiments."""

from nexuml.core.discovery import scenario
from nexuml.core.types import LayerSpec, PipelineSpec, ScenarioSpec
from nexuml_library.reinforcement.policies import (
    continuous_policy_mlp,
    discrete_policy_mlp,
)
from nexuml_library.scenarios.reinforcement.gymnasium import cartpole_ppo, pendulum_ppo

from ...layers.feature.observation_encoder import ObservationEncoder


def _encode(width: int, policy: PipelineSpec) -> PipelineSpec:
    return PipelineSpec(
        stages={
            "encode": [
                LayerSpec(
                    component=ObservationEncoder(width=width),
                    keys_in=["observation"],
                    keys_out=["encoded_observation"],
                )
            ],
            **policy.stages,
        }
    )


@scenario("tutorial-cartpole-encoder")
def cartpole_encoder() -> ScenarioSpec:
    """Keep the upstream CartPole task and use an eight-feature encoder."""
    spec = cartpole_ppo(total_frames=512, frames_per_batch=256)
    spec.name = "tutorial-cartpole-encoder"
    spec.pipeline = _encode(
        8, discrete_policy_mlp(observation_keys=("encoded_observation",))
    )
    return spec


@scenario("tutorial-pendulum-encoder")
def pendulum_encoder() -> ScenarioSpec:
    """Reuse the encoder at a different width with continuous controls."""
    spec = pendulum_ppo(total_frames=512, frames_per_batch=256)
    spec.name = "tutorial-pendulum-encoder"
    spec.pipeline = _encode(
        16, continuous_policy_mlp(observation_keys=("encoded_observation",))
    )
    return spec
