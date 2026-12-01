import pytest
import torch
from pydantic import ValidationError
from tensordict import TensorDict

from nexuml.core.compiler import compile
from nexuml.core.config import ResolvedConfig
from nexuml.core.scenario_registry import get_scenario_registry

from library.layers.feature.observation_encoder import ObservationEncoder


@pytest.mark.parametrize(
    "name,input_width,width",
    [("tutorial-cartpole-encoder", 4, 8), ("tutorial-pendulum-encoder", 3, 16)],
)
def test_encoder_survives_scenario_round_trip(name, input_width, width):
    recipe = get_scenario_registry().get(name)()
    text = ResolvedConfig.from_scenario(recipe).to_yaml()
    restored = ResolvedConfig.from_yaml(text)
    assert restored.to_scenario() == recipe
    observation = TensorDict(
        {"observation": torch.zeros(2, input_width)}, batch_size=[2]
    )
    output, _ = compile(restored.to_scenario())(observation)
    assert output["encoded_observation"].shape == (2, width)


def test_encoder_requires_positive_width():
    with pytest.raises(ValidationError, match="greater than 0"):
        ObservationEncoder(width=0)
