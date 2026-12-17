"""Learn a bounded action from recorded RGB and proprioception."""

from pathlib import Path

from torch import nn

from nexuml.core.torch_adapter import nn_module
from nexuml.core.types import (
    DataSpec,
    DatasetSpec,
    ExportSpec,
    LayerSpec,
    PipelineSpec,
    PolicyEvaluationSpec,
    PolicySpec,
    TrainingSpec,
)
from nexuml_library.action_adapters.adapters import DirectActionAdapter
from nexuml_library.data.lerobot import LeRobotDataSource
from nexuml_library.environments.isaaclab_config import ViserSpec
from nexuml_library.layers.loss.regression_loss import RegressionLoss
from nexuml_library.reinforcement.policies import PolicyHead
from nexuml_library.scenarios.reinforcement.isaaclab_sensors import isaac_rgb_cartpole_ppo
from nexuml_library.scenarios.reinforcement.isaaclab_state_task import reference_environment


def scenario(*, run_root: str | Path = "runs/cartpole-episodes"):
    """Build a portable training scenario from the configured recording root.

    Returns:
        The offline training and independent Isaac evaluation configuration.
    """
    root = Path(run_root).resolve()
    run = isaac_rgb_cartpole_ppo(processing_owner="external")
    environment = run.interaction.environment
    image = environment.contract.observations["rgb"]
    state_key, image_key = "observation.state", "observation.images.front"
    fields = {
        state_key: reference_environment().contract.observations["observation"],
        image_key: image.model_copy(
            update={
                "shape": (3, 32, 32),
                "sensor": image.sensor.model_copy(update={"history_length": 1}),
            }
        ),
    }
    run.name = "cartpole-episode-imitation"
    run.data = DataSpec(
        input_contracts=fields,
        datasets=[
            DatasetSpec(
                source=LeRobotDataSource(
                    root=str(root / "lerobot"),
                    repo_id="local/recording",
                    split_episodes={"train": (0, 1, 2, 3), "test": (4, 5)},
                    input_keys=(state_key, image_key),
                ),
                split_type="keep",
            )
        ],
    )
    run.interaction.environment = environment.model_copy(
        update={
            "contract": environment.contract.model_copy(update={"observations": fields}),
            "bindings": environment.bindings.model_copy(
                update={"observations": {state_key: ("policy",), image_key: ("images", "rgb")}}
            ),
            "viewer": ViserSpec(purposes=("play",), port=18371),
        }
    )
    run.pipeline = PipelineSpec(
        stages={
            "model": [
                LayerSpec(
                    component=PolicyHead(hidden_dims=(32,)),
                    keys_in=[state_key, image_key],
                    keys_out=["logit"],
                ),
                LayerSpec(component=nn_module(nn.Tanh), keys_in=["logit"], keys_out=["command"]),
            ],
            "loss": [
                LayerSpec(
                    component=RegressionLoss(),
                    keys_in=["command"],
                    keys_out=["action_mse"],
                    label_key="action",
                )
            ],
        }
    )
    run.policy = PolicySpec(action_adapter=DirectActionAdapter(source_key="command"))
    run.training = TrainingSpec(
        max_epochs=2, batch_size=8, accelerator="gpu", seed=7, loss_keys={"action_mse": 1}
    )
    run.policy_evaluation = PolicyEvaluationSpec(episodes=0, seed=11000, max_steps_per_episode=8)
    run.exports = [ExportSpec(kind="train_package", output=str(root / "policy"))]
    return run
