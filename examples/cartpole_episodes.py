"""Collect a small Isaac recording or convert it without a simulator."""

import argparse
from pathlib import Path
from typing import Any


def configure_recording(cfg: Any, *, output: str) -> None:
    """Keep the native camera and attach the recorder to the collection task."""
    from nexuml_library.environments.isaaclab_recording import configure_episode_recording
    from nexuml_library.scenarios.reinforcement.isaaclab_sensor_cartpole_task import (
        configure_sensor_cartpole,
    )

    configure_sensor_cartpole(cfg, modalities=["rgb"], width=32, height=32)
    cfg.episode_length_s = 16 * cfg.sim.dt * cfg.decimation
    configure_episode_recording(
        cfg,
        output=output,
        observations={"rgb": ("images", "rgb"), "state": ("policy",)},
        channels_last=("rgb",),
        max_steps=16,
    )


def collect(root: Path) -> None:
    """Record six scripted episodes. These demonstrate the format."""
    import torch
    from tensordict import TensorDict

    from cartpole_episodes import configure_recording
    from nexuml.core.components import EnvironmentBuildContext
    from nexuml_library.environments.isaaclab import isaac_task_config
    from nexuml_library.scenarios.reinforcement.isaaclab_sensors import isaac_rgb_cartpole_ppo

    definition = isaac_rgb_cartpole_ppo().interaction.environment
    definition = definition.model_copy(
        update={"task_config": isaac_task_config(configure_recording, output=str(root / "native"))}
    )
    with definition.job_scope(), torch.inference_mode():
        runtime = definition.build(EnvironmentBuildContext("eval", device="cuda:0"))
        try:
            for episode in range(6):
                runtime.reset(seed=episode)
                for step in range(16):
                    # A bounded sweep with varying actions, not a balance controller.
                    action = torch.tensor([0.6 - 0.08 * step], device="cuda:0")
                    transition = runtime.step(TensorDict({"action": action}, batch_size=[]))
                    if bool(transition.terminated | transition.truncated):
                        break
        finally:
            runtime.close()


def convert(root: Path) -> None:
    """Export the same episodes in standard LeRobot and its Lance profile."""
    from nexuml.core.types import DataSpec, DatasetSpec, TemporalDatasetSpec, TensorFieldContract
    from nexuml.data.creator import NexuDataCreator
    from nexuml.data.export import export_data_module
    from nexuml_library.data.hdf5 import HDF5EpisodeSource

    source = HDF5EpisodeSource(
        root=str(root / "native/dataset.hdf5"),
        split_episodes={
            "train": ("demo_0", "demo_1", "demo_2", "demo_3"),
            "test": ("demo_4", "demo_5"),
        },
        tensor_paths={
            "observation.images.front": "frames/observations/rgb",
            "observation.state": "frames/observations/state",
            "action": "actions",
        },
        timestamp_path="frames/timestamp",
        task="Apply a scripted cart force sweep",
        format_version=1,
        temporal=TemporalDatasetSpec(
            episode_key="episode",
            rate_hz=60,
            features={
                "observation.images.front": TensorFieldContract(
                    shape=(3, 32, 32), dtype="uint8", modality="video"
                ),
                "observation.state": TensorFieldContract(shape=(4,), dtype="float32"),
                "action": TensorFieldContract(shape=(1,), dtype="float32"),
                "task": "text",
            },
        ),
    )
    module = NexuDataCreator().build(
        DataSpec(datasets=[DatasetSpec(source=source, split_type="keep", modality="robot")])
    )
    for backend in ("lerobot", "lerobot_lance"):
        print(export_data_module(module, root / backend, backend=backend))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("collect", "convert"))
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    (collect if args.stage == "collect" else convert)(args.root.resolve())
