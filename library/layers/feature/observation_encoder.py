"""A reusable layer that learns an embedding of a vector observation."""

import torch
from pydantic import Field
from nexuml.core.base_layer import PipelineLayer
from nexuml.core.components import LayerBuildContext, LayerDefinition
from nexuml.core.discovery import layer


@layer("TutorialObservationEncoder")
class ObservationEncoder(LayerDefinition):
    """Project one vector observation to a configurable width."""

    width: int = Field(default=16, gt=0)

    def build(self, context: LayerBuildContext) -> PipelineLayer:
        return _Encoder(self.width, context)


class _Encoder(PipelineLayer):
    def __init__(self, width: int, context: LayerBuildContext):
        super().__init__(**context.runtime_kwargs())
        (input_width,) = context.input_sizes[context.keys_in[0]]
        self.projection = torch.nn.Linear(input_width, width)

    def forward_tensor(
        self, x: torch.Tensor, y: torch.Tensor | None = None
    ) -> torch.Tensor:
        return self.projection(x.float()).tanh()
