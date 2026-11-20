"""Learn to Simulate: PyTorch reimplementation scaffold.

Only the non-learned infrastructure is provided here. The two parts you are
meant to build are:

  * `learn_to_simulate.data.graph_builder.build_graph`
  * `learn_to_simulate.model.network.EncodeProcessDecode`

Working original implementations are kept in `_reference/` at the repo root.
"""

from .config import (
    INPUT_SEQUENCE_LENGTH,
    KINEMATIC_PARTICLE_ID,
    NUM_PARTICLE_TYPES,
    STD_EPSILON,
    WINDOW_LENGTH,
)
from .graphs import (
    GraphsTuple,
    broadcast_globals_to_edges,
    broadcast_globals_to_nodes,
    segment_sum,
)
from .utils import Stats, time_diff

from .data import (
    OneStepDataset,
    RolloutDataset,
    build_graph,
    collate_one_step,
    get_one_step_dataset,
    get_rollout_dataset,
    read_metadata,
)
from .model import (
    EncodeProcessDecode,
    LearnedSimulator,
    get_random_walk_noise_for_position_sequence,
)

__version__ = "0.1.0"

__all__ = [
    # Config
    "INPUT_SEQUENCE_LENGTH",
    "WINDOW_LENGTH",
    "NUM_PARTICLE_TYPES",
    "KINEMATIC_PARTICLE_ID",
    "STD_EPSILON",
    # Graph representation
    "GraphsTuple",
    "segment_sum",
    "broadcast_globals_to_nodes",
    "broadcast_globals_to_edges",
    "Stats",
    "time_diff",
    # Data
    "OneStepDataset",
    "RolloutDataset",
    "collate_one_step",
    "get_one_step_dataset",
    "get_rollout_dataset",
    "read_metadata",
    "build_graph",
    # Model
    "EncodeProcessDecode",
    "LearnedSimulator",
    "get_random_walk_noise_for_position_sequence",
]
