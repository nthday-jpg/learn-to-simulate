"""Learn to Simulate: PyTorch port of Learning to Simulate Complex Physics with Graph Networks."""

from .config import (
    INPUT_SEQUENCE_LENGTH,
    WINDOW_LENGTH,
    NUM_PARTICLE_TYPES,
    KINEMATIC_PARTICLE_ID,
    STD_EPSILON,
)

from .model import (
    LearnedSimulator,
    EncodeProcessDecode,
    GraphsTuple,
    InteractionNetwork,
    MLPWithLayerNorm,
)

from .data import (
    OneStepDataset,
    RolloutDataset,
    collate_one_step,
    get_one_step_dataset,
    get_rollout_dataset,
    read_metadata,
)

__version__ = "0.1.0"

__all__ = [
    # Config
    "INPUT_SEQUENCE_LENGTH",
    "WINDOW_LENGTH",
    "NUM_PARTICLE_TYPES",
    "KINEMATIC_PARTICLE_ID",
    "STD_EPSILON",
    # Model
    "LearnedSimulator",
    "EncodeProcessDecode",
    "GraphsTuple",
    "InteractionNetwork",
    "MLPWithLayerNorm",
    # Data
    "OneStepDataset",
    "RolloutDataset",
    "collate_one_step",
    "get_one_step_dataset",
    "get_rollout_dataset",
    "read_metadata",
]