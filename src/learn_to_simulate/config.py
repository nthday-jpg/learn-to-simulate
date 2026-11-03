"""Configuration constants for Learn to Simulate."""

# Sequence length for one-step prediction (6 positions -> 5 velocities)
INPUT_SEQUENCE_LENGTH = 6

# Window length including target (input + 1 target)
WINDOW_LENGTH = INPUT_SEQUENCE_LENGTH + 1

# Number of particle types in the dataset
NUM_PARTICLE_TYPES = 9

# Particle type ID for kinematic/boundary particles
KINEMATIC_PARTICLE_ID = 3

# Small epsilon for numerical stability in normalization
STD_EPSILON = 1e-8