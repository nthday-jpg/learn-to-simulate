"""Small shared helpers (no graph or model logic)."""

import collections

import torch

# Mean/std used to normalise features. Kept as a named tuple instead of a dict
# so both the graph builder and the simulator use the same object.
Stats = collections.namedtuple("Stats", ["mean", "std"])


def time_diff(input_sequence: torch.Tensor) -> torch.Tensor:
  """Finite-difference along the time axis.

  Args:
    input_sequence: `[N, T, dim]` positions ordered in time.

  Returns:
    `[N, T - 1, dim]` velocities `x[t+1] - x[t]`.

  The paper assumes `dt = 1`, so positions and velocities share the same units
  and no division is needed.
  """
  return input_sequence[:, 1:] - input_sequence[:, :-1]
