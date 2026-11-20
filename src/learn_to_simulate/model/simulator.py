"""Physics wrapper around a learnable graph network.

This class intentionally contains **no graph construction and no GNN layers**.
It only converts the network output (a normalised acceleration) into the next
position, and provides the inverse operation used to build training targets.

Pipeline:

    position_sequence ──► data.graph_builder.build_graph ──► GraphsTuple
                                                                  │
                                                                  ▼
                                                    model.network.EncodeProcessDecode
                                                                  │
                                                       normalised acceleration
                                                                  │
                                                                  ▼
                                                    LearnedSimulator (this file)
                                                                  │
                                                          next position

Keeping the decoder here means the same physics applies whatever network you
plug in, which is convenient while learning/experimenting.
"""

from typing import Optional

import torch
from torch import nn

from ..graphs import GraphsTuple
from ..utils import Stats


class LearnedSimulator(nn.Module):
  """Turns (graph, positions) into the next position of every particle."""

  def __init__(
      self,
      network: nn.Module,
      acceleration_stats: Stats,
      input_sequence_length: int = 6,
  ):
    """Inits the wrapper.

    Args:
      network: module mapping a `GraphsTuple` to a normalised acceleration of
        shape `[N_total, num_dimensions]`.
      acceleration_stats: mean/std used to normalise accelerations. They come
        from `metadata.json` (with the training noise added to the std).
      input_sequence_length: number of input positions, used by callers to
        slice the right window. Stored for convenience only.
    """
    super().__init__()
    self._network = network
    self._input_sequence_length = input_sequence_length

    # Buffers follow `.to(device)` and are saved in the state dict.
    self.register_buffer(
        "_acceleration_mean",
        torch.as_tensor(acceleration_stats.mean, dtype=torch.float32))
    self.register_buffer(
        "_acceleration_std",
        torch.as_tensor(acceleration_stats.std, dtype=torch.float32))

  @property
  def network(self) -> nn.Module:
    return self._network

  def forward(self, graph: GraphsTuple,
              position_sequence: torch.Tensor) -> torch.Tensor:
    """Predicts the next position.

    Args:
      graph: graph built from `position_sequence` by
        `data.graph_builder.build_graph`.
      position_sequence: `[N_total, input_sequence_length, dim]` positions.

    Returns:
      `[N_total, dim]` next positions.
    """
    normalized_acceleration = self._network(graph)
    return self._decoder_postprocessor(normalized_acceleration,
                                       position_sequence)

  def get_predicted_and_target_normalized_accelerations(
      self,
      graph: GraphsTuple,
      noisy_position_sequence: torch.Tensor,
      next_position: torch.Tensor,
      position_sequence_noise: torch.Tensor,
      true_position_sequence: Optional[torch.Tensor] = None,
  ):
    """Returns (predicted, target) normalised accelerations for training.

    The target is computed by running the decoder backwards on a *noisy*
    position sequence whose next position has been shifted by the same noise.
    That shift makes the noise in the input velocity cancel out, so the target
    stays consistent with the ground truth (see the paper, appendix on noise).

    Args:
      graph: graph built from `noisy_position_sequence`.
      noisy_position_sequence: `position_sequence + position_sequence_noise`,
        shape `[N, T, dim]`.
      next_position: ground-truth `[N, dim]` position at `t + 1`.
      position_sequence_noise: `[N, T, dim]` noise added to the input.
      true_position_sequence: optional `[N, T, dim]` noise-free positions, kept
        for callers that need them. Unused here.

    Returns:
      Two `[N, dim]` tensors: predicted and target normalised acceleration.
    """
    del true_position_sequence  # Only part of the signature for clarity.

    predicted_normalized_acceleration = self._network(graph)

    next_position_adjusted = next_position + position_sequence_noise[:, -1]
    target_normalized_acceleration = self._inverse_decoder_postprocessor(
        next_position_adjusted, noisy_position_sequence)
    return predicted_normalized_acceleration, target_normalized_acceleration

  def _decoder_postprocessor(self, normalized_acceleration: torch.Tensor,
                             position_sequence: torch.Tensor) -> torch.Tensor:
    """Denormalises the acceleration and integrates it with Euler (dt=1)."""
    acceleration = (
        normalized_acceleration * self._acceleration_std
    ) + self._acceleration_mean

    most_recent_position = position_sequence[:, -1]
    most_recent_velocity = most_recent_position - position_sequence[:, -2]

    new_velocity = most_recent_velocity + acceleration  # dt = 1
    new_position = most_recent_position + new_velocity  # dt = 1
    return new_position

  def _inverse_decoder_postprocessor(self, next_position: torch.Tensor,
                                     position_sequence: torch.Tensor
                                     ) -> torch.Tensor:
    """Inverse of `_decoder_postprocessor`; produces a target acceleration."""
    previous_position = position_sequence[:, -1]
    previous_velocity = previous_position - position_sequence[:, -2]
    next_velocity = next_position - previous_position
    acceleration = next_velocity - previous_velocity

    normalized_acceleration = (
        acceleration - self._acceleration_mean) / self._acceleration_std
    return normalized_acceleration
