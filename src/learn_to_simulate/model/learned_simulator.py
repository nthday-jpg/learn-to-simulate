# pylint: disable=g-bad-file-header
# Copyright 2020 DeepMind Technologies Limited. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#    http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or  implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ============================================================================
"""Full model implementation accompanying ICML 2020 submission.

   "Learning to Simulate Complex Physics with Graph Networks"

   Alvaro Sanchez-Gonzalez*, Jonathan Godwin*, Tobias Pfaff*, Rex Ying,
   Jure Leskovec, Peter W. Battaglia

   https://arxiv.org/abs/2002.09405

PyTorch port of the original TensorFlow 1 / Sonnet implementation.
"""

from typing import Optional, Type

import torch
from torch import nn

from ..data.connectivity_utils import (
    compute_connectivity_for_batch,
    compute_connectivity_for_batch_torch,
)
from .graph_network import EncodeProcessDecode, GraphsTuple

from ..config import STD_EPSILON


class LearnedSimulator(nn.Module):
  """Learned simulator from https://arxiv.org/pdf/2002.09405.pdf."""

  def __init__(
      self,
      num_dimensions: int,
      connectivity_radius: float,
      graph_network_kwargs: dict,
      boundaries,
      normalization_stats: dict,
      num_particle_types: int,
      particle_type_embedding_size: int,
      input_sequence_length: int = 6,
      graph_network_cls: Type[nn.Module] = EncodeProcessDecode,
  ):
    """Inits the model.

    Args:
      num_dimensions: Dimensionality of the problem.
      connectivity_radius: Scalar with the radius of connectivity.
      graph_network_kwargs: Keyword arguments to pass to the learned part
        of the graph network `graph_network.EncodeProcessDecode`.
      boundaries: List of 2-tuples, containing the lower and upper boundaries of
        the cuboid containing the particles along each dimensions, matching
        the dimensionality of the problem.
      normalization_stats: Dictionary with statistics with keys "acceleration",
        "velocity" and optionally "context", containing a named tuple for each
        with mean and std fields, matching the dimensionality of the problem.
      num_particle_types: Number of different particle types.
      particle_type_embedding_size: Embedding size for the particle type.
      input_sequence_length: Number of input positions (including the most
        recent one). Used to size the velocity feature.
      graph_network_cls: Class implementing the learnable core, mapping an
        input `GraphsTuple` to normalized acceleration of shape
        `[num_particles, num_dimensions]`. Defaults to
        `EncodeProcessDecode`. The class must accept the keyword arguments
        `input_node_size`, `input_edge_size`, `output_size` and
        `global_size`, plus any entries in `graph_network_kwargs`.
    """
    super().__init__()

    self._num_dimensions = num_dimensions
    self._connectivity_radius = connectivity_radius
    self._num_particle_types = num_particle_types
    self._particle_type_embedding_size = particle_type_embedding_size
    self._input_sequence_length = input_sequence_length

    # Statistics are stored as buffers so they follow `.to(device)`.
    self.register_buffer(
        "_velocity_mean",
        torch.as_tensor(normalization_stats["velocity"].mean,
                        dtype=torch.float32))
    self.register_buffer(
        "_velocity_std",
        torch.as_tensor(normalization_stats["velocity"].std,
                        dtype=torch.float32))
    self.register_buffer(
        "_acceleration_mean",
        torch.as_tensor(normalization_stats["acceleration"].mean,
                        dtype=torch.float32))
    self.register_buffer(
        "_acceleration_std",
        torch.as_tensor(normalization_stats["acceleration"].std,
                        dtype=torch.float32))
    self.register_buffer(
        "_boundaries",
        torch.as_tensor(boundaries, dtype=torch.float32).reshape(-1, 2))

    self._has_context = "context" in normalization_stats
    if self._has_context:
      self.register_buffer(
          "_context_mean",
          torch.as_tensor(normalization_stats["context"].mean,
                          dtype=torch.float32))
      self.register_buffer(
          "_context_std",
          torch.as_tensor(normalization_stats["context"].std,
                          dtype=torch.float32))
      context_size = int(self._context_mean.shape[0])
    else:
      context_size = 0

    # Sizes of the pre-encoding node/edge features.
    input_node_size = (
        (input_sequence_length - 1) * num_dimensions + 2 * num_dimensions)
    if num_particle_types > 1:
      input_node_size += particle_type_embedding_size
    input_edge_size = num_dimensions + 1  # displacement + distance

    self._graph_network = graph_network_cls(
        input_node_size=input_node_size,
        input_edge_size=input_edge_size,
        output_size=num_dimensions,
        global_size=context_size,
        **graph_network_kwargs)

    if self._num_particle_types > 1:
      self._particle_type_embedding = nn.Embedding(num_particle_types,
                                                   particle_type_embedding_size)

  def forward(self, position_sequence: torch.Tensor,
              n_particles_per_example: torch.Tensor,
              global_context: Optional[torch.Tensor] = None,
              particle_types: Optional[torch.Tensor] = None) -> torch.Tensor:
    """Produces a model step, outputting the next position for each particle.

    Args:
      position_sequence: Sequence of positions for each node in the batch,
        with shape [num_particles_in_batch, sequence_length, num_dimensions].
      n_particles_per_example: Number of particles for each graph in the batch
        with shape [batch_size].
      global_context: Tensor of shape [batch_size, context_size], with global
        context.
      particle_types: Integer tensor of shape [num_particles_in_batch] with
        the integer types of the particles, from 0 to `num_particle_types - 1`.
        If None, we assume all particles are the same type.

    Returns:
      Next position with shape [num_particles_in_batch, num_dimensions] for one
      step into the future from the input sequence.
    """
    input_graphs_tuple = self._encoder_preprocessor(
        position_sequence, n_particles_per_example, global_context,
        particle_types)

    normalized_acceleration = self._graph_network(input_graphs_tuple)

    return self._decoder_postprocessor(normalized_acceleration,
                                       position_sequence)

  def _encoder_preprocessor(self, position_sequence, n_node, global_context,
                            particle_types):
    n_node = torch.as_tensor(n_node, dtype=torch.long,
                             device=position_sequence.device).reshape(-1)

    # Extract important features from the position_sequence.
    most_recent_position = position_sequence[:, -1]
    velocity_sequence = time_diff(position_sequence)  # Finite-difference.

    # Get connectivity of the graph.
    senders, receivers, n_edge = compute_connectivity_for_batch_torch(
        most_recent_position, n_node, self._connectivity_radius,
        device=position_sequence.device)

    # Collect node features.
    node_features = []

    # Normalized velocity sequence, merging spatial and time axis.
    normalized_velocity_sequence = (
        velocity_sequence - self._velocity_mean) / self._velocity_std
    flat_velocity_sequence = normalized_velocity_sequence.reshape(
        normalized_velocity_sequence.shape[0], -1)
    node_features.append(flat_velocity_sequence)

    # Normalized clipped distances to lower and upper boundaries.
    # boundaries are an array of shape [num_dimensions, 2], where the second
    # axis, provides the lower/upper boundaries.
    distance_to_lower_boundary = (
        most_recent_position - self._boundaries[:, 0][None, :])
    distance_to_upper_boundary = (
        self._boundaries[:, 1][None, :] - most_recent_position)
    distance_to_boundaries = torch.cat(
        [distance_to_lower_boundary, distance_to_upper_boundary], dim=1)
    normalized_clipped_distance_to_boundaries = torch.clamp(
        distance_to_boundaries / self._connectivity_radius, -1.0, 1.0)
    node_features.append(normalized_clipped_distance_to_boundaries)

    # Particle type.
    if self._num_particle_types > 1:
      if particle_types is None:
        particle_types = torch.zeros(
            position_sequence.shape[0], dtype=torch.long,
            device=position_sequence.device)
      particle_type_embeddings = self._particle_type_embedding(
          particle_types.reshape(-1).long())
      node_features.append(particle_type_embeddings)

    # Collect edge features.
    edge_features = []

    # Relative displacement and distances normalized to radius.
    normalized_relative_displacements = (
        most_recent_position[senders] -
        most_recent_position[receivers]) / self._connectivity_radius
    edge_features.append(normalized_relative_displacements)

    normalized_relative_distances = torch.linalg.norm(
        normalized_relative_displacements, dim=-1, keepdim=True)
    edge_features.append(normalized_relative_distances)

    # Normalize the global context.
    if global_context is not None:
      if not self._has_context:
        raise ValueError("global_context was provided but the model was "
                         "built without context normalization statistics.")
      # Context in some datasets are all zero, so add an epsilon for numerical
      # stability.
      global_context = (global_context - self._context_mean) / torch.clamp(
          self._context_std, min=STD_EPSILON)

    return GraphsTuple(
        nodes=torch.cat(node_features, dim=-1),
        edges=torch.cat(edge_features, dim=-1),
        globals=global_context,
        n_node=n_node,
        n_edge=n_edge,
        senders=senders,
        receivers=receivers,
    )

  def _decoder_postprocessor(self, normalized_acceleration,
                             position_sequence):
    # The model produces the output in normalized space so we apply inverse
    # normalization.
    acceleration = (
        normalized_acceleration * self._acceleration_std
    ) + self._acceleration_mean

    # Use an Euler integrator to go from acceleration to position, assuming
    # a dt=1 corresponding to the size of the finite difference.
    most_recent_position = position_sequence[:, -1]
    most_recent_velocity = most_recent_position - position_sequence[:, -2]

    new_velocity = most_recent_velocity + acceleration  # * dt = 1
    new_position = most_recent_position + new_velocity  # * dt = 1
    return new_position

  def get_predicted_and_target_normalized_accelerations(
      self,
      next_position: torch.Tensor,
      position_sequence_noise: torch.Tensor,
      position_sequence: torch.Tensor,
      n_particles_per_example: torch.Tensor,
      global_context: Optional[torch.Tensor] = None,
      particle_types: Optional[torch.Tensor] = None,
  ):
    """Produces normalized and predicted acceleration targets.

    Args:
      next_position: Tensor of shape [num_particles_in_batch, num_dimensions]
        with the positions the model should output given the inputs.
      position_sequence_noise: Tensor of the same shape as `position_sequence`
        with the noise to apply to each particle.
      position_sequence, n_particles_per_example, global_context,
        particle_types: Inputs to the model as defined by `forward`.

    Returns:
      Tensors of shape [num_particles_in_batch, num_dimensions] with the
      predicted and target normalized accelerations.
    """
    # Add noise to the input position sequence.
    noisy_position_sequence = position_sequence + position_sequence_noise

    # Perform the forward pass with the noisy position sequence.
    input_graphs_tuple = self._encoder_preprocessor(
        noisy_position_sequence, n_particles_per_example, global_context,
        particle_types)
    predicted_normalized_acceleration = self._graph_network(input_graphs_tuple)

    # Calculate the target acceleration, using an `adjusted_next_position` that
    # is shifted by the noise in the last input position.
    next_position_adjusted = next_position + position_sequence_noise[:, -1]
    target_normalized_acceleration = self._inverse_decoder_postprocessor(
        next_position_adjusted, noisy_position_sequence)
    # As a result the inverted Euler update in `_inverse_decoder_postprocessor`
    # produces:
    # * A target acceleration that does not explicitly correct for the noise in
    #   the input positions, as the `next_position_adjusted` is different
    #   from the true `next_position`.
    # * A target acceleration that exactly corrects noise in the input velocity
    #   since the target next velocity calculated by the inverse Euler update
    #   as `next_position_adjusted - noisy_position_sequence[:, -1]`
    #   matches the ground truth next velocity (noise cancels out).
    return predicted_normalized_acceleration, target_normalized_acceleration

  def _inverse_decoder_postprocessor(self, next_position, position_sequence):
    """Inverse of `_decoder_postprocessor`."""
    previous_position = position_sequence[:, -1]
    previous_velocity = previous_position - position_sequence[:, -2]
    next_velocity = next_position - previous_position
    acceleration = next_velocity - previous_velocity

    normalized_acceleration = (
        acceleration - self._acceleration_mean) / self._acceleration_std
    return normalized_acceleration


def time_diff(input_sequence: torch.Tensor) -> torch.Tensor:
  return input_sequence[:, 1:] - input_sequence[:, :-1]
