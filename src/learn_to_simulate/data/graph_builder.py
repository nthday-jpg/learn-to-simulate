from typing import Optional, Tuple

import torch
from torch import nn

from ..graphs import GraphsTuple
from ..connectivity_utils import compute_connectivity_for_batch
from ..utils import Stats, time_diff


def velocity_from_sequence(position_sequence: torch.Tensor) -> torch.Tensor:
    """Compute velocity from a sequence of positions.

    Args:
        position_sequence: [N, T, dim]
    Returns:
        velocity: [N, T-1, dim]
    """

    return time_diff(position_sequence)  # [N, T-1, dim]


def compute_displacement_and_distance(
    positions: torch.Tensor, 
    senders: torch.Tensor,
    receivers: torch.Tensor
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute displacement and distance between senders and receivers.

    Args:
        positions: [N, dim]
        senders: [E]
        receivers: [E]
    Returns:
        displacement: [E, dim]
        distance: [E, 1]
    """
    
    displacement = positions[senders] - positions[receivers]  # [E, dim]
    distance = torch.norm(displacement, dim=-1, keepdim=True)  # [E, 1]
    return displacement, distance


def compute_distance_to_boundaries(
    positions: torch.Tensor, 
    boundaries: torch.Tensor, 
) -> torch.Tensor:
    """Compute distance to boundaries for each position.

    Args:
        positions: [N, dim]
        boundaries: [[low, high], ...] per dimension
    Returns:
        distance_to_boundaries: [N, 2 * dim]
    """

    low = boundaries[:, 0]  # [dim]
    high = boundaries[:, 1]  # [dim]
    distance_to_low = positions - low  # [N, dim]
    distance_to_high = high - positions  # [N, dim]
    distance_to_boundaries = torch.cat([distance_to_low, distance_to_high], dim=-1)  # [N, 2 * dim]
    return distance_to_boundaries


def build_graph(
    position_sequence: torch.Tensor,
    particle_types: torch.Tensor,
    n_particles_per_example: torch.Tensor,
    connectivity_radius: float,
    boundaries: torch.Tensor,
    normalization_stats: dict,
    particle_type_embedding: Optional[nn.Embedding] = None,
) -> GraphsTuple:
    """Build a graph from a sequence of particle positions.

    Args:
        position_sequence: [N_total, T, dim]
        particle_types: [N_total]
        n_particles_per_example: [B]
        connectivity_radius: float
        boundaries: [[low, high], ...] per dimension
        normalization_stats: {"velocity": Stats, "context": Stats (optional)}
        particle_type_embedding: optional nn.Embedding, if you want it here

    Returns:
        graph: GraphsTuple with nodes, edges, senders, receivers, globals, n_node, n_edge
    """

    most_recent_position = position_sequence[:, -1, :]  # [N_total, dim]

    vel_stats = normalization_stats["velocity"]
    vel_mean = torch.as_tensor(
        vel_stats.mean, dtype=position_sequence.dtype, 
        device=position_sequence.device)
    vel_std = torch.as_tensor(
        vel_stats.std, dtype=position_sequence.dtype, 
        device=position_sequence.device)
    velocity = velocity_from_sequence(position_sequence)  # [N_total, T-1, dim]

    normalized_velocity = (velocity - vel_mean) / vel_std  # [N_total, T-1, dim]
    flattened_velocity = normalized_velocity.reshape(normalized_velocity.shape[0], -1)  # [N_total, (T-1) * dim]

    distance_to_boundaries = compute_distance_to_boundaries(most_recent_position, boundaries)  # [N_total, 2 * dim]
    clipped_distance_to_boundaries = torch.clamp(distance_to_boundaries / connectivity_radius, -1.0, 1.0)  # [N_total, 2 * dim]
    
    node_features = torch.cat([flattened_velocity, clipped_distance_to_boundaries], dim=-1)  # [N_total, (T-1) * dim + 2 * dim]

    senders, receivers, n_edge = compute_connectivity_for_batch(
        most_recent_position, n_particles_per_example, connectivity_radius, add_self_edges=True
    )  # senders: [E_total], receivers: [E_total], n_edge: [B]
    displacement, distance = compute_displacement_and_distance(most_recent_position, senders, receivers)  # displacement: [E_total, dim], distance: [E_total, 1]
    edge_features = torch.cat([displacement / connectivity_radius, distance], dim=-1)  # [E_total, dim + 1]

    if particle_type_embedding is not None:
        particle_type_embedded = particle_type_embedding(particle_types)  # [N_total, embed_size]
        node_features = torch.cat([flattened_velocity, clipped_distance_to_boundaries, particle_type_embedded], dim=-1)  # [N_total, (T-1) * dim + 2 * dim + embed_size]

    return GraphsTuple(
        nodes=node_features,
        edges=edge_features,
        senders=senders,
        receivers=receivers,
        globals=None,  # No global features in this implementation
        n_node=n_particles_per_example,
        n_edge=n_edge
    )
    

