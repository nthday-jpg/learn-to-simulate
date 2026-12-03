"""Radius-based graph connectivity utilities.

Edges are directed: for every pair of nodes within ``connectivity_radius``,
both ``(i, j)`` and ``(j, i)`` are included. Self edges ``(i, i)`` are included
by default, matching the reference implementation.

``compute_connectivity`` is a CPU/NumPy function for a single graph. The batch
function converts the whole tensor to NumPy once, calls ``compute_connectivity``
for each graph, then converts the final edge arrays back to Torch.
"""

from typing import Tuple

import numpy as np
import torch
from scipy.spatial import cKDTree


def compute_connectivity(
    positions: np.ndarray,
    connectivity_radius: float,
    add_self_edges: bool = True,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute connectivity (senders and receivers) for a single graph.

    Args:
        positions: [N, dim] node positions, as a NumPy array on CPU.
        connectivity_radius: Radius of connectivity.
        add_self_edges: Whether to keep self edges. The reference graph network
            keeps them, so the default is True.
    Returns:
        senders: [E] int64 sender indices.
        receivers: [E] int64 receiver indices.
    """
    num_nodes = len(positions)
    if num_nodes == 0:
        empty = np.empty(0, dtype=np.int64)
        return empty, empty

    tree = cKDTree(positions)
    receivers_list = tree.query_ball_point(positions, r=connectivity_radius)
    counts = np.fromiter(
        (len(neighbours) for neighbours in receivers_list),
        dtype=np.int64,
        count=num_nodes,
    )

    senders = np.repeat(np.arange(num_nodes, dtype=np.int64), counts)
    receivers = np.concatenate(receivers_list).astype(np.int64, copy=False)

    if not add_self_edges:
        mask = senders != receivers
        senders = senders[mask]
        receivers = receivers[mask]

    return senders, receivers


def compute_connectivity_for_batch(
    positions: torch.Tensor,
    n_node: torch.Tensor,
    connectivity_radius: float,
    add_self_edges: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute connectivity for a batch of disjoint graphs.

    Args:
        positions: [N, dim] node positions of all graphs concatenated.
        n_node: [B] number of nodes per graph in the batch.
        connectivity_radius: Radius of connectivity.
        add_self_edges: Whether to keep self edges.
    Returns:
        senders: [E] sender indices in the concatenated batch, on the same
            device as `positions`.
        receivers: [E] receiver indices in the concatenated batch.
        n_edge: [B] number of edges per graph.
    """
    device = positions.device

    # Convert the whole batch once, instead of per graph.
    positions_np = positions.detach().cpu().numpy()
    n_node_np = n_node.detach().cpu().numpy().astype(np.int64, copy=False)
    positions_per_graph = np.split(
        positions_np, np.cumsum(n_node_np)[:-1], axis=0)

    senders_list = []
    receivers_list = []
    n_edge = np.empty(len(positions_per_graph), dtype=np.int64)

    offset = 0
    for graph_index, graph_positions in enumerate(positions_per_graph):
        senders, receivers = compute_connectivity(
            graph_positions, connectivity_radius, add_self_edges)

        # Offset indices so that edges in the concatenated batch refer to the
        # correct nodes instead of restarting from zero for every graph.
        senders = senders + offset
        receivers = receivers + offset

        senders_list.append(senders)
        receivers_list.append(receivers)
        n_edge[graph_index] = len(senders)
        offset += len(graph_positions)

    if senders_list:
        senders_np = np.concatenate(senders_list)
        receivers_np = np.concatenate(receivers_list)
    else:
        senders_np = np.empty(0, dtype=np.int64)
        receivers_np = np.empty(0, dtype=np.int64)

    return (
        torch.from_numpy(senders_np).to(device),
        torch.from_numpy(receivers_np).to(device),
        torch.from_numpy(n_edge).to(device),
    )
