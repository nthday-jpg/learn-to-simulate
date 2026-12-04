"""Radius-based graph connectivity utilities.

Edges are directed: for every pair of nodes within ``connectivity_radius``,
both ``(i, j)`` and ``(j, i)`` are included. Self edges ``(i, i)`` are included
by default, matching the reference implementation.

``compute_connectivity`` works directly on Torch tensors, so the whole
computation stays on the device that ``positions`` lives on (GPU during
training). ``compute_connectivity_for_batch`` splits the concatenated batch into
per-graph slices and offsets the edge indices, without any NumPy/scipy
round-trip.
"""

from typing import Tuple

import torch

# Maximum number of pairwise distances held in memory at once. 2**23 float32
# values is ~32 MiB, which keeps the temporary distance matrix bounded even for
# large graphs while still processing typical graphs in a single chunk.
_MAX_PAIRS_PER_CHUNK = 1 << 23


def compute_connectivity(
    positions: torch.Tensor,
    connectivity_radius: float,
    add_self_edges: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute connectivity (senders and receivers) for a single graph.

    Args:
        positions: [N, dim] node positions, on any device.
        connectivity_radius: Radius of connectivity.
        add_self_edges: Whether to keep self edges. The reference graph network
            keeps them, so the default is True.
    Returns:
        senders: [E] int64 sender indices, on the same device as `positions`.
        receivers: [E] int64 receiver indices, on the same device.
    """
    num_nodes = positions.shape[0]
    device = positions.device
    if num_nodes == 0:
        empty = torch.empty(0, dtype=torch.long, device=device)
        return empty, empty

    # `torch.cdist` does not support half precision on all backends; use float32
    # for the distance computation. Edge indices are always int64 regardless.
    if positions.dtype not in (torch.float32, torch.float64):
        positions = positions.float()

    radius = float(connectivity_radius)
    # Bound the temporary [chunk, N] distance matrix.
    chunk_size = max(1, min(num_nodes, _MAX_PAIRS_PER_CHUNK // num_nodes))

    senders_chunks = []
    receivers_chunks = []
    for start in range(0, num_nodes, chunk_size):
        end = min(start + chunk_size, num_nodes)
        # `donot_use_mm_for_euclid_dist` avoids the matmul-based approximation,
        # which can be inaccurate for points that are very close together.
        distances = torch.cdist(
            positions[start:end],
            positions,
            p=2,
            compute_mode="donot_use_mm_for_euclid_dist",
        )
        mask = distances <= radius

        if not add_self_edges:
            local_rows = torch.arange(end - start, device=device)
            mask[local_rows, local_rows + start] = False

        indices = mask.nonzero(as_tuple=False)
        senders_chunks.append(indices[:, 0] + start)
        receivers_chunks.append(indices[:, 1])

    return torch.cat(senders_chunks), torch.cat(receivers_chunks)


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
    if not torch.is_tensor(n_node):
        n_node = torch.as_tensor(n_node, device=device)
    counts = n_node.to(device=device, dtype=torch.long).tolist()

    senders_list = []
    receivers_list = []
    n_edge_list = []

    offset = 0
    start = 0
    for count in counts:
        end = start + count
        senders, receivers = compute_connectivity(
            positions[start:end], connectivity_radius, add_self_edges)

        # Offset indices so that edges in the concatenated batch refer to the
        # correct nodes instead of restarting from zero for every graph.
        senders_list.append(senders + offset)
        receivers_list.append(receivers + offset)
        n_edge_list.append(senders.numel())

        offset += count
        start = end

    if senders_list:
        senders = torch.cat(senders_list)
        receivers = torch.cat(receivers_list)
    else:
        senders = torch.empty(0, dtype=torch.long, device=device)
        receivers = torch.empty(0, dtype=torch.long, device=device)

    n_edge = torch.tensor(n_edge_list, dtype=torch.long, device=device)
    return senders, receivers, n_edge
