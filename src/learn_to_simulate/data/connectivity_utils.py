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
"""Tools to compute the connectivity of the graph."""

from typing import Tuple

import numpy as np
import torch
from scipy.spatial import cKDTree

Tensor = torch.Tensor


def _to_numpy(x) -> np.ndarray:
  if isinstance(x, torch.Tensor):
    return x.detach().cpu().numpy()
  return np.asarray(x)


def _compute_connectivity(positions: np.ndarray, radius: float,
                          add_self_edges: bool) -> Tuple[np.ndarray, np.ndarray]:
  """Get the indices of connected edges with radius connectivity.

  Args:
    positions: Positions of nodes in the graph. Shape:
      [num_nodes_in_graph, num_dims].
    radius: Radius of connectivity.
    add_self_edges: Whether to include self edges or not.

  Returns:
    senders indices [num_edges_in_graph]
    receiver indices [num_edges_in_graph]
  """
  tree = cKDTree(positions)
  # `query_ball_point` includes the query point itself, matching sklearn's
  # `KDTree.query_radius`.
  receivers_list = tree.query_ball_point(positions, r=radius)
  num_nodes = len(positions)
  senders = np.repeat(np.arange(num_nodes), [len(a) for a in receivers_list])
  receivers = np.concatenate(receivers_list, axis=0).astype(np.int64)

  if not add_self_edges:
    # Remove self edges.
    mask = senders != receivers
    senders = senders[mask]
    receivers = receivers[mask]

  return senders, receivers


def _compute_connectivity_for_batch(
    positions: np.ndarray,
    n_node: np.ndarray,
    radius: float,
    add_self_edges: bool,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
  """`compute_connectivity` for a batch of graphs.

  Args:
    positions: Positions of nodes in the batch of graphs. Shape:
      [num_nodes_in_batch, num_dims].
    n_node: Number of nodes for each graph in the batch. Shape:
      [num_graphs in batch].
    radius: Radius of connectivity.
    add_self_edges: Whether to include self edges or not.

  Returns:
    senders indices [num_edges_in_batch]
    receiver indices [num_edges_in_batch]
    number of edges per graph [num_graphs_in_batch]
  """
  positions = _to_numpy(positions).astype(np.float64, copy=False)
  n_node = _to_numpy(n_node).astype(np.int64, copy=False)
  radius = float(_to_numpy(radius))

  positions_per_graph_list = np.split(positions, np.cumsum(n_node[:-1]), axis=0)
  receivers_list = []
  senders_list = []
  n_edge_list = []
  num_nodes_in_previous_graphs = 0

  for positions_graph_i in positions_per_graph_list:
    senders_graph_i, receivers_graph_i = _compute_connectivity(
        positions_graph_i, radius, add_self_edges)

    num_edges_graph_i = len(senders_graph_i)
    n_edge_list.append(num_edges_graph_i)

    # Because the inputs will be concatenated, we need to add offsets to the
    # sender and receiver indices according to the number of nodes in previous
    # graphs in the same batch.
    receivers_list.append(receivers_graph_i + num_nodes_in_previous_graphs)
    senders_list.append(senders_graph_i + num_nodes_in_previous_graphs)

    num_nodes_in_previous_graphs += len(positions_graph_i)

  senders = np.concatenate(senders_list, axis=0).astype(np.int32)
  receivers = np.concatenate(receivers_list, axis=0).astype(np.int32)
  n_edge = np.stack(n_edge_list).astype(np.int32)

  return senders, receivers, n_edge


def compute_connectivity_for_batch(
    positions,
    n_node,
    radius: float,
    add_self_edges: bool = True,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
  """NumPy entry point, accepting tensors or arrays."""
  return _compute_connectivity_for_batch(
      _to_numpy(positions), _to_numpy(n_node), radius, add_self_edges)


def compute_connectivity_for_batch_torch(
    positions: Tensor,
    n_node: Tensor,
    radius: float,
    device=None,
    add_self_edges: bool = True,
) -> Tuple[Tensor, Tensor, Tensor]:
  """Computes connectivity and returns torch tensors on `device`."""
  senders, receivers, n_edge = compute_connectivity_for_batch(
      positions, n_node, radius, add_self_edges=add_self_edges)
  device = positions.device if device is None else device
  return (torch.as_tensor(senders, dtype=torch.long, device=device),
          torch.as_tensor(receivers, dtype=torch.long, device=device),
          torch.as_tensor(n_edge, dtype=torch.long, device=device))
