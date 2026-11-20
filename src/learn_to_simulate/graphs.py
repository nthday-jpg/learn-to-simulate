"""Graph data structure and the few ops shared by every GNN implementation.

This module deliberately contains **no learning logic**. It only defines how a
batch of particle graphs is represented, so both the graph builder
(`data/graph_builder.py`) and the network (`model/network.py`) can agree on the
same contract.

Representation
--------------
A batch is a *disjoint union* of graphs: particles of every example are
concatenated along axis 0 and edge indices are global (already offset by the
number of particles in previous examples). `n_node` / `n_edge` record the size
of each sub-graph so global features can be broadcast back.

There is no adjacency matrix and no `batch` vector. This is the same layout
used by `torch_geometric` (COO) and by the original Graph Nets library.
"""

from dataclasses import dataclass, replace
from typing import Optional

import torch
from torch import nn

Tensor = torch.Tensor


@dataclass
class GraphsTuple:
  """A batch of graphs in edge-list (COO) form.

  Attributes:
    nodes: `[N_total, node_feature_size]` node features.
    edges: `[E_total, edge_feature_size]` edge features.
    senders: `[E_total]` index of the source node of each edge.
    receivers: `[E_total]` index of the destination node of each edge.
    globals: `[B, global_feature_size]` or None, one row per graph.
    n_node: `[B]` number of nodes per graph.
    n_edge: `[B]` number of edges per graph.
  """

  nodes: Tensor
  edges: Tensor
  senders: Tensor
  receivers: Tensor
  globals: Optional[Tensor] = None
  n_node: Optional[Tensor] = None
  n_edge: Optional[Tensor] = None

  def to(self, device) -> "GraphsTuple":
    """Returns a copy with every tensor moved to `device`."""
    return replace(
        self,
        nodes=self.nodes.to(device),
        edges=self.edges.to(device),
        senders=self.senders.to(device),
        receivers=self.receivers.to(device),
        globals=None if self.globals is None else self.globals.to(device),
        n_node=None if self.n_node is None else self.n_node.to(device),
        n_edge=None if self.n_edge is None else self.n_edge.to(device),
    )

  @property
  def num_nodes(self) -> int:
    return self.nodes.shape[0]

  @property
  def num_edges(self) -> int:
    return self.edges.shape[0]


def segment_sum(data: Tensor, segment_ids: Tensor, num_segments: int) -> Tensor:
  """Sums rows of `data` that share the same `segment_ids` (a.k.a. scatter-add).

  Equivalent to `tf.math.unsorted_segment_sum`. This is the aggregation step
  of every message-passing layer: each receiver collects the messages sent to
  it.

  Args:
    data: `[E, F]` per-edge values.
    segment_ids: `[E]` receiver index of each edge.
    num_segments: number of rows of the output (usually the number of nodes).

  Returns:
    `[num_segments, F]` with zeros for segments that received no message.
  """
  out = data.new_zeros((num_segments,) + tuple(data.shape[1:]))
  return out.index_add(0, segment_ids, data)


def broadcast_globals_to_nodes(graph: GraphsTuple) -> Tensor:
  """Repeats each graph's global features for all of its nodes."""
  if graph.globals is None or graph.n_node is None:
    raise ValueError("Graph has no globals/n_node to broadcast.")
  return torch.repeat_interleave(graph.globals, graph.n_node, dim=0)


def broadcast_globals_to_edges(graph: GraphsTuple) -> Tensor:
  """Repeats each graph's global features for all of its edges."""
  if graph.globals is None or graph.n_edge is None:
    raise ValueError("Graph has no globals/n_edge to broadcast.")
  return torch.repeat_interleave(graph.globals, graph.n_edge, dim=0)


def num_parameters(module: nn.Module) -> int:
  """Small helper used by the demo/training scripts."""
  return sum(p.numel() for p in module.parameters())
