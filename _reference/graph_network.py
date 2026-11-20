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

"""Graph network implementation accompanying ICML 2020 submission.

   "Learning to Simulate Complex Physics with Graph Networks"

   Alvaro Sanchez-Gonzalez*, Jonathan Godwin*, Tobias Pfaff*, Rex Ying,
   Jure Leskovec, Peter W. Battaglia

   https://arxiv.org/abs/2002.09405

PyTorch port of the original Sonnet / Graph Nets implementation.

The `EncodeProcessDecode` module provided here implements the learnable
parts of the model.
It assumes an encoder preprocessor has already built a graph with
connectivity and features as described in the paper, with features normalized
to zero-mean unit-variance.
"""

from dataclasses import dataclass, replace
from typing import Callable, Optional

import torch
from torch import nn

Tensor = torch.Tensor


@dataclass
class GraphsTuple:
  """A minimal, PyTorch-friendly replacement for `graph_nets.GraphsTuple`."""

  nodes: Tensor
  edges: Tensor
  receivers: Tensor
  senders: Tensor
  globals: Optional[Tensor] = None
  n_node: Optional[Tensor] = None
  n_edge: Optional[Tensor] = None

  def to(self, device):
    """Returns a copy of the graph with every tensor moved to `device`."""
    return replace(
        self,
        nodes=self.nodes.to(device),
        edges=self.edges.to(device),
        receivers=self.receivers.to(device),
        senders=self.senders.to(device),
        globals=None if self.globals is None else self.globals.to(device),
        n_node=None if self.n_node is None else self.n_node.to(device),
        n_edge=None if self.n_edge is None else self.n_edge.to(device),
    )


def unsorted_segment_sum(data: Tensor, segment_ids: Tensor,
                         num_segments: int) -> Tensor:
  """Equivalent of `tf.math.unsorted_segment_sum` implemented via `index_add`."""
  out = data.new_zeros((num_segments,) + tuple(data.shape[1:]))
  return out.index_add(0, segment_ids, data)


def broadcast_globals_to_nodes(graph: "GraphsTuple") -> Tensor:
  """Repeats each graph's global features for all of its nodes."""
  return torch.repeat_interleave(graph.globals, graph.n_node, dim=0)


def broadcast_globals_to_edges(graph: "GraphsTuple") -> Tensor:
  """Repeats each graph's global features for all of its edges."""
  return torch.repeat_interleave(graph.globals, graph.n_edge, dim=0)


def build_mlp(in_size: int, hidden_size: int, num_hidden_layers: int,
              output_size: int) -> nn.Sequential:
  """Builds an MLP with ReLU activations (no activation after the last layer)."""
  sizes = [hidden_size] * num_hidden_layers + [output_size]
  layers = []
  for i, out_size in enumerate(sizes):
    layers.append(nn.Linear(in_size, out_size))
    if i < len(sizes) - 1:
      layers.append(nn.ReLU())
    in_size = out_size
  return nn.Sequential(*layers)


class MLPWithLayerNorm(nn.Module):
  """MLP followed by a LayerNorm, as used throughout the paper."""

  def __init__(self, in_size: int, hidden_size: int, num_hidden_layers: int,
               latent_size: int):
    super().__init__()
    self._mlp = build_mlp(in_size, hidden_size, num_hidden_layers, latent_size)
    # Sonnet's LayerNorm defaults to epsilon=1e-6.
    self._layer_norm = nn.LayerNorm(latent_size, eps=1e-6)

  def forward(self, inputs: Tensor) -> Tensor:
    return self._layer_norm(self._mlp(inputs))


class GraphIndependent(nn.Module):
  """Applies independent edge and node models to a graph."""

  def __init__(self, edge_model_fn: Callable[[], nn.Module],
               node_model_fn: Callable[[], nn.Module]):
    super().__init__()
    self._edge_model = edge_model_fn()
    self._node_model = node_model_fn()

  def forward(self, graph: GraphsTuple) -> GraphsTuple:
    edges = self._edge_model(graph.edges)
    nodes = self._node_model(graph.nodes)
    return replace(graph, nodes=nodes, edges=edges, globals=None)


class InteractionNetwork(nn.Module):
  """A full interaction network (edge update + node update)."""

  def __init__(self, edge_model_fn: Callable[[], nn.Module],
               node_model_fn: Callable[[], nn.Module]):
    super().__init__()
    self._edge_model = edge_model_fn()
    self._node_model = node_model_fn()

  def forward(self, graph: GraphsTuple) -> GraphsTuple:
    senders = graph.senders
    receivers = graph.receivers

    edge_inputs = [graph.edges, graph.nodes[senders], graph.nodes[receivers]]
    if graph.globals is not None:
      edge_inputs.append(broadcast_globals_to_edges(graph))
    updated_edges = self._edge_model(torch.cat(edge_inputs, dim=-1))

    aggregated_edges = unsorted_segment_sum(
        updated_edges, receivers, graph.nodes.shape[0])

    node_inputs = [graph.nodes, aggregated_edges]
    if graph.globals is not None:
      node_inputs.append(broadcast_globals_to_nodes(graph))
    updated_nodes = self._node_model(torch.cat(node_inputs, dim=-1))

    return GraphsTuple(
        nodes=updated_nodes,
        edges=updated_edges,
        receivers=receivers,
        senders=senders,
        globals=None,
        n_node=graph.n_node,
        n_edge=graph.n_edge,
    )


class EncodeProcessDecode(nn.Module):
  """Encode-Process-Decode function approximator for learnable simulator."""

  def __init__(
      self,
      input_node_size: int,
      input_edge_size: int,
      latent_size: int,
      mlp_hidden_size: int,
      mlp_num_hidden_layers: int,
      num_message_passing_steps: int,
      output_size: int,
      global_size: int = 0,
  ):
    """Inits the model.

    Args:
      input_node_size: Size of the node features before encoding.
      input_edge_size: Size of the edge features before encoding.
      latent_size: Size of the node and edge latent representations.
      mlp_hidden_size: Hidden layer size for all MLPs.
      mlp_num_hidden_layers: Number of hidden layers in all MLPs.
      num_message_passing_steps: Number of message passing steps.
      output_size: Output size of the decode node representations as required
        by the downstream update function.
      global_size: Size of the global (context) features, if provided.
    """
    super().__init__()

    self._latent_size = latent_size
    self._mlp_hidden_size = mlp_hidden_size
    self._mlp_num_hidden_layers = mlp_num_hidden_layers
    self._num_message_passing_steps = num_message_passing_steps
    self._output_size = output_size

    def mlp_with_layer_norm(in_size):
      return MLPWithLayerNorm(in_size, mlp_hidden_size, mlp_num_hidden_layers,
                              latent_size)

    # The encoder independently encodes edge and node features. Globals are
    # concatenated to the node features before encoding (see `_encode`).
    self._encoder_network = GraphIndependent(
        edge_model_fn=lambda: mlp_with_layer_norm(input_edge_size),
        node_model_fn=lambda: mlp_with_layer_norm(
            input_node_size + global_size))

    # `num_message_passing_steps` unshared interaction networks updating node
    # and edge latent features. Their inputs never contain globals, because
    # globals are consumed by the encoder.
    self._processor_networks = nn.ModuleList([
        InteractionNetwork(
            edge_model_fn=lambda: mlp_with_layer_norm(3 * latent_size),
            node_model_fn=lambda: mlp_with_layer_norm(2 * latent_size))
        for _ in range(num_message_passing_steps)
    ])

    # The decoder MLP decodes node latent features into the output size.
    self._decoder_network = build_mlp(latent_size, mlp_hidden_size,
                                      mlp_num_hidden_layers, output_size)

  def forward(self, input_graph: GraphsTuple) -> Tensor:
    """Forward pass of the learnable dynamics model."""
    latent_graph_0 = self._encode(input_graph)
    latent_graph_m = self._process(latent_graph_0)
    return self._decode(latent_graph_m)

  def _encode(self, input_graph: GraphsTuple) -> GraphsTuple:
    """Encodes the input graph features into a latent graph."""
    if input_graph.globals is not None:
      broadcasted_globals = broadcast_globals_to_nodes(input_graph)
      input_graph = replace(
          input_graph,
          nodes=torch.cat([input_graph.nodes, broadcasted_globals], dim=-1),
          globals=None)
    return self._encoder_network(input_graph)

  def _process(self, latent_graph_0: GraphsTuple) -> GraphsTuple:
    """Processes the latent graph with several steps of message passing."""
    latent_graph_prev_k = latent_graph_0
    latent_graph_k = latent_graph_0
    for processor_network_k in self._processor_networks:
      latent_graph_k = self._process_step(processor_network_k,
                                          latent_graph_prev_k)
      latent_graph_prev_k = latent_graph_k
    return latent_graph_k

  def _process_step(self, processor_network_k: nn.Module,
                    latent_graph_prev_k: GraphsTuple) -> GraphsTuple:
    """Single step of message passing with node/edge residual connections."""
    latent_graph_k = processor_network_k(latent_graph_prev_k)
    return replace(
        latent_graph_k,
        nodes=latent_graph_k.nodes + latent_graph_prev_k.nodes,
        edges=latent_graph_k.edges + latent_graph_prev_k.edges)

  def _decode(self, latent_graph: GraphsTuple) -> Tensor:
    """Decodes from the latent graph."""
    return self._decoder_network(latent_graph.nodes)
