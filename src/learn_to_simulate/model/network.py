"""The learnable part: a graph network mapping a graph to accelerations.

    >>> THIS IS THE FILE YOU ARE MEANT TO IMPLEMENT <<<

A reference implementation lives in `_reference/graph_network.py`. Read it only
after trying to derive the shapes yourself.

Encode -> Process -> Decode
---------------------------
1. Encoder: independent MLPs on nodes and edges (no message passing yet).
   Input sizes are given to `__init__` as `input_node_size` /
   `input_edge_size`; output size is `latent_size`.
   If `graph.globals` is not None, concatenate the per-node broadcast of the
   globals to the node features *before* the encoder, then drop globals.

2. Processor: `num_message_passing_steps` interaction networks, each one:
     edge_input  = [edges, nodes[senders], nodes[receivers]]   # 3 * latent
     edges'      = edge_mlp(edge_input)
     aggregated  = segment_sum(edges', receivers, num_nodes)   # scatter-add
     node_input  = [nodes, aggregated]                         # 2 * latent
     nodes'      = node_mlp(node_input)
     then add a residual connection: nodes += nodes_prev, edges += edges_prev.
   Different steps have independent weights (not shared).

3. Decoder: an MLP on the final node latents producing `output_size` numbers
   per particle (here: the acceleration in each spatial dimension).

Why the residual connection matters:
  without it, 10 stacked MLPs tend to destroy the information that is already
  in the latents; the paper's model trains much better with `x + f(x)`.

Useful helpers already provided in `learn_to_simulate.graphs`:
  - `segment_sum(data, receivers, num_nodes)` for aggregation;
  - `broadcast_globals_to_nodes(graph)` for the encoder.
"""

import torch
from torch import nn

from ..graphs import GraphsTuple


class EncodeProcessDecode(nn.Module):
  """Graph network returning `[N_total, output_size]` per-particle outputs."""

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
    super().__init__()
    self._latent_size = latent_size
    self._mlp_hidden_size = mlp_hidden_size
    self._mlp_num_hidden_layers = mlp_num_hidden_layers
    self._num_message_passing_steps = num_message_passing_steps
    self._output_size = output_size
    self._global_size = global_size
    # TODO: define self._encoder_network, self._processor_networks and
    # self._decoder_network here.

  def forward(self, graph: GraphsTuple) -> torch.Tensor:
    """Maps a graph to per-node outputs of size `output_size`."""
    raise NotImplementedError(
        "Implement encode -> process -> decode. "
        "See the module docstring and _reference/graph_network.py."
    )
