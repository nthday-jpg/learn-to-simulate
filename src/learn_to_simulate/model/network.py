import torch
from torch import nn

from ..graphs import GraphsTuple, segment_sum

class MLP(nn.Module):
  def __init__(
      self,
      input_size: int,
      output_size: int,
      hidden_size: int,
      num_hidden_layers: int,
      with_layer_norm: bool = True
  ):
    super().__init__()
    self._network = nn.Sequential()
    self._network.add_module("input_layer", nn.Linear(input_size, hidden_size))
    self._network.add_module("input_activation", nn.ReLU())
    for i in range(num_hidden_layers):
      self._network.add_module(
          f"hidden_layer_{i}", nn.Linear(hidden_size, hidden_size)
      )
      self._network.add_module(f"hidden_activation_{i}", nn.ReLU())
    self._network.add_module("output_layer", nn.Linear(hidden_size, output_size))
    if (with_layer_norm):
        self._network.add_module("layer_norm", nn.LayerNorm(output_size, eps=1e-6))

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    return self._network(x)

class GraphIndependent(nn.Module):
  def __init__(
      self,
      input_node_size: int,
      input_edge_size: int,
      output_size: int,
      mlp_hidden_size: int,
      mlp_num_hidden_layers: int,
      with_layer_norm: bool = True
  ):
    super().__init__()
    self._node_encoder = MLP(
        input_size=input_node_size,
        output_size=output_size,
        hidden_size=mlp_hidden_size,
        num_hidden_layers=mlp_num_hidden_layers,
        with_layer_norm=with_layer_norm
    )
    self._edge_encoder = MLP(
        input_size=input_edge_size,
        output_size=output_size,
        hidden_size=mlp_hidden_size,
        num_hidden_layers=mlp_num_hidden_layers,
        with_layer_norm=with_layer_norm
    )

  def forward(self, graph: GraphsTuple) -> torch.Tensor:
    lifted_nodes = self._node_encoder(graph.nodes)
    lifted_edges = self._edge_encoder(graph.edges)
    return GraphsTuple(
        nodes=lifted_nodes,
        edges=lifted_edges,
        globals=graph.globals,
        receivers=graph.receivers,
        senders=graph.senders,
        n_node=graph.n_node,
        n_edge=graph.n_edge,
    )

class InteractionNetwork(nn.Module):
  def __init__(
      self,
        input_node_size: int,
        input_edge_size: int,
        output_size: int,
        mlp_hidden_size: int,
        mlp_num_hidden_layers: int,
  ):
    super().__init__()
    self._edge_update = MLP(
        input_size=2 * input_node_size + input_edge_size,
        output_size=input_edge_size,
        hidden_size=mlp_hidden_size,
        num_hidden_layers=mlp_num_hidden_layers,
    )
    self._node_update = MLP(
        input_size=input_node_size + input_edge_size,
        output_size=output_size,
        hidden_size=mlp_hidden_size,
        num_hidden_layers=mlp_num_hidden_layers,
    )

  def forward(self, graph: GraphsTuple) -> torch.Tensor:
    senders = graph.senders
    receivers = graph.receivers

    message_inputs = torch.cat([graph.nodes[senders], 
                                graph.nodes[receivers], 
                                graph.edges], 
                                dim=-1) # Shape [N_edges, 2 * node_size + edge_size]

    messages = self._edge_update(message_inputs) # Shape [N_edges, output_size]

    aggregated_messages = segment_sum(
        messages, receivers, graph.nodes.size(0)
    ) # Shape [N_nodes, output_size]

    updated_node =  self._node_update(torch.cat([graph.nodes, aggregated_messages], dim=-1))

    return GraphsTuple(
        nodes=updated_node,
        edges=messages,
        globals=graph.globals,
        receivers=graph.receivers,
        senders=graph.senders,
        n_node=graph.n_node,
        n_edge=graph.n_edge,
    )

class EncodeProcessDecode(nn.Module):
    """Graph network returning `[N_total, output_size]` per-particle outputs."""
    def __init__(
        self,
        input_node_size: int,
        input_edge_size: int,
        latent_size: int,
        output_size: int,
        mlp_hidden_size: int,
        mlp_num_hidden_layers: int,
        num_processing_steps: int,
    ):
        super().__init__()
        self._encoder = GraphIndependent(
            input_node_size=input_node_size,
            input_edge_size=input_edge_size,
            output_size=latent_size,
            mlp_hidden_size=mlp_hidden_size,
            mlp_num_hidden_layers=mlp_num_hidden_layers,
        )
        self._core = InteractionNetwork(
            input_node_size=latent_size,
            input_edge_size=latent_size,
            output_size=latent_size,
            mlp_hidden_size=mlp_hidden_size,
            mlp_num_hidden_layers=mlp_num_hidden_layers,
        )
        self._decoder = GraphIndependent(
            input_node_size=latent_size,
            input_edge_size=latent_size,
            output_size=output_size,
            mlp_hidden_size=mlp_hidden_size,
            mlp_num_hidden_layers=mlp_num_hidden_layers,
            with_layer_norm=False
        )
        self._num_processing_steps = num_processing_steps
    
    def forward(self, graph: GraphsTuple) -> torch.Tensor:
        graph = self._encoder(graph)
        for _ in range(self._num_processing_steps):
            residual_graph = self._core(graph)
            graph = GraphsTuple(
                nodes=graph.nodes + residual_graph.nodes,
                edges=graph.edges + residual_graph.edges,
                globals=graph.globals,
                receivers=graph.receivers,
                senders=graph.senders,
                n_node=graph.n_node,
                n_edge=graph.n_edge,
            )
        graph = self._decoder(graph)
        return graph.nodes