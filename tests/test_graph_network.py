"""Tests for the PyTorch graph network."""

import torch

import graph_network


def _build_graph(num_nodes=6, num_edges=10, node_size=4, edge_size=3,
                 global_size=None, batch_size=2):
  torch.manual_seed(0)
  senders = torch.randint(0, num_nodes, (num_edges,))
  receivers = torch.randint(0, num_nodes, (num_edges,))
  n_node = torch.full((batch_size,), num_nodes // batch_size, dtype=torch.long)
  n_edge = torch.full((batch_size,), num_edges // batch_size, dtype=torch.long)
  return graph_network.GraphsTuple(
      nodes=torch.randn(num_nodes, node_size),
      edges=torch.randn(num_edges, edge_size),
      senders=senders,
      receivers=receivers,
      globals=(torch.randn(batch_size, global_size)
               if global_size is not None else None),
      n_node=n_node,
      n_edge=n_edge,
  )


def test_unsorted_segment_sum():
  data = torch.tensor([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
  segment_ids = torch.tensor([0, 2, 0])
  out = graph_network.unsorted_segment_sum(data, segment_ids, 3)
  expected = torch.tensor([[6.0, 8.0], [0.0, 0.0], [3.0, 4.0]])
  assert torch.allclose(out, expected)


def test_broadcast_globals():
  graph = _build_graph(num_nodes=6, num_edges=8, global_size=2, batch_size=2)
  nodes = graph_network.broadcast_globals_to_nodes(graph)
  edges = graph_network.broadcast_globals_to_edges(graph)
  assert nodes.shape == (6, 2)
  assert edges.shape == (8, 2)
  assert torch.equal(nodes[:3], graph.globals[0].expand(3, 2))
  assert torch.equal(edges[4:], graph.globals[1].expand(4, 2))


def test_encode_process_decode_shapes_and_gradients():
  graph = _build_graph(global_size=2)
  model = graph_network.EncodeProcessDecode(
      input_node_size=4,
      input_edge_size=3,
      latent_size=16,
      mlp_hidden_size=16,
      mlp_num_hidden_layers=2,
      num_message_passing_steps=3,
      output_size=2,
      global_size=2,
  )
  output = model(graph)
  assert output.shape == (6, 2)

  output.sum().backward()
  for parameter in model.parameters():
    assert parameter.grad is not None
    assert torch.isfinite(parameter.grad).all()


def test_zero_message_passing_steps():
  graph = _build_graph(global_size=None)
  model = graph_network.EncodeProcessDecode(
      input_node_size=4,
      input_edge_size=3,
      latent_size=8,
      mlp_hidden_size=8,
      mlp_num_hidden_layers=1,
      num_message_passing_steps=0,
      output_size=2,
  )
  assert model(graph).shape == (6, 2)
