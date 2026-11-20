"""Turns a window of particle positions into a `GraphsTuple`.

    >>> THIS IS THE FILE YOU ARE MEANT TO IMPLEMENT <<<

Everything here is deterministic feature engineering: no learnable parameters
(optional particle embedding aside). `_reference/graph_network.py` and
`_reference/learned_simulator.py` contain the original implementation if you
want to compare, but try writing it yourself first.

Why a graph at all?
-------------------
The simulator does not know which particles interact. We hand it a graph whose
edges mean "these two particles are close enough to push each other". The GNN
then learns the interaction rule from data.

Contract
--------
Input (already batched as a disjoint union, see `graphs.py`):

  position_sequence:      [N_total, T, dim]   T = INPUT_SEQUENCE_LENGTH = 6
  particle_types:         [N_total]
  n_particles_per_example:[B]
  connectivity_radius:    float, in the same units as positions
  boundaries:             [[low, high], ...] per dimension
  normalization_stats:    {"velocity": Stats, "context": Stats (optional)}
  particle_type_embedding: optional nn.Embedding, if you want it here

Output: a `GraphsTuple` with

  nodes:   [N_total, node_feature_size]
  edges:   [E_total, edge_feature_size]
  senders: [E_total]  long
  receivers: [E_total] long
  globals: [B, context_size] or None
  n_node:  [B]
  n_edge:  [B]

Suggested node features (WaterDrop 2D => 10 + 4 + 16 = 30):
  1. normalised velocity sequence, flattened over (T-1, dim):
       v = time_diff(position_sequence)                 # [N, T-1, dim]
       (v - vel_mean) / vel_std                          # broadcast over dim
       reshape to [N, (T-1) * dim]
  2. clipped distance to the lower/upper boundary of the box, divided by the
     connectivity radius and clamped to [-1, 1]:
       [x - low, high - x]                               # [N, 2 * dim]
  3. (optional) particle type embedding                # [N, embed_size]

Suggested edge features (=> dim + 1 = 3 in 2D):
  1. relative displacement between the two particles, divided by radius:
       (x[sender] - x[receiver]) / radius                # [E, dim]
  2. its norm, as a distance feature                    # [E, 1]

Connectivity:
  For every pair (i, j) with ||x_i - x_j|| <= radius add an edge. The original
  implementation uses a KD-tree (`scipy.spatial.cKDTree.query_ball_point`) and
  **keeps self edges** (i == i). Build each example separately, then offset
  senders/receivers by the number of particles in previous examples.

Common mistakes worth checking:
  - forgetting the per-example offset => messages leak between batch elements;
  - using the final position when computing velocity features;
  - normalising edges but forgetting to normalise nodes (or vice versa);
  - building edges with a loop over all pairs: correct but O(N^2), fine for
    learning, too slow for real datasets.
"""

from typing import Optional

import torch
from torch import nn

from ..graphs import GraphsTuple


def build_graph(
    position_sequence: torch.Tensor,
    particle_types: torch.Tensor,
    n_particles_per_example: torch.Tensor,
    *,
    connectivity_radius: float,
    boundaries,
    normalization_stats: dict,
    particle_type_embedding: Optional[nn.Module] = None,
    add_self_edges: bool = True,
) -> GraphsTuple:
  """Builds the input graph consumed by `model.network.EncodeProcessDecode`."""
  raise NotImplementedError(
      "Implement build_graph: connectivity + node/edge features. "
      "See the module docstring and _reference/ for a working version."
  )
