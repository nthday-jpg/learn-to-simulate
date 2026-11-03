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

"""Example script accompanying ICML 2020 submission.

   "Learning to Simulate Complex Physics with Graph Networks"

   Alvaro Sanchez-Gonzalez*, Jonathan Godwin*, Tobias Pfaff*, Rex Ying,
   Jure Leskovec, Peter W. Battaglia

   https://arxiv.org/abs/2002.09405

PyTorch port of the original TensorFlow 1 demo.

Here we provide the utility function `sample_random_position_sequence()` which
returns a sequence of positions for a variable number of particles, similar to
what a real dataset would provide, and connect the model to it, in both,
single step inference and training mode.
"""

import argparse
import collections
import time

import numpy as np
import torch

from learn_to_simulate.model.learned_simulator import LearnedSimulator
from learn_to_simulate.model import noise_utils
from learn_to_simulate.training.device_utils import resolve_device

INPUT_SEQUENCE_LENGTH = 6
SEQUENCE_LENGTH = INPUT_SEQUENCE_LENGTH + 1  # Add one target position.
NUM_DIMENSIONS = 3
NUM_PARTICLE_TYPES = 6
BATCH_SIZE = 5
GLOBAL_CONTEXT_SIZE = 6

Stats = collections.namedtuple("Stats", ["mean", "std"])

DUMMY_STATS = Stats(
    mean=np.zeros([NUM_DIMENSIONS], dtype=np.float32),
    std=np.ones([NUM_DIMENSIONS], dtype=np.float32))
DUMMY_CONTEXT_STATS = Stats(
    mean=np.zeros([GLOBAL_CONTEXT_SIZE], dtype=np.float32),
    std=np.ones([GLOBAL_CONTEXT_SIZE], dtype=np.float32))
DUMMY_BOUNDARIES = [(-1.0, 1.0)] * NUM_DIMENSIONS


def sample_random_position_sequence(max_particles=300, device="cpu"):
  """Returns mock data mimicking the input features collected by the encoder."""
  num_particles = int(torch.randint(50, max_particles + 1, ()).item())
  position_sequence = torch.randn(
      [num_particles, SEQUENCE_LENGTH, NUM_DIMENSIONS], device=device)
  return position_sequence, num_particles


def main(argv=None):
  parser = argparse.ArgumentParser(description="Learned simulator demo.")
  parser.add_argument("--batch_size", type=int, default=BATCH_SIZE)
  parser.add_argument("--max_particles", type=int, default=300)
  parser.add_argument("--seed", type=int, default=0)
  args = parser.parse_args(argv)

  device = resolve_device()
  torch.manual_seed(args.seed)
  print(f"Using device: {device}")

  # Build the model.
  learnable_model = LearnedSimulator(
      num_dimensions=NUM_DIMENSIONS,
      connectivity_radius=0.05,
      graph_network_kwargs=dict(
          latent_size=128,
          mlp_hidden_size=128,
          mlp_num_hidden_layers=2,
          num_message_passing_steps=10,
      ),
      boundaries=DUMMY_BOUNDARIES,
      normalization_stats={
          "acceleration": DUMMY_STATS,
          "velocity": DUMMY_STATS,
          "context": DUMMY_CONTEXT_STATS,
      },
      num_particle_types=NUM_PARTICLE_TYPES,
      particle_type_embedding_size=16,
      input_sequence_length=INPUT_SEQUENCE_LENGTH,
  ).to(device)

  # Sample a batch of particle sequences with shape:
  # [TOTAL_NUM_PARTICLES, SEQUENCE_LENGTH, NUM_DIMENSIONS]
  sampled_position_sequences = [
      sample_random_position_sequence(args.max_particles, device)
      for _ in range(args.batch_size)
  ]
  position_sequence_batch = torch.cat(
      [seq for seq, _ in sampled_position_sequences], dim=0)

  # Count how many particles are present in each element in the batch.
  # [BATCH_SIZE]
  n_particles_per_example = torch.tensor(
      [n for _, n in sampled_position_sequences], dtype=torch.long,
      device=device)

  # Sample particle types. [TOTAL_NUM_PARTICLES]
  particle_types = torch.randint(
      0, NUM_PARTICLE_TYPES, [position_sequence_batch.shape[0]],
      device=device)

  # Sample global context. [BATCH_SIZE, GLOBAL_CONTEXT_SIZE]
  global_context = torch.rand(
      [args.batch_size, GLOBAL_CONTEXT_SIZE], device=device) * 2 - 1

  # Separate input sequence from target sequence.
  input_position_sequence = position_sequence_batch[:, :-1]
  target_next_position = position_sequence_batch[:, -1]

  start = time.time()
  with torch.no_grad():
    # Single step of inference with the model to predict next position for each
    # particle [TOTAL_NUM_PARTICLES, NUM_DIMENSIONS].
    predicted_next_position = learnable_model(
        input_position_sequence, n_particles_per_example, global_context,
        particle_types)
  print(f"Per-particle output shape: {tuple(predicted_next_position.shape)}")
  print(f"Per-particle output (first 3 rows):\n"
        f"{predicted_next_position[:3]}")
  print(f"Inference time: {time.time() - start:.2f}s")

  # Obtaining predicted and target normalized accelerations for training.
  position_sequence_noise = (
      noise_utils.get_random_walk_noise_for_position_sequence(
          input_position_sequence, noise_std_last_step=6.7e-4))

  # Both with shape [TOTAL_NUM_PARTICLES, NUM_DIMENSIONS]
  predicted_normalized_acceleration, target_normalized_acceleration = (
      learnable_model.get_predicted_and_target_normalized_accelerations(
          target_next_position, position_sequence_noise,
          input_position_sequence, n_particles_per_example, global_context,
          particle_types))
  loss = torch.mean(
      (predicted_normalized_acceleration - target_normalized_acceleration) ** 2)
  loss.backward()

  num_params = sum(p.numel() for p in learnable_model.parameters())
  num_grads = sum(p.grad.numel() for p in learnable_model.parameters()
                  if p.grad is not None)
  print(f"Predicted norm. acceleration shape: "
        f"{tuple(predicted_normalized_acceleration.shape)}")
  print(f"Target norm. acceleration shape: "
        f"{tuple(target_normalized_acceleration.shape)}")
  print(f"Loss (MSE): {loss.item():.6f}")
  print(f"Model parameters: {num_params:,}; "
        f"parameters with gradients: {num_grads:,}")


if __name__ == "__main__":
  main()
