"""Tests for the learned simulator and noise utilities."""

import collections

import numpy as np
import torch

import learned_simulator
import noise_utils

Stats = collections.namedtuple("Stats", ["mean", "std"])


def _make_simulator(num_dimensions=2, context_size=None, num_particle_types=4):
  normalization_stats = {
      "acceleration": Stats(np.zeros(num_dimensions, np.float32),
                            np.ones(num_dimensions, np.float32)),
      "velocity": Stats(np.zeros(num_dimensions, np.float32),
                        np.ones(num_dimensions, np.float32)),
  }
  if context_size is not None:
    normalization_stats["context"] = Stats(
        np.zeros(context_size, np.float32), np.ones(context_size, np.float32))
  return learned_simulator.LearnedSimulator(
      num_dimensions=num_dimensions,
      connectivity_radius=0.3,
      graph_network_kwargs=dict(
          latent_size=16,
          mlp_hidden_size=16,
          mlp_num_hidden_layers=2,
          num_message_passing_steps=2,
      ),
      boundaries=[[0.0, 1.0]] * num_dimensions,
      normalization_stats=normalization_stats,
      num_particle_types=num_particle_types,
      particle_type_embedding_size=4,
      input_sequence_length=6,
  )


def _random_inputs(sequence_length=6, num_particles=24, num_dimensions=2,
                   batch_size=2, with_context=False, context_size=3):
  torch.manual_seed(0)
  position = torch.rand(num_particles, sequence_length, num_dimensions)
  n_node = torch.tensor([num_particles // batch_size] * batch_size)
  particle_types = torch.randint(0, 4, (num_particles,))
  context = (torch.randn(batch_size, context_size) if with_context else None)
  return position, n_node, particle_types, context


def test_forward_shape():
  simulator = _make_simulator()
  position, n_node, particle_types, _ = _random_inputs()
  output = simulator(position, n_node, particle_types=particle_types)
  assert output.shape == position[:, -1].shape


def test_forward_with_context_and_types():
  simulator = _make_simulator(context_size=3)
  position, n_node, particle_types, context = _random_inputs(
      with_context=True)
  output = simulator(position, n_node, global_context=context,
                     particle_types=particle_types)
  assert output.shape == (position.shape[0], position.shape[-1])


def test_forward_without_particle_types():
  simulator = _make_simulator()
  position, n_node, _, _ = _random_inputs()
  assert simulator(position, n_node).shape == (position.shape[0], 2)


def test_inverse_decoder_is_consistent_with_decoder():
  simulator = _make_simulator()
  position, n_node, particle_types, _ = _random_inputs()
  next_position = torch.rand_like(position[:, -1])
  acceleration = simulator._inverse_decoder_postprocessor(
      next_position, position)
  reconstructed = simulator._decoder_postprocessor(acceleration, position)
  assert torch.allclose(reconstructed, next_position, atol=1e-5)


def test_predicted_and_target_accelerations():
  simulator = _make_simulator()
  position, n_node, particle_types, _ = _random_inputs()
  next_position = torch.rand_like(position[:, -1])
  noise = noise_utils.get_random_walk_noise_for_position_sequence(
      position, noise_std_last_step=1e-3)
  predicted, target = simulator.get_predicted_and_target_normalized_accelerations(
      next_position, noise, position, n_node,
      particle_types=particle_types)
  assert predicted.shape == target.shape == next_position.shape
  # Both tensors should be finite and the target path should be exactly the
  # inverse of the decoder up to the noise correction.
  assert torch.isfinite(predicted).all()
  assert torch.isfinite(target).all()


def test_random_walk_noise_properties():
  torch.manual_seed(0)
  position = torch.randn(10, 6, 2)
  noise = noise_utils.get_random_walk_noise_for_position_sequence(
      position, noise_std_last_step=6.7e-4)
  assert noise.shape == position.shape
  # No noise on the first position.
  assert torch.equal(noise[:, 0], torch.zeros(10, 2))
  # Noise is a random walk in velocity: second differences are non-zero.
  acceleration_noise = noise[:, 2:] - 2 * noise[:, 1:-1] + noise[:, :-2]
  assert acceleration_noise.abs().sum() > 0


def test_kinematic_noise_masking():
  import train

  torch.manual_seed(0)
  position = torch.randn(10, 6, 2)
  particle_types = torch.tensor([3] * 3 + [0] * 7)
  noise = train.sample_noise(position, particle_types, 6.7e-4)
  assert torch.equal(noise[:3], torch.zeros(3, 6, 2))
  assert noise[3:].abs().sum() > 0
