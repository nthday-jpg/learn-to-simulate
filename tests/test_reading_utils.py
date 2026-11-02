"""Tests for TFRecord/SequenceExample parsing and the dataset wrappers."""

import numpy as np
import pytest
import torch

import dataset
import reading_utils
from helpers import make_sequence_example, write_tfrecord


def test_parse_sequence_example(tmp_path):
  num_particles, sequence_length, dim = 7, 10, 2
  particle_types = np.arange(num_particles)
  record = make_sequence_example(num_particles, sequence_length, dim,
                                 particle_types)
  path = tmp_path / "sample.tfrecord"
  write_tfrecord(path, [record])

  metadata = {
      "sequence_length": sequence_length,
      "dim": dim,
  }
  tfrecord = reading_utils.TFRecordDataset(path)
  assert len(tfrecord) == 1
  assert tfrecord[0] == record

  context, features = reading_utils.parse_serialized_simulation_example(
      tfrecord[0], metadata)
  assert features["position"].shape == (sequence_length + 1, num_particles,
                                        dim)
  assert np.array_equal(context["particle_type"], particle_types)
  assert "step_context" not in features


def test_parse_with_global_context(tmp_path):
  num_particles, sequence_length, dim = 5, 8, 2
  context_value = [0.5, -1.0, 2.0]
  record = make_sequence_example(
      num_particles, sequence_length, dim, np.zeros(num_particles, np.int64),
      context=context_value)
  path = tmp_path / "context.tfrecord"
  write_tfrecord(path, [record])

  metadata = {
      "sequence_length": sequence_length,
      "dim": dim,
      "context_mean": [0.0] * 3,
      "context_std": [1.0] * 3,
  }
  _, features = reading_utils.parse_serialized_simulation_example(
      record, metadata)
  assert features["step_context"].shape == (sequence_length + 1, 3)
  assert np.allclose(features["step_context"][0], context_value)


def test_tfrecord_random_access(tmp_path):
  records = [bytes([i]) * (i + 1) for i in range(5)]
  path = tmp_path / "records.tfrecord"
  write_tfrecord(path, records)
  tfrecord = reading_utils.TFRecordDataset(path)
  assert len(tfrecord) == len(records)
  assert [tfrecord[i] for i in range(len(records))] == records


def test_split_trajectory():
  sequence_length, num_particles, dim = 10, 4, 2
  features = {
      "position": np.random.default_rng(0).random(
          (sequence_length + 1, num_particles, dim), dtype=np.float32),
  }
  context = {"particle_type": np.zeros(num_particles, dtype=np.int64)}
  windows = reading_utils.split_trajectory(context, features, window_length=7)
  # (sequence_length + 1) - window_length + 1 windows.
  assert windows["position"].shape == (5, 7, num_particles, dim)
  assert windows["particle_type"].shape == (5, num_particles)


def test_dataset_windows_and_collate(synthetic_dataset):
  metadata = dataset.read_metadata(str(synthetic_dataset))
  train_dataset = dataset.OneStepDataset(
      str(synthetic_dataset), "train", metadata)
  # sequence_length=12 by default -> 7 windows per trajectory.
  assert len(train_dataset) == 7

  sample = train_dataset[0]
  assert sample["position"].shape == (20, 6, 2)
  assert sample["target_position"].shape == (20, 2)
  assert sample["particle_type"].shape == (20,)

  batch = dataset.collate_one_step([sample, train_dataset[1]])
  assert batch["position"].shape == (40, 6, 2)
  assert batch["n_particles_per_example"].tolist() == [20, 20]
  assert batch["target_position"].shape == (40, 2)


def test_rollout_dataset_drops_target_frame(synthetic_dataset):
  metadata = dataset.read_metadata(str(synthetic_dataset))
  rollout_dataset = dataset.RolloutDataset(
      str(synthetic_dataset), "test", metadata)
  sample = rollout_dataset[0]
  # sequence_length + 1 frames, minus the final target frame.
  assert sample["position"].shape == (20, 12, 2)
  assert sample["n_particles_per_example"].tolist() == [20]


@pytest.mark.parametrize("split", ["train", "valid", "test"])
def test_all_splits_readable(synthetic_dataset, split):
  metadata = dataset.read_metadata(str(synthetic_dataset))
  ds = dataset.OneStepDataset(str(synthetic_dataset), split, metadata)
  assert isinstance(ds[0]["position"], torch.Tensor)
