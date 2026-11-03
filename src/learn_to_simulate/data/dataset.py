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
"""PyTorch datasets for the Learning to Simulate TFRecord files."""

import json
import os
from typing import List, Optional

import numpy as np
import torch
from torch.utils.data import Dataset

from .reading_utils import parse_serialized_simulation_example
from ..config import INPUT_SEQUENCE_LENGTH, WINDOW_LENGTH


def read_metadata(data_path: str) -> dict:
  with open(os.path.join(data_path, "metadata.json"), "rt") as fp:
    return json.loads(fp.read())


def _prepare_one_step_window(example, metadata, window_start):
  context, features = parse_serialized_simulation_example(
      example, metadata)

  window_length = WINDOW_LENGTH
  # [sequence_length, num_particles, dim] -> [num_particles, window, dim]
  position = features["position"][window_start:window_start + window_length]
  position = np.transpose(position, (1, 0, 2))
  target_position = position[:, -1]

  sample = {
      "position": torch.from_numpy(np.ascontiguousarray(position[:, :-1])),
      "target_position": torch.from_numpy(
          np.ascontiguousarray(target_position)),
      "particle_type": torch.from_numpy(
          np.ascontiguousarray(context["particle_type"])),
  }
  if "step_context" in features:
    # Take the penultimate global context, since the final one is the target.
    sample["step_context"] = torch.from_numpy(np.ascontiguousarray(
        features["step_context"][window_start + window_length - 2]))
  return sample


class OneStepDataset(Dataset):
  """Splits trajectories into input/target chunks of `WINDOW_LENGTH` steps."""

  def __init__(self, data_path: str, split: str, metadata: dict):
    self._metadata = metadata
    self._tfrecord = reading_utils.TFRecordDataset(
        os.path.join(data_path, f"{split}.tfrecord"))
    trajectory_length = metadata["sequence_length"] + 1
    self._windows_per_trajectory = trajectory_length - WINDOW_LENGTH + 1
    if self._windows_per_trajectory <= 0:
      raise ValueError("Dataset trajectories are too short for the input "
                       "sequence length.")

  def __len__(self) -> int:
    return len(self._tfrecord) * self._windows_per_trajectory

  def __getitem__(self, index: int) -> dict:
    trajectory_index, window_index = divmod(index,
                                            self._windows_per_trajectory)
    example = self._tfrecord[trajectory_index]
    return _prepare_one_step_window(example, self._metadata, window_index)


class RolloutDataset(Dataset):
  """Returns full trajectories for rollout evaluation."""

  def __init__(self, data_path: str, split: str, metadata: dict):
    self._metadata = metadata
    self._tfrecord = reading_utils.TFRecordDataset(
        os.path.join(data_path, f"{split}.tfrecord"))

  def __len__(self) -> int:
    return len(self._tfrecord)

  def __getitem__(self, index: int) -> dict:
    example = self._tfrecord[index]
    context, features = reading_utils.parse_serialized_simulation_example(
        example, self._metadata)
    position = np.transpose(features["position"], (1, 0, 2))
    # Drop the final frame: it is the target for the last one-step prediction
    # and is not part of the rollout input/target trajectory.
    position = position[:, :-1]
    sample = {
        "position": torch.from_numpy(np.ascontiguousarray(position)),
        "particle_type": torch.from_numpy(
            np.ascontiguousarray(context["particle_type"])),
        "n_particles_per_example": torch.tensor([position.shape[0]],
                                                dtype=torch.long),
    }
    if "step_context" in features:
      sample["step_context"] = torch.from_numpy(
          np.ascontiguousarray(features["step_context"]))
    return sample


def collate_one_step(samples: List[dict]) -> dict:
  """Batches graphs by concatenating particles along the leading axis."""
  batch = {
      "position": torch.cat([s["position"] for s in samples], dim=0),
      "target_position": torch.cat([s["target_position"] for s in samples],
                                   dim=0),
      "particle_type": torch.cat([s["particle_type"] for s in samples], dim=0),
      "n_particles_per_example": torch.tensor(
          [s["position"].shape[0] for s in samples], dtype=torch.long),
  }
  if "step_context" in samples[0]:
    batch["step_context"] = torch.stack([s["step_context"] for s in samples],
                                        dim=0)
  return batch


def get_one_step_dataset(data_path: str, split: str,
                         metadata: Optional[dict] = None) -> OneStepDataset:
  metadata = metadata or read_metadata(data_path)
  return OneStepDataset(data_path, split, metadata)


def get_rollout_dataset(data_path: str, split: str,
                        metadata: Optional[dict] = None) -> RolloutDataset:
  metadata = metadata or read_metadata(data_path)
  return RolloutDataset(data_path, split, metadata)
