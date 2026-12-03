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

from .reading_utils import parse_serialized_simulation_example, TFRecordDataset


def read_metadata(data_path: str) -> dict:
  with open(os.path.join(data_path, "metadata.json"), "rt") as fp:
    return json.loads(fp.read())


def _prepare_one_step_window(example, metadata, window_start, window_length,
                             device):
  context, features = parse_serialized_simulation_example(
      example, metadata)

  # [sequence_length, num_particles, dim] -> [num_particles, window, dim]
  position = features["position"][window_start:window_start + window_length]
  position = np.transpose(position, (1, 0, 2))
  target_position = position[:, -1]

  sample = {
      "position": torch.from_numpy(
          np.ascontiguousarray(position[:, :-1])).to(device),
      "target_position": torch.from_numpy(
          np.ascontiguousarray(target_position)).to(device),
      "particle_type": torch.from_numpy(
          np.ascontiguousarray(context["particle_type"])).to(device),
  }
  if "step_context" in features:
    # Take the penultimate global context, since the final one is the target.
    sample["step_context"] = torch.from_numpy(np.ascontiguousarray(
        features["step_context"][window_start + window_length - 2])).to(device)
  return sample


class OneStepDataset(Dataset):
  """Splits trajectories into input/target chunks of `input_sequence_length`."""

  def __init__(self, data_path: str, split: str, metadata: dict,
               input_sequence_length: int,
               device: torch.device = torch.device("cpu")):
    if input_sequence_length < 1:
      raise ValueError("input_sequence_length must be at least 1.")
    self._metadata = metadata
    self._tfrecord = TFRecordDataset(
        os.path.join(data_path, f"{split}.tfrecord"))
    self._window_length = input_sequence_length + 1
    trajectory_length = metadata["sequence_length"] + 1
    self._windows_per_trajectory = trajectory_length - self._window_length + 1
    if self._windows_per_trajectory <= 0:
      raise ValueError("Dataset trajectories are too short for the input "
                       "sequence length.")
    self._device = device

  def __len__(self) -> int:
    return len(self._tfrecord) * self._windows_per_trajectory

  def __getitem__(self, index: int) -> dict:
    trajectory_index, window_index = divmod(index,
                                            self._windows_per_trajectory)
    example = self._tfrecord[trajectory_index]
    return _prepare_one_step_window(example, self._metadata, window_index,
                                    self._window_length, self._device)


class RolloutDataset(Dataset):
  """Returns full trajectories for rollout evaluation."""

  def __init__(self, data_path: str, split: str, metadata: dict,
               device: torch.device = torch.device("cpu")):
    self._metadata = metadata
    self._tfrecord = TFRecordDataset(
        os.path.join(data_path, f"{split}.tfrecord"))
    self._device = device

  def __len__(self) -> int:
    return len(self._tfrecord)

  def __getitem__(self, index: int) -> dict:
    example = self._tfrecord[index]
    context, features = parse_serialized_simulation_example(
        example, self._metadata)
    position = np.transpose(features["position"], (1, 0, 2))
    # Drop the final frame: it is the target for the last one-step prediction
    # and is not part of the rollout input/target trajectory.
    position = position[:, :-1]
    sample = {
        "position": torch.from_numpy(
            np.ascontiguousarray(position)).to(self._device),
        "particle_type": torch.from_numpy(
            np.ascontiguousarray(context["particle_type"])).to(self._device),
        "n_particles_per_example": torch.tensor(
            [position.shape[0]], dtype=torch.long, device=self._device),
    }
    if "step_context" in features:
      sample["step_context"] = torch.from_numpy(
          np.ascontiguousarray(features["step_context"])).to(self._device)
    return sample


def collate_one_step(samples: List[dict]) -> dict:
  """Batches graphs by concatenating particles along the leading axis."""
  device = samples[0]["position"].device
  batch = {
      "position": torch.cat([s["position"] for s in samples], dim=0),
      "target_position": torch.cat([s["target_position"] for s in samples],
                                   dim=0),
      "particle_type": torch.cat([s["particle_type"] for s in samples], dim=0),
      "n_particles_per_example": torch.tensor(
          [s["position"].shape[0] for s in samples], dtype=torch.long,
          device=device),
  }
  if "step_context" in samples[0]:
    batch["step_context"] = torch.stack([s["step_context"] for s in samples],
                                        dim=0)
  return batch


def get_one_step_dataset(data_path: str, split: str,
                         input_sequence_length: int,
                         metadata: Optional[dict] = None,
                         device: torch.device = torch.device("cpu"),
                         ) -> OneStepDataset:
  metadata = metadata or read_metadata(data_path)
  return OneStepDataset(data_path, split, metadata, input_sequence_length,
                        device)


def get_rollout_dataset(data_path: str, split: str,
                        metadata: Optional[dict] = None,
                        device: torch.device = torch.device("cpu"),
                        ) -> RolloutDataset:
  metadata = metadata or read_metadata(data_path)
  return RolloutDataset(data_path, split, metadata, device)
