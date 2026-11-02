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
"""Utilities for reading open sourced Learning Complex Physics data.

The original implementation used `tf.io.parse_single_sequence_example`.  To
avoid a TensorFlow dependency this module contains a small TFRecord reader and
a minimal protobuf decoder for `tf.train.SequenceExample`-shaped messages.  It
only supports the feature types used by these datasets (`bytes_list`,
`float_list` and `int64_list`).
"""

import struct
from typing import Dict, Iterator, List, Tuple

import numpy as np

# Protobuf wire types.
_VARINT = 0
_FIXED64 = 1
_LENGTH_DELIMITED = 2
_FIXED32 = 5


def _read_varint(buf: bytes, pos: int) -> Tuple[int, int]:
  result = 0
  shift = 0
  while True:
    if pos >= len(buf):
      raise ValueError("Truncated varint.")
    byte = buf[pos]
    pos += 1
    result |= (byte & 0x7F) << shift
    if not byte & 0x80:
      return result, pos
    shift += 7
    if shift > 63:
      raise ValueError("Varint too long.")


def _iter_fields(buf: bytes) -> Iterator[Tuple[int, int, object]]:
  """Yields `(field_number, wire_type, value)` for a protobuf message."""
  pos = 0
  end = len(buf)
  while pos < end:
    key, pos = _read_varint(buf, pos)
    field_number, wire_type = key >> 3, key & 0x7

    if wire_type == _VARINT:
      value, pos = _read_varint(buf, pos)
    elif wire_type == _FIXED64:
      value = buf[pos:pos + 8]
      pos += 8
    elif wire_type == _LENGTH_DELIMITED:
      length, pos = _read_varint(buf, pos)
      value = buf[pos:pos + length]
      pos += length
    elif wire_type == _FIXED32:
      value = buf[pos:pos + 4]
      pos += 4
    else:
      raise ValueError(f"Unsupported protobuf wire type: {wire_type}")

    if pos > end:
      raise ValueError("Truncated protobuf message.")
    yield field_number, wire_type, value


def _parse_packed_varints(buf: bytes) -> List[int]:
  values = []
  pos = 0
  while pos < len(buf):
    value, pos = _read_varint(buf, pos)
    values.append(value)
  return values


def _parse_feature(buf: bytes) -> Tuple[str, list]:
  """Parses a `tf.train.Feature` message into `(kind, values)`."""
  for field_number, _, value in _iter_fields(buf):
    if field_number == 1:  # bytes_list
      values = []
      for inner_field, _, inner_value in _iter_fields(value):
        if inner_field == 1:
          values.append(inner_value)
      return "bytes", values
    if field_number == 2:  # float_list
      values = []
      for inner_field, wire_type, inner_value in _iter_fields(value):
        if inner_field != 1:
          continue
        if wire_type == _LENGTH_DELIMITED:
          values.extend(struct.unpack(f"<{len(inner_value) // 4}f",
                                      inner_value))
        else:  # unpacked fixed32
          values.extend(struct.unpack("<f", inner_value))
      return "float", values
    if field_number == 3:  # int64_list
      values = []
      for inner_field, wire_type, inner_value in _iter_fields(value):
        if inner_field != 1:
          continue
        if wire_type == _LENGTH_DELIMITED:
          values.extend(_parse_packed_varints(inner_value))
        else:
          values.append(inner_value)
      return "int", values
  return "bytes", []


def _parse_features(buf: bytes) -> Dict[str, Tuple[str, list]]:
  """Parses a `tf.train.Features` (or `FeatureLists`) map."""
  features = {}
  for field_number, _, entry in _iter_fields(buf):
    if field_number != 1:
      continue
    key = None
    value = ("bytes", [])
    for inner_field, _, inner_value in _iter_fields(entry):
      if inner_field == 1:
        key = inner_value.decode("utf-8")
      elif inner_field == 2:
        value = _parse_feature(inner_value)
    if key is not None:
      features[key] = value
  return features


def parse_sequence_example(example_proto: bytes) -> Tuple[dict, Dict[str, list]]:
  """Parses a serialized `tf.train.SequenceExample`.

  Args:
    example_proto: Serialized `tf.train.SequenceExample`.

  Returns:
    A tuple `(context, feature_lists)`. `context` maps feature names to
    `(kind, values)` tuples. `feature_lists` maps feature names to a list of
    `(kind, values)` tuples, one per timestep.
  """
  context = {}
  feature_lists = {}
  for field_number, _, value in _iter_fields(example_proto):
    if field_number == 1:  # context: Features
      context = _parse_features(value)
    elif field_number == 2:  # feature_lists: FeatureLists
      for inner_field, _, entry in _iter_fields(value):
        if inner_field != 1:
          continue
        key = None
        steps = []
        for entry_field, _, entry_value in _iter_fields(entry):
          if entry_field == 1:
            key = entry_value.decode("utf-8")
          elif entry_field == 2:  # FeatureList
            for list_field, _, feature in _iter_fields(entry_value):
              if list_field == 1:
                steps.append(_parse_feature(feature))
        if key is not None:
          feature_lists[key] = steps
  return context, feature_lists


def _decode_bytes(value: bytes, dtype) -> np.ndarray:
  return np.frombuffer(value, dtype=dtype)


def parse_serialized_simulation_example(example_proto, metadata):
  """Parses a serialized simulation tf.SequenceExample.

  Args:
    example_proto: A string/bytes encoding of the tf.SequenceExample proto.
    metadata: A dict of metadata for the dataset.

  Returns:
    context: A dict, with features that do not vary over the trajectory.
    parsed_features: A dict of numpy arrays representing the parsed examples
      across time, where axis zero is the time axis.
  """
  if isinstance(example_proto, np.ndarray):
    example_proto = example_proto.tobytes()
  context, feature_lists = parse_sequence_example(bytes(example_proto))

  parsed_features = {}
  for feature_key, steps in feature_lists.items():
    if feature_key == "step_context" and "context_mean" not in metadata:
      # As in the original `tf.io.parse_single_sequence_example` setup, only
      # parse the global context for datasets that actually use it.
      continue
    values = []
    for kind, step_values in steps:
      if kind != "bytes":
        raise ValueError(f"Expected bytes_list for '{feature_key}', "
                         f"got '{kind}'.")
      if len(step_values) != 1:
        raise ValueError(f"Expected exactly one bytes entry per step for "
                         f"'{feature_key}', got {len(step_values)}.")
      values.append(np.frombuffer(step_values[0], dtype=np.float32))
    parsed_features[feature_key] = np.stack(values, axis=0)

  # There is an extra frame at the beginning so we can calculate pos change
  # for all frames used in the paper.
  if "position" not in parsed_features:
    raise ValueError("Example does not contain a 'position' feature.")
  position_shape = [metadata["sequence_length"] + 1, -1, metadata["dim"]]
  parsed_features["position"] = parsed_features["position"].reshape(
      position_shape)

  if "step_context" in parsed_features:
    context_feat_len = len(metadata["context_mean"])
    parsed_features["step_context"] = parsed_features["step_context"].reshape(
        [metadata["sequence_length"] + 1, context_feat_len])

  parsed_context = {}
  if "key" in context:
    kind, values = context["key"]
    if kind == "int":
      parsed_context["key"] = np.int64(values[0] if values else 0)
    else:
      parsed_context["key"] = values
  if "particle_type" in context:
    kind, values = context["particle_type"]
    if kind != "bytes":
      raise ValueError("Expected bytes_list for 'particle_type'.")
    if len(values) != 1:
      raise ValueError(f"Expected exactly one 'particle_type' entry, got "
                       f"{len(values)}.")
    parsed_context["particle_type"] = np.frombuffer(
        values[0], dtype=np.int64).copy()
  return parsed_context, parsed_features


def split_trajectory(context, features, window_length=7):
  """Splits trajectory into sliding windows."""
  trajectory_length = features["position"].shape[0]
  input_trajectory_length = trajectory_length - window_length + 1

  model_input_features = {}
  # Prepare the context features per step.
  model_input_features["particle_type"] = np.tile(
      np.asarray(context["particle_type"])[None, :],
      [input_trajectory_length, 1])

  if "step_context" in features:
    model_input_features["step_context"] = np.stack([
        features["step_context"][idx:idx + window_length]
        for idx in range(input_trajectory_length)
    ])

  model_input_features["position"] = np.stack([
      features["position"][idx:idx + window_length]
      for idx in range(input_trajectory_length)
  ])
  return model_input_features


class TFRecordDataset:
  """A minimal random-access reader for TFRecord files.

  The file is scanned once to build an index of record offsets, after which
  individual records can be read without decoding the whole file.  Checksums
  are not verified.
  """

  def __init__(self, path: str):
    self.path = str(path)
    self._records: List[Tuple[int, int]] = self._build_index()

  def _build_index(self) -> List[Tuple[int, int]]:
    records = []
    with open(self.path, "rb") as file:
      while True:
        header = file.read(8)
        if not header:
          break
        if len(header) != 8:
          raise ValueError(f"Truncated TFRecord header in {self.path}.")
        (length,) = struct.unpack("<Q", header)
        # Skip the masked CRC of the length, then the payload and its CRC.
        file.seek(4, 1)
        records.append((file.tell(), length))
        file.seek(length + 4, 1)
    return records

  def __len__(self) -> int:
    return len(self._records)

  def __getitem__(self, index: int) -> bytes:
    offset, length = self._records[index]
    with open(self.path, "rb") as file:
      file.seek(offset)
      data = file.read(length)
    if len(data) != length:
      raise ValueError(f"Truncated TFRecord at index {index} in {self.path}.")
    return data
