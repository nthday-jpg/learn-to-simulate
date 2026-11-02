"""Shared fixtures/helpers for the test suite."""

import json
import struct

import numpy as np
import pytest


def _varint(value: int) -> bytes:
  out = bytearray()
  while True:
    byte = value & 0x7F
    value >>= 7
    if value:
      out.append(byte | 0x80)
    else:
      out.append(byte)
      return bytes(out)


def _key(field_number: int, wire_type: int) -> bytes:
  return _varint((field_number << 3) | wire_type)


def _bytes_field(field_number: int, value: bytes) -> bytes:
  return _key(field_number, 2) + _varint(len(value)) + value


def _varint_field(field_number: int, value: int) -> bytes:
  return _key(field_number, 0) + _varint(value)


def _bytes_list(values) -> bytes:
  return b"".join(_bytes_field(1, value) for value in values)


def _feature_bytes(values) -> bytes:
  return _bytes_field(1, _bytes_list(values))


def _feature_int(values) -> bytes:
  int64_list = b"".join(_varint_field(1, value) for value in values)
  return _bytes_field(3, int64_list)


def _features(mapping) -> bytes:
  entries = b""
  for name, feature in mapping.items():
    entry = _bytes_field(1, name.encode()) + _bytes_field(2, feature)
    entries += _bytes_field(1, entry)
  return entries


def _feature_list(features) -> bytes:
  return b"".join(_bytes_field(1, feature) for feature in features)


def encode_sequence_example(context, feature_lists) -> bytes:
  """Builds a `tf.train.SequenceExample` with bytes/int64 features."""
  context_features = _features({
      name: (_feature_bytes(values) if isinstance(values[0], bytes)
             else _feature_int(values))
      for name, values in context.items()
  })
  list_entries = b""
  for name, per_step in feature_lists.items():
    entry = _bytes_field(1, name.encode())
    entry += _bytes_field(2, _feature_list(per_step))
    list_entries += _bytes_field(1, entry)
  return _bytes_field(1, context_features) + _bytes_field(2, list_entries)


def write_tfrecord(path, records):
  """Writes raw payloads using the TFRecord framing (checksums left as zero)."""
  with open(path, "wb") as file:
    for record in records:
      file.write(struct.pack("<Q", len(record)))
      file.write(b"\x00\x00\x00\x00")
      file.write(record)
      file.write(b"\x00\x00\x00\x00")


def make_sequence_example(num_particles, sequence_length, dim, particle_types,
                          context=None):
  """Builds a sequence example with random positions, like a real dataset."""
  rng = np.random.default_rng(0)
  positions = rng.random(
      (sequence_length + 1, num_particles, dim), dtype=np.float32)
  per_step = [
      _feature_bytes([positions[step].astype(np.float32).tobytes()])
      for step in range(sequence_length + 1)
  ]
  feature_lists = {"position": per_step}
  if context is not None:
    context_array = np.tile(
        np.asarray(context, dtype=np.float32),
        (sequence_length + 1, 1))
    feature_lists["step_context"] = [
        _feature_bytes([context_array[step].tobytes()])
        for step in range(sequence_length + 1)
    ]
  return encode_sequence_example(
      context={
          "key": [0],
          "particle_type": [
              np.asarray(particle_types, dtype=np.int64).tobytes()
          ],
      },
      feature_lists=feature_lists)


def make_dataset(directory, num_trajectories=1, sequence_length=12, dim=2,
                 num_particles=20, radius=0.3, context=None):
  """Creates a small on-disk dataset mimicking the released TFRecords."""
  directory.mkdir(parents=True, exist_ok=True)
  metadata = {
      "bounds": [[0.0, 1.0]] * dim,
      "sequence_length": sequence_length,
      "default_connectivity_radius": radius,
      "dim": dim,
      "dt": 0.0025,
      "vel_mean": [0.0] * dim,
      "vel_std": [1.0] * dim,
      "acc_mean": [0.0] * dim,
      "acc_std": [1.0] * dim,
  }
  if context is not None:
    metadata["context_mean"] = [0.0] * len(context)
    metadata["context_std"] = [1.0] * len(context)
  (directory / "metadata.json").write_text(json.dumps(metadata))

  particle_types = np.zeros(num_particles, dtype=np.int64)
  particle_types[: max(1, num_particles // 10)] = 3  # Kinematic obstacle.
  for split in ("train", "valid", "test"):
    records = [
        make_sequence_example(num_particles, sequence_length, dim,
                              particle_types, context)
        for _ in range(num_trajectories)
    ]
    write_tfrecord(directory / f"{split}.tfrecord", records)
  return metadata


@pytest.fixture
def synthetic_dataset(tmp_path):
  return make_dataset(tmp_path / "Synthetic")
