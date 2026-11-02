"""Pytest fixtures."""

import pytest

from helpers import make_dataset


@pytest.fixture
def synthetic_dataset(tmp_path):
  data_path = tmp_path / "Synthetic"
  make_dataset(data_path)
  return data_path
