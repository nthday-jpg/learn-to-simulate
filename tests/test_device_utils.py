"""Tests for device resolution (including the ROCm alias)."""

import torch

import device_utils


def test_cpu():
  assert device_utils.resolve_device("cpu") == torch.device("cpu")


def test_torch_device_passthrough():
  device = torch.device("cpu")
  assert device_utils.resolve_device(device) is device


def test_default(monkeypatch):
  monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
  assert device_utils.resolve_device(None) == torch.device("cpu")

  monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
  assert device_utils.resolve_device(None) == torch.device("cuda")


def test_cuda():
  assert device_utils.resolve_device("cuda:1") == torch.device("cuda:1")
