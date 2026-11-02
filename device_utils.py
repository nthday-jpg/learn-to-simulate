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
"""Device selection helpers."""

from typing import Optional, Union

import torch


def resolve_device(device: Optional[Union[str, torch.device]] = None
                   ) -> torch.device:
  """Resolves a device name to a `torch.device`.

  When no device is given, CUDA is used if available, otherwise CPU.

  Args:
    device: Device name or `torch.device`. May be `None`.

  Returns:
    The resolved `torch.device`.
  """
  if isinstance(device, torch.device):
    return device
  if device is None:
    device = "cuda" if torch.cuda.is_available() else "cpu"
  return torch.device(device)
