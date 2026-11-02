#!/bin/bash
# Copyright 2020 Deepmind Technologies Limited.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# Fail on any error.
set -e

# Display commands being run.
set -x

# Install dependencies. If the `uv-rocm` helper is available (ROCm machines),
# use it so PyTorch stays on the ROCm build; otherwise use plain `uv sync`.
if command -v uv-rocm >/dev/null 2>&1; then
    uv-rocm sync --dev
    run() { uv run --no-sync -- "$@"; }
else
    uv sync --dev
    run() { uv run -- "$@"; }
fi

# Run the simple demo with dummy inputs (device is auto-detected).
run python model_demo.py

# Run the test suite.
run pytest -q

TMP_DIR=$(mktemp -d)

# Download a sample of a dataset.
DATASET_NAME="WaterDropSample"
bash ./download_dataset.sh "${DATASET_NAME}" "${TMP_DIR}/datasets"

# Train for a few steps.
DATA_PATH="${TMP_DIR}/datasets/${DATASET_NAME}"
MODEL_PATH="${TMP_DIR}/models/${DATASET_NAME}"
run python train.py \
    --data_path="${DATA_PATH}" \
    --model_path="${MODEL_PATH}" \
    --num_steps=10

# Evaluate on validation split.
run python train.py \
    --data_path="${DATA_PATH}" \
    --model_path="${MODEL_PATH}" \
    --mode=eval \
    --eval_split=valid

# Generate test rollouts.
ROLLOUT_PATH="${TMP_DIR}/rollouts/${DATASET_NAME}"
mkdir -p "${ROLLOUT_PATH}"
run python train.py \
    --data_path="${DATA_PATH}" \
    --model_path="${MODEL_PATH}" \
    --mode=eval_rollout \
    --eval_split=test \
    --output_path="${ROLLOUT_PATH}"

# Render the first rollout to a gif (works headless).
run python render_rollout.py \
    --rollout_path="${ROLLOUT_PATH}/rollout_test_0.pkl" \
    --save_path="${ROLLOUT_PATH}/rollout_test_0.gif" \
    --step_stride=3

# Clean up.
rm -rf "${TMP_DIR}"
