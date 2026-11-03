# Learning to Simulate Complex Physics with Graph Networks

PyTorch port of the reference implementation for the ICML 2020 paper
[Learning to Simulate Complex Physics with Graph Networks](https://arxiv.org/abs/2002.09405).

ICML poster: [icml.cc/virtual/2020/poster/6849](https://icml.cc/virtual/2020/poster/6849)

Video site: [sites.google.com/view/learning-to-simulate](https://sites.google.com/view/learning-to-simulate)

If you use the code here please cite this paper:

    @inproceedings{sanchezgonzalez2020learning,
      title={Learning to Simulate Complex Physics with Graph Networks},
      author={Alvaro Sanchez-Gonzalez and
              Jonathan Godwin and
              Tobias Pfaff and
              Rex Ying and
              Jure Leskovec and
              Peter W. Battaglia},
      booktitle={International Conference on Machine Learning},
      year={2020}
    }

## What this port changes

The original code depended on TensorFlow 1.x, Sonnet, Graph Nets and
`tf.estimator`. This version is a dependency-light PyTorch rewrite:

* `src/learn_to_simulate/model/graph_network.py` — `EncodeProcessDecode`,
  interaction network and MLPs in plain PyTorch (`torch.nn`), with a small
  `GraphsTuple` dataclass.
* `src/learn_to_simulate/model/learned_simulator.py` — encoder preprocessor,
  Euler decoder/integrator and noise-corrected acceleration targets, as a
  `torch.nn.Module`.
* `src/learn_to_simulate/data/connectivity_utils.py` — radius connectivity via
  `scipy.spatial.cKDTree` instead of `sklearn.neighbors.KDTree`.
* `src/learn_to_simulate/data/reading_utils.py` — self-contained TFRecord reader
  and a minimal `tf.train.SequenceExample` protobuf decoder. **No TensorFlow
  installation is required** to read the released datasets.
* `src/learn_to_simulate/data/dataset.py` — PyTorch `Dataset`s for one-step
  training and rollouts, with a custom collate function that batches
  variable-size particle graphs by concatenation.
* `src/learn_to_simulate/training/train.py` — an `argparse`
  training/evaluation/rollout script replacing `tf.estimator`, with
  checkpointing and the paper's exponential LR schedule.
* `src/learn_to_simulate/demo.py`,
  `src/learn_to_simulate/visualization/render_rollout.py` — PyTorch /
  headless-friendly versions.

## Setup

The project is managed with [uv](https://docs.astral.sh/uv/):

    uv sync --extra pytorch

This creates `.venv` and installs PyTorch, NumPy, Matplotlib and ipykernel.
`torch` has no pinned index, so `uv sync` installs the default PyPI build (a
CUDA build on Linux). To use a CPU-only or ROCm build, reinstall torch from the
matching PyTorch index, for example:

    uv pip install --reinstall torch \
        --index-url https://download.pytorch.org/whl/cpu
    uv pip install --reinstall torch \
        --index-url https://download.pytorch.org/whl/rocm7.2

On ROCm machines the `uv-rocm` helper wraps this workflow:

    uv-rocm sync --extra pytorch
    uv-rocm run python -m learn_to_simulate.demo

Note that plain `uv run` re-syncs the environment and would reinstall the
default PyPI torch, so use `uv run --no-sync` (or `uv-rocm run`) after the ROCm
install. Scripts auto-detect the device: CUDA/ROCm if available, otherwise CPU.
ROCm builds expose HIP devices through PyTorch's CUDA API, so no separate
device flag is needed. Set `CUDA_VISIBLE_DEVICES=""` to force CPU.

## Quick start

Run the dummy-input demo (device auto-detected):

    uv run --no-sync python -m learn_to_simulate.demo

Download a sample dataset, train a few steps, evaluate and produce a rollout:

    bash ./scripts/download_dataset.sh WaterDropSample /tmp/datasets

    uv run --no-sync python -m learn_to_simulate.training.train \
        --data_path=/tmp/datasets/WaterDropSample \
        --model_path=/tmp/models/WaterDropSample \
        --num_steps=10

    uv run --no-sync python -m learn_to_simulate.training.train \
        --mode=eval \
        --eval_split=valid \
        --data_path=/tmp/datasets/WaterDropSample \
        --model_path=/tmp/models/WaterDropSample

    uv run --no-sync python -m learn_to_simulate.training.train \
        --mode=eval_rollout \
        --eval_split=test \
        --data_path=/tmp/datasets/WaterDropSample \
        --model_path=/tmp/models/WaterDropSample \
        --output_path=/tmp/rollouts/WaterDropSample

    uv run --no-sync python -m learn_to_simulate.visualization.render_rollout \
        --rollout_path=/tmp/rollouts/WaterDropSample/rollout_test_0.pkl \
        --save_path=/tmp/rollouts/WaterDropSample/rollout_test_0.gif

`bash ./scripts/run.sh` (from the repo root) executes all of the above in a
temporary directory.

Training resumes automatically from `<model_path>/model.pt` unless
`--no_resume` is passed. Checkpoints store the model weights, optimizer state,
step, metadata and architecture, so `--mode=eval` and `--mode=eval_rollout` do
not need the model hyper-parameters again.

## Datasets

Datasets are available to download via:

* Metadata file with dataset information (sequence length, dimensionality, box
  bounds, default connectivity radius, normalization statistics, ...):

  `https://storage.googleapis.com/learning-to-simulate-complex-physics/Datasets/{DATASET_NAME}/metadata.json`

* TFRecords containing data for all trajectories (particle types, positions,
  global context, ...):

  `https://storage.googleapis.com/learning-to-simulate-complex-physics/Datasets/{DATASET_NAME}/{DATASET_SPLIT}.tfrecord`

Where:

* `{DATASET_SPLIT}` is one of `train`, `valid`, `test`.
* `{DATASET_NAME}` is one of the datasets following the naming used in the
  paper: `WaterDrop`, `Water`, `Sand`, `Goop`, `MultiMaterial`, `RandomFloor`,
  `WaterRamps`, `SandRamps`, `FluidShake`, `FluidShakeBox`, `Continuous`,
  `WaterDrop-XL`, `Water-3D`, `Sand-3D`, `Goop-3D`.

`scripts/download_dataset.sh` downloads all files for a dataset into a folder. The
smaller `WaterDropSample` dataset (the first two trajectories of `WaterDrop` per
split) is provided for debugging purposes.

## Repository layout

```
src/learn_to_simulate/
  config.py                 shared constants
  demo.py                   dummy-input demo
  model/                    graph network, learned simulator, noise
  data/                     TFRecord reading, datasets, connectivity
  training/                 training/evaluation script, device helpers
  visualization/            rollout rendering
scripts/                    dataset download and end-to-end shell runner
notebooks/                  dataset inspection notebook
```

Note this is a reference implementation and not designed to scale up to TPUs
(unlike the one used for the paper).
