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
"""Training script for https://arxiv.org/pdf/2002.09405.pdf.

PyTorch port of the original TensorFlow 1 / tf.estimator implementation.

Example usage:
  uv run learn-to-simulate-train --data_path=/tmp/datasets/WaterRamps \
      --model_path=/tmp/models/WaterRamps

  uv run learn-to-simulate-train --mode=eval --data_path=... --model_path=...

  uv run learn-to-simulate-train --mode=eval_rollout --data_path=... --model_path=... \
      --output_path=/tmp/rollouts/WaterRamps
"""

import argparse
import collections
import json
import os
import pickle
import tempfile
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

from ..data import dataset as dataset_lib
from .device_utils import resolve_device
from ..model.graph_network import EncodeProcessDecode
from ..model.learned_simulator import LearnedSimulator
from ..model.noise_utils import get_random_walk_noise_for_position_sequence
from ..config import INPUT_SEQUENCE_LENGTH, NUM_PARTICLE_TYPES, KINEMATIC_PARTICLE_ID

Stats = collections.namedtuple("Stats", ["mean", "std"])


def get_kinematic_mask(particle_types: torch.Tensor) -> torch.Tensor:
  """Returns a boolean mask, set to true for kinematic (obstacle) particles."""
  return particle_types == KINEMATIC_PARTICLE_ID


def _combine_std(std_x, std_y):
  return np.sqrt(std_x ** 2 + std_y ** 2)


def _read_metadata(data_path):
  return dataset_lib.read_metadata(data_path)


def get_simulator(model_kwargs, metadata, acc_noise_std, vel_noise_std,
                  graph_network_cls=None):
  """Instantiates the simulator.

  Args:
    model_kwargs: Keyword arguments for the learnable graph network. May also
      contain a `"network_cls"` entry (a class) to select the network class;
      that entry is not forwarded to the class constructor.
    metadata: Dataset metadata dict.
    acc_noise_std: Acceleration noise standard deviation.
    vel_noise_std: Velocity noise standard deviation.
    graph_network_cls: Optional network class overriding `"network_cls"` in
      `model_kwargs`. Defaults to `EncodeProcessDecode`.
  """
  model_kwargs = dict(model_kwargs)
  if graph_network_cls is None:
    graph_network_cls = model_kwargs.pop("network_cls", EncodeProcessDecode)
  else:
    model_kwargs.pop("network_cls", None)
  graph_network_kwargs = model_kwargs

  def cast(value):
    return np.array(value, dtype=np.float32)

  acceleration_stats = Stats(
      cast(metadata["acc_mean"]),
      _combine_std(cast(metadata["acc_std"]), acc_noise_std))
  velocity_stats = Stats(
      cast(metadata["vel_mean"]),
      _combine_std(cast(metadata["vel_std"]), vel_noise_std))
  normalization_stats = {
      "acceleration": acceleration_stats,
      "velocity": velocity_stats,
  }
  if "context_mean" in metadata:
    context_stats = Stats(
        cast(metadata["context_mean"]), cast(metadata["context_std"]))
    normalization_stats["context"] = context_stats

  return LearnedSimulator(
      num_dimensions=metadata["dim"],
      connectivity_radius=metadata["default_connectivity_radius"],
      graph_network_kwargs=graph_network_kwargs,
      boundaries=metadata["bounds"],
      normalization_stats=normalization_stats,
      num_particle_types=NUM_PARTICLE_TYPES,
      particle_type_embedding_size=16,
      input_sequence_length=INPUT_SEQUENCE_LENGTH,
      graph_network_cls=graph_network_cls,
  )


def sample_noise(position, particle_type, noise_std):
  """Samples random-walk noise, zeroed out on kinematic particles."""
  sampled_noise = get_random_walk_noise_for_position_sequence(
      position, noise_std_last_step=noise_std)
  non_kinematic_mask = ~get_kinematic_mask(particle_type)
  noise_mask = non_kinematic_mask.to(sampled_noise.dtype)[:, None, None]
  return sampled_noise * noise_mask


def learning_rate(step: int, min_lr: float = 1e-6,
                  max_lr: float = 1e-4, decay_steps: int = int(5e6),
                  decay_rate: float = 0.1) -> float:
  """Exponential decay from `max_lr` to `min_lr`, as in the paper."""
  return (max_lr - min_lr) * decay_rate ** (step / decay_steps) + min_lr


def _move_batch_to_device(batch, device):
  return {key: value.to(device) for key, value in batch.items()}


def _one_step_loss(simulator, batch, noise_std):
  """Computes the one-step normalized-acceleration loss and predictions."""
  position = batch["position"]
  target_next_position = batch["target_position"]
  particle_type = batch["particle_type"]
  global_context = batch.get("step_context")

  sampled_noise = sample_noise(position, particle_type, noise_std)

  pred_acceleration, target_acceleration = (
      simulator.get_predicted_and_target_normalized_accelerations(
          next_position=target_next_position,
          position_sequence=position,
          position_sequence_noise=sampled_noise,
          n_particles_per_example=batch["n_particles_per_example"],
          particle_types=particle_type,
          global_context=global_context))

  # Calculate the loss and mask out loss on kinematic particles.
  loss = (pred_acceleration - target_acceleration) ** 2
  non_kinematic_mask = ~get_kinematic_mask(particle_type)
  loss = torch.where(non_kinematic_mask[:, None], loss,
                     torch.zeros_like(loss))
  num_non_kinematic = non_kinematic_mask.sum().clamp(min=1)
  loss = loss.sum() / num_non_kinematic

  with torch.no_grad():
    predicted_next_position = simulator(
        position_sequence=position,
        n_particles_per_example=batch["n_particles_per_example"],
        particle_types=particle_type,
        global_context=global_context)
  return loss, predicted_next_position, pred_acceleration, target_acceleration


def save_checkpoint(model_path, simulator, optimizer, step, model_kwargs,
                    metadata, noise_std):
  os.makedirs(model_path, exist_ok=True)
  checkpoint = {
      "model": simulator.state_dict(),
      "optimizer": optimizer.state_dict() if optimizer is not None else None,
      "step": step,
      "model_kwargs": model_kwargs,
      "metadata": metadata,
      "noise_std": noise_std,
      "input_sequence_length": INPUT_SEQUENCE_LENGTH,
  }
  torch.save(checkpoint, os.path.join(model_path, "model.pt"))


def load_checkpoint(model_path, device="cpu"):
  path = os.path.join(model_path, "model.pt")
  if not os.path.exists(path):
    raise FileNotFoundError(f"No checkpoint found at {path}.")
  return torch.load(path, map_location=device, weights_only=False)


def _build_simulator_from_checkpoint(checkpoint, device, noise_std=None):
  noise_std = checkpoint["noise_std"] if noise_std is None else noise_std
  simulator = get_simulator(
      checkpoint["model_kwargs"], checkpoint["metadata"],
      acc_noise_std=noise_std, vel_noise_std=noise_std)
  simulator.load_state_dict(checkpoint["model"])
  return simulator.to(device)


def train(args, device):
  metadata = _read_metadata(args.data_path)
  model_kwargs = dict(
      latent_size=args.latent_size,
      mlp_hidden_size=args.hidden_size,
      mlp_num_hidden_layers=args.hidden_layers,
      num_message_passing_steps=args.message_passing_steps,
  )
  simulator = get_simulator(
      model_kwargs, metadata,
      acc_noise_std=args.noise_std, vel_noise_std=args.noise_std).to(device)
  optimizer = torch.optim.Adam(simulator.parameters(), lr=args.lr)

  start_step = 0
  checkpoint_path = os.path.join(args.model_path, "model.pt")
  if os.path.exists(checkpoint_path) and not args.no_resume:
    checkpoint = load_checkpoint(args.model_path, device)
    if checkpoint["model_kwargs"] != model_kwargs:
      raise ValueError(
          "Checkpoint model architecture does not match the requested "
          f"architecture: {checkpoint['model_kwargs']} vs {model_kwargs}.")
    simulator.load_state_dict(checkpoint["model"])
    if checkpoint.get("optimizer") is not None:
      optimizer.load_state_dict(checkpoint["optimizer"])
    start_step = checkpoint["step"]
    print(f"Resumed from {checkpoint_path} at step {start_step}.")

  train_dataset = dataset_lib.OneStepDataset(
      args.data_path, "train", metadata)
  loader = DataLoader(
      train_dataset,
      batch_size=args.batch_size,
      shuffle=True,
      collate_fn=dataset_lib.collate_one_step,
      num_workers=args.num_workers,
      drop_last=False,
  )

  print(f"Training on {len(train_dataset)} windows "
        f"({len(train_dataset) // max(args.batch_size, 1)} steps / epoch).")

  simulator.train()
  step = start_step
  running_loss = 0.0
  running_count = 0
  start_time = time.time()

  while step < args.num_steps:
    for batch in loader:
      if step >= args.num_steps:
        break
      batch = _move_batch_to_device(batch, device)
      loss, _, _, _ = _one_step_loss(simulator, batch, args.noise_std)

      lr = learning_rate(step)
      for param_group in optimizer.param_groups:
        param_group["lr"] = lr

      optimizer.zero_grad(set_to_none=True)
      loss.backward()
      optimizer.step()

      running_loss += loss.item()
      running_count += 1
      step += 1

      if step % args.log_every == 0:
        elapsed = time.time() - start_time
        print(f"step {step} | loss {running_loss / running_count:.6f} | "
              f"lr {optimizer.param_groups[0]['lr']:.2e} | "
              f"{elapsed:.1f}s")
        running_loss = 0.0
        running_count = 0

      if args.save_every > 0 and step % args.save_every == 0:
        save_checkpoint(args.model_path, simulator, optimizer, step,
                        model_kwargs, metadata, args.noise_std)

  save_checkpoint(args.model_path, simulator, optimizer, step, model_kwargs,
                  metadata, args.noise_std)
  print(f"Saved checkpoint to {args.model_path} at step {step}.")


@torch.no_grad()
def evaluate(args, device):
  metadata = _read_metadata(args.data_path)
  checkpoint = load_checkpoint(args.model_path, device)
  simulator = _build_simulator_from_checkpoint(checkpoint, device)
  simulator.eval()

  eval_dataset = dataset_lib.OneStepDataset(
      args.data_path, args.eval_split, metadata)
  loader = DataLoader(
      eval_dataset,
      batch_size=args.batch_size,
      shuffle=False,
      collate_fn=dataset_lib.collate_one_step,
      num_workers=args.num_workers,
  )

  loss_sum = 0.0
  position_mse_sum = 0.0
  num_batches = 0
  for batch in loader:
    if args.max_eval_batches and num_batches >= args.max_eval_batches:
      break
    batch = _move_batch_to_device(batch, device)
    loss, predicted_next_position, pred_acc, target_acc = _one_step_loss(
        simulator, batch, checkpoint["noise_std"])
    loss_sum += loss.item()
    position_mse_sum += torch.mean(
        (predicted_next_position - batch["target_position"]) ** 2).item()
    num_batches += 1

  metrics = {
      "loss_mse": loss_sum / max(num_batches, 1),
      "one_step_position_mse": position_mse_sum / max(num_batches, 1),
  }
  print("Evaluation metrics:")
  print(json.dumps(metrics, indent=2))
  return metrics


@torch.no_grad()
def rollout(simulator, features, num_steps):
  """Rolls out a trajectory by applying the model in sequence."""
  position = features["position"]
  initial_positions = position[:, 0:INPUT_SEQUENCE_LENGTH]
  ground_truth_positions = position[:, INPUT_SEQUENCE_LENGTH:]
  global_context = features.get("step_context")
  particle_types = features["particle_type"]
  n_particles_per_example = features["n_particles_per_example"]
  kinematic_mask = get_kinematic_mask(particle_types)

  current_positions = initial_positions
  predictions = []
  for step in range(num_steps):
    if global_context is None:
      global_context_step = None
    else:
      global_context_step = global_context[
          step + INPUT_SEQUENCE_LENGTH - 1][None]

    next_position = simulator(
        current_positions,
        n_particles_per_example=n_particles_per_example,
        particle_types=particle_types,
        global_context=global_context_step)

    # Update kinematic particles from the prescribed trajectory.
    next_position_ground_truth = ground_truth_positions[:, step]
    next_position = torch.where(kinematic_mask[:, None],
                                next_position_ground_truth, next_position)
    predictions.append(next_position)

    # Shift `current_positions`, removing the oldest position in the sequence
    # and appending the next position at the end.
    current_positions = torch.cat(
        [current_positions[:, 1:], next_position[:, None]], dim=1)

  output_dict = {
      "initial_positions": initial_positions.transpose(0, 1),
      "predicted_rollout": torch.stack(predictions, dim=0),
      "ground_truth_rollout": ground_truth_positions.transpose(0, 1),
      "particle_types": particle_types,
  }
  if global_context is not None:
    output_dict["global_context"] = global_context
  return output_dict


@torch.no_grad()
def eval_rollout(args, device):
  if not args.output_path:
    raise ValueError("A rollout path must be provided.")
  metadata = _read_metadata(args.data_path)
  checkpoint = load_checkpoint(args.model_path, device)
  simulator = _build_simulator_from_checkpoint(checkpoint, device)
  simulator.eval()

  rollout_dataset = dataset_lib.RolloutDataset(
      args.data_path, args.eval_split, metadata)
  num_steps = metadata["sequence_length"] - INPUT_SEQUENCE_LENGTH
  os.makedirs(args.output_path, exist_ok=True)

  for example_index in range(len(rollout_dataset)):
    if args.max_rollouts and example_index >= args.max_rollouts:
      break
    features = {
        key: value.to(device)
        for key, value in rollout_dataset[example_index].items()
    }
    example_rollout = rollout(simulator, features, num_steps=num_steps)

    output = {
        key: value.detach().cpu().numpy()
        for key, value in example_rollout.items()
    }
    output["metadata"] = metadata

    filename = f"rollout_{args.eval_split}_{example_index}.pkl"
    filename = os.path.join(args.output_path, filename)
    print(f"Saving: {filename}")
    with open(filename, "wb") as file:
      pickle.dump(output, file)


def parse_args(argv=None):
  parser = argparse.ArgumentParser(
      description="Train/evaluate a graph network learned simulator (PyTorch).")
  parser.add_argument("--mode", default="train",
                      choices=["train", "eval", "eval_rollout"],
                      help="Train model, one step evaluation or rollout "
                           "evaluation.")
  parser.add_argument("--eval_split", default="test",
                      choices=["train", "valid", "test"],
                      help="Split to use when running evaluation.")
  parser.add_argument("--data_path", required=True,
                      help="The dataset directory.")
  parser.add_argument("--batch_size", type=int, default=2,
                      help="The batch size.")
  parser.add_argument("--num_steps", type=int, default=int(2e7),
                      help="Number of steps of training.")
  parser.add_argument("--noise_std", type=float, default=6.7e-4,
                      help="The std deviation of the noise.")
  parser.add_argument("--model_path", default=None,
                      help="The path for saving checkpoints of the model. "
                           "Defaults to a temporary directory.")
  parser.add_argument("--output_path", default=None,
                      help="The path for saving outputs (e.g. rollouts).")
  parser.add_argument("--latent_size", type=int, default=128)
  parser.add_argument("--hidden_size", type=int, default=128)
  parser.add_argument("--hidden_layers", type=int, default=2)
  parser.add_argument("--message_passing_steps", type=int, default=10)
  parser.add_argument("--lr", type=float, default=1e-4)
  parser.add_argument("--log_every", type=int, default=10)
  parser.add_argument("--save_every", type=int, default=0,
                      help="Checkpoint every N steps (0 disables).")
  parser.add_argument("--num_workers", type=int, default=0)
  parser.add_argument("--max_eval_batches", type=int, default=0,
                      help="Limit evaluation to N batches (0 = all).")
  parser.add_argument("--max_rollouts", type=int, default=0,
                      help="Limit rollout generation to N trajectories "
                           "(0 = all).")
  parser.add_argument("--no_resume", action="store_true",
                      help="Do not resume training from an existing "
                           "checkpoint.")
  parser.add_argument("--seed", type=int, default=0)
  return parser.parse_args(argv)


def main(argv=None):
  args = parse_args(argv)
  torch.manual_seed(args.seed)
  np.random.seed(args.seed)
  if args.model_path is None:
    args.model_path = tempfile.mkdtemp(prefix="learned_simulator_")
    print(f"No --model_path provided, using {args.model_path}.")
  device = resolve_device()
  print(f"Using device: {device}")

  if args.mode == "train":
    train(args, device)
  elif args.mode == "eval":
    evaluate(args, device)
  elif args.mode == "eval_rollout":
    eval_rollout(args, device)
  else:
    raise ValueError(f"mode: {args.mode} not recognized")


if __name__ == "__main__":
  main()
