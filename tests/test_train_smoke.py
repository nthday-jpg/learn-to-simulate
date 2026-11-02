"""CPU smoke test for the full train/eval/rollout pipeline."""

import pickle

import numpy as np
import torch

import dataset
import train
from helpers import make_dataset


def test_train_eval_rollout_smoke(tmp_path, monkeypatch):
  # Force CPU so the test is deterministic on GPU machines.
  monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
  data_path = tmp_path / "Synthetic"
  metadata = make_dataset(
      data_path, num_trajectories=1, sequence_length=10, dim=2,
      num_particles=12, radius=0.3)
  model_path = tmp_path / "model"
  rollout_path = tmp_path / "rollouts"

  common = [
      f"--data_path={data_path}",
      f"--model_path={model_path}",
      "--batch_size=1",
      "--latent_size=8",
      "--hidden_size=8",
      "--hidden_layers=1",
      "--message_passing_steps=2",
      "--num_workers=0",
  ]
  device = torch.device("cpu")

  train.main(common + ["--mode=train", "--num_steps=2", "--log_every=1",
                       "--seed=0"])
  checkpoint = torch.load(model_path / "model.pt", map_location="cpu",
                          weights_only=False)
  assert checkpoint["step"] == 2
  assert checkpoint["metadata"]["sequence_length"] == 10

  # Training resumes from the existing checkpoint.
  train.main(common + ["--mode=train", "--num_steps=3", "--log_every=10",
                       "--seed=0"])
  checkpoint = torch.load(model_path / "model.pt", map_location="cpu",
                          weights_only=False)
  assert checkpoint["step"] == 3

  eval_args = train.parse_args(common + ["--mode=eval", "--eval_split=valid"])
  metrics = train.evaluate(eval_args, device)
  assert metrics["loss_mse"] >= 0
  assert metrics["one_step_position_mse"] >= 0

  rollout_args = train.parse_args(common + [
      "--mode=eval_rollout", "--eval_split=test",
      f"--output_path={rollout_path}"])
  train.eval_rollout(rollout_args, device)

  rollout_file = rollout_path / "rollout_test_0.pkl"
  assert rollout_file.exists()

  with open(rollout_file, "rb") as file:
    rollout = pickle.load(file)

  # sequence_length=10, so there are 10 - 6 = 4 rollout steps.
  assert rollout["initial_positions"].shape == (6, 12, 2)
  assert rollout["predicted_rollout"].shape == (4, 12, 2)
  assert rollout["ground_truth_rollout"].shape == (4, 12, 2)
  assert rollout["particle_types"].shape == (12,)
  assert np.isfinite(rollout["predicted_rollout"]).all()
  assert rollout["metadata"] == metadata


def test_rollout_uses_ground_truth_for_kinematic_particles(tmp_path):
  data_path = tmp_path / "Synthetic"
  make_dataset(data_path, num_trajectories=1, sequence_length=10, dim=2,
               num_particles=12, radius=0.3)
  metadata = dataset.read_metadata(str(data_path))
  rollout_ds = dataset.RolloutDataset(str(data_path), "test", metadata)
  features = rollout_ds[0]

  simulator = train.get_simulator(
      dict(latent_size=8, mlp_hidden_size=8, mlp_num_hidden_layers=1,
           num_message_passing_steps=1),
      metadata, acc_noise_std=0.0, vel_noise_std=0.0)

  output = train.rollout(simulator, features,
                         num_steps=metadata["sequence_length"] - 6)
  kinematic_mask = train.get_kinematic_mask(features["particle_type"])
  assert kinematic_mask.any()
  assert torch.allclose(
      output["predicted_rollout"][:, kinematic_mask],
      output["ground_truth_rollout"][:, kinematic_mask])
