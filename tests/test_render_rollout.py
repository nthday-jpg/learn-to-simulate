"""Smoke test for rollout rendering (headless gif output)."""

import pickle

import numpy as np

import render_rollout

COLORS_BY_TYPE = {0: 1, 3: 2, 5: 3}


def test_render_rollout_to_gif(tmp_path):
  num_steps, num_particles = 8, 12
  rng = np.random.default_rng(0)
  particle_types = rng.choice(list(COLORS_BY_TYPE), num_particles)
  initial_positions = rng.random((6, num_particles, 2), dtype=np.float32)
  ground_truth = rng.random((num_steps, num_particles, 2), dtype=np.float32)

  rollout = {
      "initial_positions": initial_positions,
      "predicted_rollout": ground_truth + 0.01,
      "ground_truth_rollout": ground_truth,
      "particle_types": particle_types,
      "metadata": {"bounds": [[0.0, 1.0], [0.0, 1.0]]},
  }
  rollout_path = tmp_path / "rollout.pkl"
  with open(rollout_path, "wb") as file:
    pickle.dump(rollout, file)

  gif_path = tmp_path / "rollout.gif"
  render_rollout.main([
      f"--rollout_path={rollout_path}",
      f"--save_path={gif_path}",
      "--step_stride=2",
  ])
  assert gif_path.exists()
  assert gif_path.stat().st_size > 0
