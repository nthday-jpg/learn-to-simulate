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
"""Simple matplotlib rendering of a rollout prediction against ground truth.

Usage:

`uv run render_rollout.py --rollout_path={OUTPUT_PATH}/rollout_test_1.pkl`

`uv run render_rollout.py --rollout_path=... --save_path=rollout.gif`

Where {OUTPUT_PATH} is the output path passed to `train.py` in "eval_rollout"
mode.  With `--save_path` the animation is written to a file instead of being
displayed, which works on headless machines.
"""

import argparse
import os
import pickle

import matplotlib

if not os.environ.get("DISPLAY"):
  matplotlib.use("Agg")

from matplotlib import animation  # pylint: disable=g-import-not-at-top
import matplotlib.pyplot as plt  # pylint: disable=g-import-not-at-top
import numpy as np  # pylint: disable=g-import-not-at-top

TYPE_TO_COLOR = {
    3: "black",  # Boundary particles.
    0: "green",  # Rigid solids.
    7: "magenta",  # Goop.
    6: "gold",  # Sand.
    5: "blue",  # Water.
}


def main(argv=None):
  parser = argparse.ArgumentParser(description="Render a rollout pickle.")
  parser.add_argument("--rollout_path", required=True,
                      help="Path to rollout pickle file.")
  parser.add_argument("--step_stride", type=int, default=3,
                      help="Stride of steps to skip.")
  parser.add_argument("--save_path", default=None,
                      help="If set, save the animation to this path (e.g. "
                           "rollout.gif) instead of displaying it.")
  parser.add_argument("--fps", type=int, default=20)
  parser.add_argument("--dpi", type=int, default=100)
  parser.add_argument("--block_on_show", action="store_true",
                      help="Block on the interactive plot window.")
  args = parser.parse_args(argv)

  with open(args.rollout_path, "rb") as file:
    rollout_data = pickle.load(file)

  fig, axes = plt.subplots(1, 2, figsize=(10, 5))

  plot_info = []
  for ax_i, (label, rollout_field) in enumerate(
      [("Ground truth", "ground_truth_rollout"),
       ("Prediction", "predicted_rollout")]):
    # Append the initial positions to get the full trajectory.
    trajectory = np.concatenate([
        rollout_data["initial_positions"],
        rollout_data[rollout_field]], axis=0)
    ax = axes[ax_i]
    ax.set_title(label)
    bounds = rollout_data["metadata"]["bounds"]
    ax.set_xlim(bounds[0][0], bounds[0][1])
    ax.set_ylim(bounds[1][0], bounds[1][1])
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_aspect(1.0)
    points = {
        particle_type: ax.plot([], [], "o", ms=2, color=color)[0]
        for particle_type, color in TYPE_TO_COLOR.items()
    }
    plot_info.append((ax, trajectory, points))

  num_steps = min(trajectory.shape[0]
                  for _, trajectory, _ in plot_info)

  def update(step_i):
    outputs = []
    for _, trajectory, points in plot_info:
      for particle_type, line in points.items():
        mask = rollout_data["particle_types"] == particle_type
        line.set_data(trajectory[step_i, mask, 0],
                      trajectory[step_i, mask, 1])
        outputs.append(line)
    return outputs

  ani = animation.FuncAnimation(
      fig, update,
      frames=np.arange(0, num_steps, args.step_stride), interval=10)

  if args.save_path:
    ani.save(args.save_path, writer=animation.PillowWriter(fps=args.fps),
             dpi=args.dpi)
    print(f"Saved animation to {args.save_path}")
  else:
    plt.show(block=args.block_on_show)


if __name__ == "__main__":
  main()
