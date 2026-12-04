#!/usr/bin/env python
"""Run a rollout with a trained checkpoint and render it to a GIF.

Example:

    uv run python scripts/rollout.py \
        --checkpoint checkpoints/latest.zip \
        --data-dir datasets/WaterDrop \
        --split test --example-index 0

This writes a pickle (compatible with `visualization/render_rollout.py`) and a
GIF to `rollouts/` by default.

`scripts/train.py` saves a dict containing the simulator state dict plus the
optimizer/scheduler state and a `model_config`; older checkpoints may be a bare
`LearnedSimulator.state_dict()`. The network sizes, the number of input frames
and the number of dimensions are inferred from the tensor shapes.
`--num-message-passing-steps` is the only hyper-parameter that cannot be
recovered from the weights (the same module is reused every step), so it has to
be passed explicitly.
"""

from __future__ import annotations

import argparse
import os
import pickle
import sys
from pathlib import Path

import torch
from tqdm.auto import tqdm

REPO_ROOT = Path(__file__).resolve().parents[1]
try:
    from learn_to_simulate import (
        EncodeProcessDecode,
        LearnedSimulator,
        RolloutDataset,
        Stats,
        build_graph,
        read_metadata,
    )
except ModuleNotFoundError:
    sys.path.insert(0, str(REPO_ROOT / "src"))
    from learn_to_simulate import (
        EncodeProcessDecode,
        LearnedSimulator,
        RolloutDataset,
        Stats,
        build_graph,
        read_metadata,
    )

# Particle id used for kinematic (prescribed / obstacle) particles. Matches
# `_reference/config.py` and the original Learning-to-Simulate code.
KINEMATIC_PARTICLE_ID = 3

# Prefixes an older training loop may have used when saving the state dict.
_STATE_DICT_PREFIXES = ("simulator.", "model.", "module.")


def env(name: str, default, cast=str):
    raw = os.environ.get(name)
    if raw is None or raw == "":
        return default
    return cast(raw)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checkpoint", default=env("ROLLOUT_CHECKPOINT", "checkpoints/latest.zip"),
        help="Path to the saved state dict (.pt/.pth/.zip all work).")
    parser.add_argument(
        "--data-dir", default=env("ROLLOUT_DATA_DIR", "datasets/WaterDrop"),
        help="Directory containing metadata.json and TFRecords.")
    parser.add_argument("--split", default=env("ROLLOUT_SPLIT", "test"),
                        choices=["train", "valid", "test"])
    parser.add_argument("--example-index", type=int,
                        default=env("ROLLOUT_EXAMPLE_INDEX", 0, int),
                        help="Which trajectory of the split to roll out.")
    parser.add_argument("--num-steps", type=int,
                        default=env("ROLLOUT_NUM_STEPS", None, int),
                        help="Number of rollout steps. Defaults to the full "
                             "ground-truth horizon.")
    parser.add_argument(
        "--input-sequence-length", type=int, default=None,
        help="Override the number of input frames (inferred from the "
             "checkpoint by default).")
    parser.add_argument(
        "--num-message-passing-steps", type=int,
        default=env("ROLLOUT_NUM_MESSAGE_PASSING_STEPS", 6, int),
        help="Message-passing steps of the graph network. Not stored in the "
             "state dict, so it must match training.")
    parser.add_argument("--output-dir", default=env("ROLLOUT_OUTPUT_DIR", "rollouts"))
    parser.add_argument("--name", default=None,
                        help="Base name for the outputs. Defaults to "
                             "rollout_{split}_{index}.")
    parser.add_argument("--no-gif", action="store_true",
                        help="Only write the rollout pickle, skip rendering.")
    parser.add_argument("--step-stride", type=int,
                        default=env("ROLLOUT_STEP_STRIDE", 3, int),
                        help="Render every N-th frame.")
    parser.add_argument("--fps", type=int, default=env("ROLLOUT_FPS", 20, int))
    parser.add_argument("--dpi", type=int, default=env("ROLLOUT_DPI", 100, int))
    parser.add_argument("--device", default=env("ROLLOUT_DEVICE", "auto"))
    parser.add_argument("--seed", type=int, default=env("ROLLOUT_SEED", 42, int))
    parser.add_argument("--quiet", action="store_true",
                        help="Disable the progress bar.")
    return parser.parse_args()


def resolve_device(name: str) -> torch.device:
    if name == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        return torch.device("cpu")
    return torch.device(name)


def extract_state_dict(checkpoint) -> dict:
    """Return a plain `state_dict` from whatever was saved."""
    if isinstance(checkpoint, dict):
        for key in ("state_dict", "model_state_dict", "simulator"):
            value = checkpoint.get(key)
            if isinstance(value, dict):
                return extract_state_dict(value)
        return checkpoint
    if hasattr(checkpoint, "state_dict"):
        return extract_state_dict(checkpoint.state_dict())
    raise TypeError(
        f"Unsupported checkpoint type: {type(checkpoint)!r}. Expected a "
        "state dict or a dict containing one under 'state_dict'.")


def strip_known_prefixes(state_dict: dict) -> dict:
    for prefix in _STATE_DICT_PREFIXES:
        if state_dict and all(key.startswith(prefix) for key in state_dict):
            return {key[len(prefix):]: value
                    for key, value in state_dict.items()}
    return state_dict


def infer_architecture(state_dict: dict) -> dict:
    """Infer model sizes from the shapes of the saved weights."""
    prefix = "_network._encoder."
    node_key = prefix + "_node_encoder._network.input_layer.weight"
    edge_key = prefix + "_edge_encoder._network.input_layer.weight"
    decoder_key = "_network._decoder._network.output_layer.weight"
    for key in (node_key, edge_key, decoder_key):
        if key not in state_dict:
            raise KeyError(
                f"Checkpoint is missing '{key}'. Is this a LearnedSimulator "
                "state dict?")

    node_weight = state_dict[node_key]
    edge_weight = state_dict[edge_key]
    decoder_weight = state_dict[decoder_key]

    latent_size = int(node_weight.shape[0])
    hidden_size = latent_size
    input_node_size = int(node_weight.shape[1])
    input_edge_size = int(edge_weight.shape[1])
    output_size = int(decoder_weight.shape[0])

    num_dimensions = input_edge_size - 1  # edge features are displacement+norm.
    if input_node_size % num_dimensions != 0:
        raise ValueError(
            f"input_node_size={input_node_size} is not divisible by "
            f"num_dimensions={num_dimensions}.")
    input_sequence_length = input_node_size // num_dimensions - 1

    hidden_layer_indices = {
        int(key.split("hidden_layer_")[1].split(".")[0])
        for key in state_dict
        if key.startswith(prefix + "_node_encoder._network.hidden_layer_")
    }
    mlp_num_hidden_layers = len(hidden_layer_indices) + 1

    return {
        "latent_size": latent_size,
        "hidden_size": hidden_size,
        "input_node_size": input_node_size,
        "input_edge_size": input_edge_size,
        "output_size": output_size,
        "num_dimensions": num_dimensions,
        "input_sequence_length": input_sequence_length,
        "mlp_num_hidden_layers": mlp_num_hidden_layers,
    }


def build_simulator(state_dict: dict, metadata: dict, args,
                    device: torch.device) -> tuple[LearnedSimulator, int]:
    arch = infer_architecture(state_dict)
    input_sequence_length = (
        args.input_sequence_length or arch["input_sequence_length"])

    dim = metadata["dim"]
    if dim != arch["num_dimensions"]:
        raise ValueError(
            f"Metadata dim={dim} does not match checkpoint "
            f"dim={arch['num_dimensions']}.")

    network = EncodeProcessDecode(
        input_node_size=arch["input_node_size"],
        input_edge_size=arch["input_edge_size"],
        latent_size=arch["latent_size"],
        output_size=arch["output_size"],
        mlp_hidden_size=arch["hidden_size"],
        mlp_num_hidden_layers=arch["mlp_num_hidden_layers"],
        num_processing_steps=args.num_message_passing_steps,
    )

    # The acceleration buffers are part of the state dict and get overwritten
    # by `load_state_dict`, so metadata values are only a fallback here.
    acceleration_stats = Stats(
        mean=state_dict.get("_acceleration_mean",
                            torch.tensor(metadata["acc_mean"])),
        std=state_dict.get("_acceleration_std",
                           torch.tensor(metadata["acc_std"])),
    )
    simulator = LearnedSimulator(
        network=network,
        acceleration_stats=acceleration_stats,
        input_sequence_length=input_sequence_length,
    )
    simulator.load_state_dict(state_dict)
    simulator.to(device).eval()
    return simulator, input_sequence_length


@torch.no_grad()
def rollout(simulator: LearnedSimulator, features: dict,
            input_sequence_length: int, num_steps: int,
            connectivity_radius: float, boundaries: torch.Tensor,
            velocity_stats: Stats, show_progress: bool = True) -> dict:
    """Rolls the model forward, keeping kinematic particles on their track."""
    position = features["position"]                       # [N, T_all, dim]
    particle_types = features["particle_type"]            # [N]
    n_particles_per_example = features["n_particles_per_example"]

    initial_positions = position[:, :input_sequence_length]
    ground_truth_positions = position[:, input_sequence_length:]
    num_steps = min(num_steps, ground_truth_positions.shape[1])
    kinematic_mask = particle_types == KINEMATIC_PARTICLE_ID

    current_positions = initial_positions
    predictions = []
    for step in tqdm(range(num_steps), desc="Rollout", unit="step",
                     disable=not show_progress):
        graph = build_graph(
            position_sequence=current_positions,
            particle_types=particle_types,
            n_particles_per_example=n_particles_per_example,
            connectivity_radius=connectivity_radius,
            boundaries=boundaries,
            normalization_stats={"velocity": velocity_stats},
        )
        next_position = simulator(graph, current_positions)

        # Kinematic (obstacle) particles follow the ground truth instead of the
        # model's prediction.
        next_position_ground_truth = ground_truth_positions[:, step]
        next_position = torch.where(
            kinematic_mask[:, None], next_position_ground_truth, next_position)
        predictions.append(next_position)

        current_positions = torch.cat(
            [current_positions[:, 1:], next_position[:, None]], dim=1)

    return {
        # [T, N, dim] and [steps, N, dim], the layout render_rollout expects.
        "initial_positions": initial_positions.transpose(0, 1),
        "predicted_rollout": torch.stack(predictions, dim=0),
        "ground_truth_rollout": ground_truth_positions[:, :num_steps].transpose(
            0, 1),
        "particle_types": particle_types,
    }


def render_gif(pickle_path: Path, gif_path: Path, step_stride: int,
               fps: int, dpi: int) -> None:
    from learn_to_simulate.visualization.render_rollout import main as render_main

    render_main([
        f"--rollout_path={pickle_path}",
        f"--save_path={gif_path}",
        f"--step_stride={step_stride}",
        f"--fps={fps}",
        f"--dpi={dpi}",
    ])


def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)
    device = resolve_device(args.device)

    metadata = read_metadata(args.data_dir)
    checkpoint = torch.load(args.checkpoint, map_location=device,
                            weights_only=True)
    state_dict = strip_known_prefixes(extract_state_dict(checkpoint))

    simulator, input_sequence_length = build_simulator(
        state_dict, metadata, args, device)
    print(f"Loaded {args.checkpoint} on {device} "
          f"({sum(p.numel() for p in simulator.parameters()):,} parameters)")
    print(f"Inferred: dim={metadata['dim']}, "
          f"input_sequence_length={input_sequence_length}, "
          f"num_message_passing_steps={args.num_message_passing_steps}")

    print(f"Loading '{args.split}' split and decoding trajectories...")
    dataset = RolloutDataset(args.data_dir, args.split, metadata,
                             device=device)
    if not 0 <= args.example_index < len(dataset):
        raise IndexError(
            f"--example-index {args.example_index} is out of range for split "
            f"'{args.split}' ({len(dataset)} trajectories).")
    features = dataset[args.example_index]

    default_steps = (features["position"].shape[1] - input_sequence_length)
    num_steps = args.num_steps if args.num_steps is not None else default_steps

    velocity_stats = Stats(mean=metadata["vel_mean"], std=metadata["vel_std"])
    boundaries = torch.tensor(metadata["bounds"], dtype=torch.float32,
                              device=device)

    result = rollout(
        simulator=simulator,
        features=features,
        input_sequence_length=input_sequence_length,
        num_steps=num_steps,
        connectivity_radius=metadata["default_connectivity_radius"],
        boundaries=boundaries,
        velocity_stats=velocity_stats,
        show_progress=not args.quiet,
    )

    output = {key: value.detach().cpu().numpy()
              for key, value in result.items()}
    output["metadata"] = metadata

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    name = args.name or f"rollout_{args.split}_{args.example_index}"

    pickle_path = output_dir / f"{name}.pkl"
    print(f"Saving rollout pickle: {pickle_path}")
    with open(pickle_path, "wb") as file:
        pickle.dump(output, file)

    if not args.no_gif:
        gif_path = output_dir / f"{name}.gif"
        print(f"Rendering GIF ({num_steps} steps): {gif_path}")
        render_gif(pickle_path, gif_path, args.step_stride, args.fps, args.dpi)
        print(f"Saved GIF: {gif_path}")


if __name__ == "__main__":
    main()
