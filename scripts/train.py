#!/usr/bin/env python
"""Train the learned simulator with HuggingFace Accelerate.

Single GPU / CPU:

    python scripts/train.py --data-dir datasets/WaterDrop

Two GPUs:

    accelerate launch --multi_gpu --num_processes 2 scripts/train.py \
        --data-dir datasets/WaterDrop --epochs 5 --batch-size 4

W&B is enabled automatically on Kaggle (reading `WANDB_API_KEY` from Kaggle
secrets) and can be forced on or off with `--wandb` / `--no-wandb`.

By default training resumes from the latest checkpoint in `--save-dir`
(`latest.pt`, falling back to legacy `latest.zip` / `model.pt`). Pass
`--no-resume` to start from scratch, or `--resume-from PATH` to pick a specific
checkpoint. The learning rate follows exponential decay (`--lr-decay`).

All options can also be supplied through `TRAIN_*` environment variables, e.g.
`TRAIN_EPOCHS=5 TRAIN_BATCH_SIZE=8`. Command-line flags override them.
"""

from __future__ import annotations

import argparse
import gc
import os
import sys
from pathlib import Path

import torch
from torch import nn
from torch.optim import Adam
from torch.optim.lr_scheduler import ExponentialLR
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from accelerate import Accelerator
from accelerate.utils import set_seed

REPO_ROOT = Path(__file__).resolve().parents[1]
try:
    from learn_to_simulate import (
        EncodeProcessDecode,
        LearnedSimulator,
        OneStepDataset,
        Stats,
        build_graph,
        collate_one_step,
        get_random_walk_noise_for_position_sequence,
        read_metadata,
    )
except ModuleNotFoundError:
    sys.path.insert(0, str(REPO_ROOT / "src"))
    from learn_to_simulate import (
        EncodeProcessDecode,
        LearnedSimulator,
        OneStepDataset,
        Stats,
        build_graph,
        collate_one_step,
        get_random_walk_noise_for_position_sequence,
        read_metadata,
    )


# Particle id used for kinematic (prescribed / obstacle) particles. Matches
# `scripts/rollout.py`, `_reference/config.py` and the original code.
KINEMATIC_PARTICLE_ID = 3

# Prefixes an older training loop / DDP wrapper may have added to state-dict
# keys. They are stripped before loading.
_STATE_DICT_PREFIXES = ("simulator.", "model.", "module.", "_orig_mod.")

# Checkpoint names searched by `--resume` (in priority order). `model.pt` is
# the name used by `_reference/train.py`.
_RESUME_FILENAMES = ("latest.pt", "latest.pth", "latest.zip", "model.pt")


def get_kinematic_mask(particle_types: torch.Tensor) -> torch.Tensor:
    """Returns a boolean mask, true for kinematic (obstacle) particles."""
    return particle_types == KINEMATIC_PARTICLE_ID


def sample_noise(position: torch.Tensor, particle_types: torch.Tensor,
                 noise_std: float) -> torch.Tensor:
    """Samples random-walk noise, zeroed out on kinematic particles."""
    sampled_noise = get_random_walk_noise_for_position_sequence(
        position, noise_std_last_step=noise_std)
    non_kinematic_mask = ~get_kinematic_mask(particle_types)
    noise_mask = non_kinematic_mask.to(sampled_noise.dtype)[:, None, None]
    return sampled_noise * noise_mask


def masked_mse_loss(predicted: torch.Tensor, target: torch.Tensor,
                    particle_types: torch.Tensor) -> torch.Tensor:
    """MSE over non-kinematic particles, as in the paper."""
    loss = (predicted - target) ** 2
    non_kinematic_mask = ~get_kinematic_mask(particle_types)
    loss = torch.where(non_kinematic_mask[:, None], loss,
                       torch.zeros_like(loss))
    num_non_kinematic = non_kinematic_mask.sum().clamp(min=1)
    return loss.sum() / num_non_kinematic


def extract_state_dict(checkpoint) -> dict:
    """Return a plain `state_dict` from whatever was saved."""
    if isinstance(checkpoint, dict):
        for key in ("state_dict", "model_state_dict", "simulator", "model"):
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


def infer_model_config(state_dict: dict, dim: int,
                       num_message_passing_steps: int) -> dict:
    """Infer architecture hyper-parameters from a bare state dict.

    Older checkpoints (and `_reference/train.py`) only store weights, so the
    network sizes have to be recovered from tensor shapes. The number of
    message-passing steps is not encoded in the weights and is taken from the
    current command-line arguments.
    """
    prefix = "_network._encoder._node_encoder._network."
    node_key = prefix + "input_layer.weight"
    edge_key = "_network._encoder._edge_encoder._network.input_layer.weight"
    decoder_key = "_network._decoder._network.output_layer.weight"
    for key in (node_key, edge_key, decoder_key):
        if key not in state_dict:
            raise KeyError(
                f"Checkpoint is missing '{key}'. Is this a LearnedSimulator "
                "state dict?")

    node_weight = state_dict[node_key]
    edge_weight = state_dict[edge_key]
    decoder_weight = state_dict[decoder_key]

    input_node_size = int(node_weight.shape[1])
    input_edge_size = int(edge_weight.shape[1])
    num_dimensions = input_edge_size - 1  # edge features = displacement + norm
    if num_dimensions != dim:
        raise ValueError(
            f"Checkpoint edge features imply dim={num_dimensions}, but the "
            f"dataset metadata has dim={dim}.")
    if input_node_size % num_dimensions != 0:
        raise ValueError(
            f"input_node_size={input_node_size} is not divisible by "
            f"dim={num_dimensions}.")

    hidden_layer_indices = {
        int(key.split("hidden_layer_")[1].split(".")[0])
        for key in state_dict
        if key.startswith(prefix + "hidden_layer_")
    }
    return {
        "hidden_size": int(node_weight.shape[0]),
        "input_sequence_length": input_node_size // num_dimensions - 1,
        "num_mlp_hidden_layers": len(hidden_layer_indices) + 1,
        "num_message_passing_steps": num_message_passing_steps,
    }


def find_resume_checkpoint(save_dir: Path, explicit: str | None) -> Path | None:
    """Resolve `--resume-from` / auto-detection to a checkpoint path."""
    if explicit is not None and explicit.strip().lower() not in {"", "auto"}:
        path = Path(explicit)
        if not path.exists():
            raise FileNotFoundError(f"Checkpoint not found: {path}")
        return path
    for name in _RESUME_FILENAMES:
        candidate = save_dir / name
        if candidate.exists():
            return candidate
    return None


def load_checkpoint(path: Path):
    """Load a checkpoint onto CPU, supporting both new and legacy formats."""
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:  # older torch without `weights_only`
        return torch.load(path, map_location="cpu")


def save_checkpoint(path: Path, simulator: LearnedSimulator, optimizer,
                    scheduler, epoch: int, global_step: int,
                    model_config: dict) -> None:
    """Atomically save weights, optimizer/scheduler state and progress."""
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "state_dict": simulator.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
        "epoch": epoch,
        "global_step": global_step,
        "model_config": dict(model_config),
    }
    tmp_path = path.with_name(path.name + ".tmp")
    torch.save(payload, tmp_path)
    os.replace(tmp_path, path)


class OneStepTrainingModule(nn.Module):
    """Expose the simulator's custom training method through `forward`."""

    def __init__(self, simulator: LearnedSimulator):
        super().__init__()
        self.simulator = simulator

    def forward(
        self,
        graph,
        position_sequence: torch.Tensor,
        next_position: torch.Tensor,
        position_sequence_noise: torch.Tensor,
    ):
        return self.simulator.get_predicted_and_target_normalized_accelerations(
            graph=graph,
            noisy_position_sequence=position_sequence,
            next_position=next_position,
            position_sequence_noise=position_sequence_noise,
        )


def env(name: str, default, cast=str):
    """Read a TRAIN_* environment variable, falling back to `default`."""
    raw = os.environ.get(name)
    if raw is None or raw == "":
        return default
    if cast is bool:
        return raw.lower() in {"1", "true", "yes", "on"}
    return cast(raw)


def env_optional_bool(name: str, default=None):
    raw = os.environ.get(name)
    if raw is None or raw == "":
        return default
    return raw.lower() in {"1", "true", "yes", "on"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-dir", default=env("TRAIN_DATA_DIR", "datasets/WaterDrop"),
        help="Directory containing metadata.json and TFRecords "
             "(env: TRAIN_DATA_DIR).")
    parser.add_argument("--epochs", type=int,
                        default=env("TRAIN_EPOCHS", 5, int),
                        help="Total number of epochs (epochs already completed "
                             "in a resumed checkpoint are skipped).")
    parser.add_argument("--batch-size", type=int,
                        default=env("TRAIN_BATCH_SIZE", 4, int),
                        help="Batch size per process/GPU.")
    parser.add_argument("--num-workers", type=int,
                        default=env("TRAIN_NUM_WORKERS", 4, int))
    parser.add_argument("--lr", type=float,
                        default=env("TRAIN_LR", 1e-4, float))
    parser.add_argument("--lr-decay", type=float,
                        default=env("TRAIN_LR_DECAY", 0.99, float),
                        help="Multiplicative exponential LR decay applied once "
                             "per epoch (env: TRAIN_LR_DECAY).")
    parser.add_argument(
        "--noise-std", type=float,
        default=env("TRAIN_NOISE_STD", 6.7e-4, float),
        help="Std of the random-walk noise at the last velocity step. "
             "Set to 0 to disable noise injection (env: TRAIN_NOISE_STD).")
    parser.add_argument("--seed", type=int,
                        default=env("TRAIN_SEED", 42, int))
    parser.add_argument("--input-sequence-length", type=int,
                        default=env("TRAIN_INPUT_SEQUENCE_LENGTH", 8, int))
    parser.add_argument("--hidden-size", type=int,
                        default=env("TRAIN_HIDDEN_SIZE", 256, int))
    parser.add_argument("--num-message-passing-steps", type=int,
                        default=env("TRAIN_NUM_MESSAGE_PASSING_STEPS", 6, int))
    parser.add_argument("--num-mlp-hidden-layers", type=int,
                        default=env("TRAIN_NUM_MLP_HIDDEN_LAYERS", 6, int))
    parser.add_argument("--max-steps-per-epoch", type=int,
                        default=env("TRAIN_MAX_STEPS_PER_EPOCH", None, int),
                        help="Optional cap for quick experiments.")
    parser.add_argument("--max-valid-batches", type=int,
                        default=env("TRAIN_MAX_VALID_BATCHES", None, int),
                        help="Optional cap on validation batches.")
    parser.add_argument("--gradient-accumulation-steps", type=int,
                        default=env("TRAIN_GRADIENT_ACCUMULATION_STEPS", 1, int))
    parser.add_argument("--mixed-precision", choices=["no", "fp16", "bf16"],
                        default=env("TRAIN_MIXED_PRECISION", "no"))
    parser.add_argument("--log-every-n-steps", type=int,
                        default=env("TRAIN_LOG_EVERY_N_STEPS", 100, int))
    parser.add_argument("--save-dir",
                        default=env("TRAIN_SAVE_DIR", "checkpoints"))
    parser.add_argument(
        "--resume", action=argparse.BooleanOptionalAction,
        default=env_optional_bool("TRAIN_RESUME", True),
        help="Resume from the latest checkpoint in --save-dir when one exists "
             "(env: TRAIN_RESUME). Use --no-resume to train from scratch.")
    parser.add_argument(
        "--resume-from", default=env("TRAIN_RESUME_FROM", None),
        help="Explicit checkpoint path to resume from; implies --resume. "
             "Use 'auto' to search --save-dir (env: TRAIN_RESUME_FROM).")
    parser.add_argument("--wandb", action=argparse.BooleanOptionalAction,
                        default=env_optional_bool("TRAIN_WANDB"),
                        help="Enable W&B. Defaults to on when running on Kaggle "
                             "(env: TRAIN_WANDB).")
    parser.add_argument("--wandb-project",
                        default=env("TRAIN_WANDB_PROJECT", "learn-to-simulate"))
    parser.add_argument("--wandb-entity",
                        default=env("TRAIN_WANDB_ENTITY",
                                    "nthday-jpg-hcmus-vnu"))
    return parser.parse_args()


def is_kaggle() -> bool:
    return "KAGGLE_KERNEL_RUN_TYPE" in os.environ


def ensure_wandb_api_key() -> None:
    if os.environ.get("WANDB_API_KEY"):
        return
    if not is_kaggle():
        return
    try:
        from kaggle_secrets import UserSecretsClient
    except ImportError as exc:
        raise RuntimeError(
            "WANDB_API_KEY is not set and kaggle_secrets is unavailable."
        ) from exc
    os.environ["WANDB_API_KEY"] = UserSecretsClient().get_secret(
        "WANDB_API_KEY")


def move_to_device(sample: dict, device: torch.device) -> dict:
    return {
        key: value.to(device, non_blocking=True)
        if torch.is_tensor(value) else value
        for key, value in sample.items()
    }


def main() -> None:
    args = parse_args()
    set_seed(args.seed)

    use_wandb = args.wandb if args.wandb is not None else is_kaggle()
    if use_wandb:
        ensure_wandb_api_key()

    accelerator = Accelerator(
        mixed_precision=args.mixed_precision,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        log_with="wandb" if use_wandb else None,
    )
    device = accelerator.device

    metadata = read_metadata(args.data_dir)

    save_dir = Path(args.save_dir)
    resume_path = None
    if args.resume_from is not None or args.resume:
        resume_path = find_resume_checkpoint(save_dir, args.resume_from)

    resume_payload = None
    resume_state_dict = None
    resume_optimizer_state = None
    resume_scheduler_state = None
    start_epoch = 0
    global_step = 0
    if resume_path is not None:
        resume_payload = load_checkpoint(resume_path)
        resume_state_dict = strip_known_prefixes(
            extract_state_dict(resume_payload))
        if isinstance(resume_payload, dict):
            resume_optimizer_state = resume_payload.get("optimizer")
            resume_scheduler_state = resume_payload.get("scheduler")
            start_epoch = int(resume_payload.get("epoch", 0) or 0)
            global_step = int(resume_payload.get("global_step", 0) or 0)

    # Architecture defaults come from the command line, but a resumed
    # checkpoint always wins so the saved weights can be loaded exactly.
    model_config = {
        "hidden_size": args.hidden_size,
        "input_sequence_length": args.input_sequence_length,
        "num_mlp_hidden_layers": args.num_mlp_hidden_layers,
        "num_message_passing_steps": args.num_message_passing_steps,
    }
    if resume_state_dict is not None:
        saved_config = (
            resume_payload.get("model_config")
            if isinstance(resume_payload, dict) else None)
        if isinstance(saved_config, dict) and saved_config:
            for key in model_config:
                if key in saved_config:
                    model_config[key] = int(saved_config[key])
        else:
            # Legacy checkpoint (bare state dict): recover the architecture
            # from tensor shapes.
            model_config.update(infer_model_config(
                resume_state_dict, metadata["dim"],
                args.num_message_passing_steps))

    input_sequence_length = model_config["input_sequence_length"]
    hidden_size = model_config["hidden_size"]
    num_mlp_hidden_layers = model_config["num_mlp_hidden_layers"]
    num_message_passing_steps = model_config["num_message_passing_steps"]

    if resume_path is not None:
        accelerator.print(f"Resuming from {resume_path}")
        accelerator.print(
            f"  completed epochs: {start_epoch}, "
            f"optimizer steps: {global_step}")
        changed = [
            f"{name}={model_config[key]} (requested {getattr(args, name)})"
            for name, key in (
                ("hidden_size", "hidden_size"),
                ("input_sequence_length", "input_sequence_length"),
                ("num_mlp_hidden_layers", "num_mlp_hidden_layers"),
                ("num_message_passing_steps", "num_message_passing_steps"),
            )
            if getattr(args, name) != model_config[key]
        ]
        if changed:
            accelerator.print(
                "  using checkpoint architecture: " + ", ".join(changed))
        if resume_optimizer_state is None:
            accelerator.print(
                "  checkpoint has no optimizer state; the optimizer and "
                "scheduler will restart from the loaded weights")
        if start_epoch >= args.epochs:
            accelerator.print(
                f"Checkpoint already completed {start_epoch} epochs, which "
                f"is not less than --epochs {args.epochs}. Pass a larger "
                "--epochs to continue training.")
            return

    # Datasets stay on CPU: DataLoader workers must never initialize CUDA.
    train_dataset = OneStepDataset(
        args.data_dir, "train", metadata,
        input_sequence_length=input_sequence_length,
        device="cpu",
    )
    valid_dataset = OneStepDataset(
        args.data_dir, "valid", metadata,
        input_sequence_length=input_sequence_length,
        device="cpu",
    )

    dataloader_kwargs = {
        "batch_size": args.batch_size,
        "num_workers": args.num_workers,
        "pin_memory": device.type == "cuda",
        "persistent_workers": args.num_workers > 0,
        "collate_fn": collate_one_step,
    }
    train_dataloader = DataLoader(train_dataset, shuffle=True,
                                  **dataloader_kwargs)
    valid_dataloader = DataLoader(valid_dataset, shuffle=True,
                                  **dataloader_kwargs)

    vel_stats = Stats(mean=metadata["vel_mean"], std=metadata["vel_std"])
    # The target acceleration still contains the last velocity-noise step, so
    # its std grows like sqrt(acc_std**2 + noise_std**2) (paper, appendix).
    acc_std = torch.as_tensor(metadata["acc_std"], dtype=torch.float32)
    acc_stats = Stats(
        mean=metadata["acc_mean"],
        std=torch.sqrt(acc_std ** 2 + args.noise_std ** 2),
    )
    boundaries = torch.tensor(metadata["bounds"], dtype=torch.float32,
                              device=device)
    connectivity_radius = metadata["default_connectivity_radius"]

    node_input_size = ((input_sequence_length - 1) + 2) * metadata["dim"]
    edge_input_size = metadata["dim"] + 1
    network = EncodeProcessDecode(
        input_node_size=node_input_size,
        input_edge_size=edge_input_size,
        latent_size=hidden_size,
        output_size=metadata["dim"],
        mlp_hidden_size=hidden_size,
        mlp_num_hidden_layers=num_mlp_hidden_layers,
        num_processing_steps=num_message_passing_steps,
    ).to(device)
    simulator = LearnedSimulator(
        network=network,
        acceleration_stats=acc_stats,
        input_sequence_length=input_sequence_length,
    ).to(device)

    if resume_state_dict is not None:
        try:
            simulator.load_state_dict(resume_state_dict)
        except RuntimeError as exc:
            raise RuntimeError(
                f"Could not load '{resume_path}' into the simulator. The "
                "checkpoint architecture does not match the requested one. "
                "Check --input-sequence-length, --hidden-size, "
                "--num-mlp-hidden-layers and --num-message-passing-steps."
            ) from exc
        accelerator.print("  loaded simulator weights")

    print(f"Simulator with {sum(p.numel() for p in simulator.parameters())} parameters")

    model = OneStepTrainingModule(simulator)
    base_optimizer = Adam(model.parameters(), lr=args.lr)
    scheduler = ExponentialLR(base_optimizer, gamma=args.lr_decay)
    if resume_optimizer_state is not None:
        base_optimizer.load_state_dict(resume_optimizer_state)
    if resume_scheduler_state is not None:
        scheduler.load_state_dict(resume_scheduler_state)
    optimizer = base_optimizer

    num_parameters = sum(p.numel() for p in model.parameters())
    model, optimizer, train_dataloader, valid_dataloader = accelerator.prepare(
        model, optimizer, train_dataloader, valid_dataloader)

    if use_wandb:
        accelerator.init_trackers(
            project_name=args.wandb_project,
            config={
                **vars(args),
                "num_parameters": num_parameters,
                "device": str(device),
                "num_processes": accelerator.num_processes,
            },
            init_kwargs={"wandb": {"entity": args.wandb_entity}},
        )

    def evaluate() -> float:
        model.eval()
        local_loss = torch.zeros((), device=device)
        local_batches = torch.zeros((), device=device)

        with torch.no_grad():
            for i, sample in enumerate(valid_dataloader):
                sample = move_to_device(sample, device)
                sampled_noise = sample_noise(
                    sample["position"], sample["particle_type"],
                    args.noise_std)
                noisy_position = sample["position"] + sampled_noise
                graph = build_graph(
                    position_sequence=noisy_position,
                    n_particles_per_example=sample["n_particles_per_example"],
                    boundaries=boundaries,
                    particle_types=sample["particle_type"],
                    normalization_stats={"velocity": vel_stats},
                    connectivity_radius=connectivity_radius,
                )
                pred_acc, target_acc = model(
                    graph,
                    noisy_position,
                    sample["target_position"],
                    sampled_noise,
                )
                local_loss += masked_mse_loss(
                    pred_acc, target_acc, sample["particle_type"])
                local_batches += 1

                if (args.max_valid_batches is not None
                        and i >= args.max_valid_batches - 1):
                    break

        model.train()
        gathered_loss = accelerator.gather(local_loss)
        gathered_batches = accelerator.gather(local_batches)
        return (gathered_loss.sum() / gathered_batches.sum()).item()

    unwrapped = None

    def cleanup_model() -> None:
        """Drop model/optimizer references and empty the device cache.

        Datasets and dataloaders are intentionally left untouched. Local
        variables must be set to None, because `free_memory` only clears
        Accelerate's internal references to the objects.
        """
        nonlocal model, optimizer, simulator, network, unwrapped
        accelerator.free_memory(model, optimizer)
        model = None
        optimizer = None
        simulator = None
        network = None
        unwrapped = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.ipc_collect()

    try:
        for epoch in range(start_epoch, args.epochs):
            if hasattr(train_dataloader, "set_epoch"):
                train_dataloader.set_epoch(epoch)

            model.train()
            epoch_loss_sum = 0.0
            epoch_steps = 0
            pbar = tqdm(
                train_dataloader,
                total=len(train_dataloader),
                desc=f"Epoch {epoch + 1}/{args.epochs}",
                unit="step",
                disable=not accelerator.is_main_process,
            )

            for i, sample in enumerate(pbar):
                sample = move_to_device(sample, device)
                sampled_noise = sample_noise(
                    sample["position"], sample["particle_type"],
                    args.noise_std)
                noisy_position = sample["position"] + sampled_noise
                graph = build_graph(
                    position_sequence=noisy_position,
                    n_particles_per_example=sample["n_particles_per_example"],
                    boundaries=boundaries,
                    particle_types=sample["particle_type"],
                    normalization_stats={"velocity": vel_stats},
                    connectivity_radius=connectivity_radius,
                )

                with accelerator.accumulate(model):
                    pred_acc, target_acc = model(
                        graph,
                        noisy_position,
                        sample["target_position"],
                        sampled_noise,
                    )
                    loss = masked_mse_loss(
                        pred_acc, target_acc, sample["particle_type"])
                    accelerator.backward(loss)
                    if accelerator.sync_gradients:
                        accelerator.clip_grad_norm_(
                            model.parameters(), max_norm=1.0)
                    optimizer.step()
                    optimizer.zero_grad()

                loss_value = loss.detach().item()
                epoch_loss_sum += loss_value
                epoch_steps += 1
                pbar.set_postfix_str(f"loss={loss_value:.6f}")

                if (accelerator.is_main_process and use_wandb
                        and global_step % args.log_every_n_steps == 0):
                    accelerator.log(
                        {"train/loss": loss_value},
                        step=global_step,
                    )
                global_step += 1

                if (args.max_steps_per_epoch is not None
                        and i >= args.max_steps_per_epoch - 1):
                    break

            local_epoch_loss = torch.tensor(
                epoch_loss_sum, device=device)
            local_epoch_batches = torch.tensor(
                epoch_steps, device=device)
            gathered_loss = accelerator.gather(local_epoch_loss)
            gathered_batches = accelerator.gather(local_epoch_batches)
            epoch_loss = (gathered_loss.sum()
                          / gathered_batches.sum()).item()

            val_loss = evaluate()
            scheduler.step()
            current_lr = scheduler.get_last_lr()[0]
            accelerator.print(
                f"Epoch {epoch + 1}/{args.epochs} - "
                f"train loss: {epoch_loss:.6f} - "
                f"valid loss: {val_loss:.6f} - "
                f"lr: {current_lr:.3e}"
            )

            if accelerator.is_main_process:
                if use_wandb:
                    accelerator.log(
                        {
                            "train/epoch_loss": epoch_loss,
                            "val/loss": val_loss,
                            "train/lr": current_lr,
                        },
                        step=global_step,
                    )
                unwrapped = accelerator.unwrap_model(model)
                completed_epochs = epoch + 1
                save_checkpoint(
                    save_dir / f"epoch_{completed_epochs}.pt",
                    unwrapped.simulator,
                    optimizer,
                    scheduler,
                    completed_epochs,
                    global_step,
                    model_config,
                )
                save_checkpoint(
                    save_dir / "latest.pt",
                    unwrapped.simulator,
                    optimizer,
                    scheduler,
                    completed_epochs,
                    global_step,
                    model_config,
                )

    except KeyboardInterrupt:
        accelerator.print("Training interrupted. Cleaning up the model...")
        cleanup_model()
        raise
    except BaseException:
        accelerator.print("Training crashed. Cleaning up the model...")
        cleanup_model()
        raise
    finally:
        accelerator.wait_for_everyone()
        if use_wandb:
            accelerator.end_training()


if __name__ == "__main__":
    main()
