"""Optional training logs (CSV, plots, TensorBoard) keyed by pipeline stamp."""

from __future__ import annotations

import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

import setup_paths


def logs_root() -> Path:
    return Path(setup_paths.project_path("logs"))


def hmm_log_dir(stamp: str) -> Path:
    return logs_root() / stamp / "hmm"


def transformer_log_dir(stamp: str) -> Path:
    return logs_root() / stamp / "transformer"


def ensure_log_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def save_hmm_training_csv(rows: list[dict], path: Path) -> None:
    ensure_log_dir(path.parent)
    fieldnames = ["init", "iteration", "log_likelihood", "delta"]
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def plot_hmm_training_curves(
    curves_by_init: dict[int, list[float]],
    path: Path,
    *,
    per_init_paths: dict[int, Path] | None = None,
) -> None:
    """Plot log-likelihood vs iteration (all inits on one figure + optional per-init PNGs)."""
    from HMM.pyhhmm.utils import plot_log_likelihood_evolution

    ensure_log_dir(path.parent)

    if per_init_paths:
        for init_idx, curve in curves_by_init.items():
            plot_log_likelihood_evolution(curve, filename=str(per_init_paths[init_idx]))

    fig, ax = plt.subplots(figsize=(8, 5))
    for init_idx, curve in sorted(curves_by_init.items()):
        iters = np.arange(1, len(curve) + 1)
        ax.plot(iters, curve, label=f"init {init_idx}")
    ax.set_xlabel("# iterations")
    ax.set_ylabel("Log-likelihood")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def save_transformer_training_csv(
    train_loss: list[float],
    val_loss: list[float],
    path: Path,
) -> None:
    ensure_log_dir(path.parent)
    with path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["epoch", "train_loss", "val_loss"])
        for epoch, (tr, va) in enumerate(zip(train_loss, val_loss)):
            writer.writerow([epoch, tr, va])


def plot_transformer_loss(
    train_loss: list[float],
    val_loss: list[float],
    path: Path,
    *,
    title: str = "Training and validation loss",
) -> None:
    ensure_log_dir(path.parent)
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(train_loss, label="Training loss", color="blue")
    ax.plot(val_loss, label="Validation loss", color="red")
    ax.set_title(title)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def tensorboard_writer(log_dir: Path, experiment_name: str = "transformer"):
    """Return a SummaryWriter or None if tensorboard is not installed."""
    try:
        from torch.utils.tensorboard import SummaryWriter
    except ImportError:
        print("[training_log] tensorboard not installed; skipping TensorBoard logs")
        return None
    ensure_log_dir(log_dir)
    return SummaryWriter(log_dir=str(log_dir / experiment_name))
