"""Visualization utilities for NeuralPeriod experiments."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch


def plot_extrapolation(
    x_train: torch.Tensor,
    y_train: torch.Tensor,
    x_test: torch.Tensor,
    y_test: torch.Tensor,
    predictions: torch.Tensor,
    output_path: str,
) -> None:
    """Visualize training data and extrapolation performance."""

    x_train_np = x_train.detach().cpu().numpy().flatten()
    y_train_np = y_train.detach().cpu().numpy().flatten()

    x_test_np = x_test.detach().cpu().numpy().flatten()
    y_test_np = y_test.detach().cpu().numpy().flatten()

    predictions_np = (
        predictions.detach().cpu().numpy().flatten()
    )

    plt.figure(figsize=(12, 6))

    plt.plot(
        x_train_np,
        y_train_np,
        label="Training target",
    )

    plt.plot(
        x_test_np,
        y_test_np,
        label="True extrapolation",
    )

    plt.plot(
        x_test_np,
        predictions_np,
        "--",
        label="Model extrapolation",
    )

    training_boundary = float(np.max(x_train_np))

    plt.axvline(
        training_boundary,
        linestyle=":",
        label="Training boundary",
    )

    plt.xlabel("x")
    plt.ylabel("y")

    plt.title(
        "NeuralPeriod — Periodic Extrapolation"
    )

    plt.legend()
    plt.grid(alpha=0.2)

    path = Path(output_path)

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    plt.tight_layout()

    plt.savefig(
        path,
        dpi=200,
    )

    plt.close()

def plot_frequency_trajectories(
    trajectories: dict[float, list[float]],
    output_path: str,
    true_frequency: float = 1.0,
) -> None:
    """Plot learned-frequency trajectories from multiple initializations."""

    if not trajectories:
        raise ValueError(
            "At least one frequency trajectory is required."
        )

    plt.figure(figsize=(10, 6))

    for initial_frequency, trajectory in sorted(
        trajectories.items()
    ):
        if not trajectory:
            continue

        epochs = np.arange(1, len(trajectory) + 1)

        plt.plot(
            epochs,
            trajectory,
            label=f"initial ω={initial_frequency:.2f}",
        )

    plt.axhline(
        true_frequency,
        linestyle="--",
        label=f"true ω={true_frequency:.2f}",
    )

    plt.xlabel("Epoch")
    plt.ylabel("Learned frequency ω")
    plt.title(
        "NeuralPeriod — Frequency Recovery Trajectories"
    )

    plt.legend()
    plt.grid(alpha=0.2)

    path = Path(output_path)

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    plt.tight_layout()

    plt.savefig(
        path,
        dpi=200,
    )

    plt.close()


def plot_frequency_trajectories(
    trajectories: dict[float, list[float]],
    output_path: str,
    true_frequency: float = 1.0,
) -> None:
    """Plot learned-frequency trajectories from multiple initializations."""

    if not trajectories:
        raise ValueError(
            "At least one frequency trajectory is required."
        )

    plt.figure(figsize=(10, 6))

    for initial_frequency, trajectory in sorted(
        trajectories.items()
    ):
        if not trajectory:
            continue

        epochs = np.arange(1, len(trajectory) + 1)

        plt.plot(
            epochs,
            trajectory,
            label=f"initial ω={initial_frequency:.2f}",
        )

    plt.axhline(
        true_frequency,
        linestyle="--",
        label=f"true ω={true_frequency:.2f}",
    )

    plt.xlabel("Epoch")
    plt.ylabel("Learned frequency ω")
    plt.title("NeuralPeriod — Frequency Recovery Trajectories")

    plt.legend()
    plt.grid(alpha=0.2)

    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    plt.tight_layout()
    plt.savefig(path, dpi=200)
    plt.close()
