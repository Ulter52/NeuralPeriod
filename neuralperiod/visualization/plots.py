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


def plot_frequency_recovery_basin(
    initial_frequencies: list[float],
    learned_frequencies: list[float],
    output_path: str,
    true_frequency: float = 1.0,
) -> None:
    """Plot final learned frequency against frequency initialization."""

    if len(initial_frequencies) != len(learned_frequencies):
        raise ValueError(
            "Initial and learned frequency lists must have equal length."
        )

    if not initial_frequencies:
        raise ValueError(
            "At least one frequency result is required."
        )

    plt.figure(figsize=(10, 6))

    plt.plot(
        initial_frequencies,
        learned_frequencies,
        marker="o",
        label="Learned frequency",
    )

    plt.axhline(
        true_frequency,
        linestyle="--",
        label=f"true ω={true_frequency:.2f}",
    )

    plt.xlabel("Initial frequency ω")
    plt.ylabel("Final learned frequency ω")

    plt.title(
        "NeuralPeriod — Frequency Recovery Basin"
    )

    plt.grid(alpha=0.2)
    plt.legend()

    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    plt.tight_layout()
    plt.savefig(path, dpi=200)
    plt.close()


def plot_recovery_heatmap(
    recovery_rates: np.ndarray,
    initial_frequencies: list[float],
    noise_levels: list[float],
    output_path: str,
) -> None:
    """Visualize recovery probability across noise and initialization."""

    expected_shape = (
        len(noise_levels),
        len(initial_frequencies),
    )

    if recovery_rates.shape != expected_shape:
        raise ValueError(
            "Recovery-rate matrix shape does not match axes."
        )

    fig, ax = plt.subplots(figsize=(12, 6))

    image = ax.imshow(
        recovery_rates,
        aspect="auto",
        origin="lower",
        vmin=0.0,
        vmax=1.0,
    )

    ax.set_xticks(
        np.arange(len(initial_frequencies))
    )
    ax.set_xticklabels(
        [
            f"{frequency:.2f}"
            for frequency in initial_frequencies
        ]
    )

    ax.set_yticks(
        np.arange(len(noise_levels))
    )
    ax.set_yticklabels(
        [
            f"{noise:.2f}"
            for noise in noise_levels
        ]
    )

    ax.set_xlabel("Initial frequency ω")
    ax.set_ylabel("Training noise σ")

    ax.set_title(
        "NeuralPeriod — Frequency Recovery Robustness"
    )

    colorbar = fig.colorbar(
        image,
        ax=ax,
    )

    colorbar.set_label(
        "Recovery probability"
    )

    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def plot_noise_robustness(
    noise_levels: list[float],
    mean_errors: list[float],
    output_path: str,
) -> None:
    """Plot mean frequency error as observational noise increases."""

    if len(noise_levels) != len(mean_errors):
        raise ValueError(
            "Noise levels and mean errors must have equal length."
        )

    if not noise_levels:
        raise ValueError(
            "At least one noise level is required."
        )

    plt.figure(figsize=(9, 5))

    plt.plot(
        noise_levels,
        mean_errors,
        marker="o",
    )

    plt.xlabel("Training noise σ")
    plt.ylabel("Mean frequency error")

    plt.title(
        "NeuralPeriod — Frequency Recovery Under Noise"
    )

    plt.grid(alpha=0.2)

    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    plt.tight_layout()
    plt.savefig(path, dpi=200)
    plt.close()
