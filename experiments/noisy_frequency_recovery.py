"""Measure frequency recovery under noisy training observations."""

import csv
from pathlib import Path

import numpy as np
import torch

from neuralperiod.benchmark.config import BenchmarkConfig
from neuralperiod.data.periodic import (
    generate_periodic_dataset,
    sine_function,
)
from neuralperiod.evaluation.frequency_recovery import (
    is_frequency_recovered,
)
from neuralperiod.models.learned_harmonic import (
    get_frequency,
    make_learned_harmonic,
)
from neuralperiod.training.trainer import train_model
from neuralperiod.visualization.plots import (
    plot_recovery_heatmap,
)


INITIAL_FREQUENCIES = (
    0.50,
    0.60,
    0.70,
    0.80,
    0.90,
    1.00,
    1.10,
    1.20,
    1.30,
    1.40,
    1.50,
)

NOISE_LEVELS = (
    0.00,
    0.05,
    0.10,
    0.20,
    0.40,
)

NOISE_SEEDS = (0, 1, 2, 3, 4)

OUTPUT_PATH = Path(
    "results/frequency_recovery/"
    "noisy_frequency_recovery.csv"
)

HEATMAP_PATH = (
    "results/frequency_recovery/"
    "noisy_recovery_heatmap.png"
)


def main() -> None:
    """Measure recovery probability across noise and initialization."""

    config = BenchmarkConfig(
        learning_rate=1e-3,
    )

    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    rows: list[dict[str, float]] = []

    print("\nNeuralPeriod Noisy Frequency Recovery")
    print("=" * 70)

    print(
        "Noise σ | Initial ω | Recovery rate | "
        "Mean learned ω | Mean error"
    )

    print("-" * 70)

    for noise_std in NOISE_LEVELS:
        for initial_frequency in INITIAL_FREQUENCIES:
            learned_frequencies: list[float] = []

            for noise_seed in NOISE_SEEDS:
                dataset = generate_periodic_dataset(
                    function=sine_function,
                    train_start=config.train_start,
                    train_end=config.train_end,
                    test_end=config.test_end,
                    train_points=config.train_points,
                    test_points=config.test_points,
                    noise_std=noise_std,
                    noise_seed=noise_seed,
                )

                torch.manual_seed(42)

                model = make_learned_harmonic(
                    initial_frequency=initial_frequency,
                )

                train_model(
                    model=model,
                    x_train=dataset.x_train,
                    y_train=dataset.y_train,
                    epochs=config.epochs,
                    learning_rate=config.learning_rate,
                )

                learned_frequencies.append(
                    get_frequency(model)
                )

            recovered = [
                is_frequency_recovered(value)
                for value in learned_frequencies
            ]

            recovery_rate = (
                sum(recovered) / len(recovered)
            )

            mean_frequency = (
                sum(learned_frequencies)
                / len(learned_frequencies)
            )

            mean_error = (
                sum(
                    abs(value - 1.0)
                    for value in learned_frequencies
                )
                / len(learned_frequencies)
            )

            rows.append(
                {
                    "noise_std": noise_std,
                    "initial_frequency": initial_frequency,
                    "recovery_rate": recovery_rate,
                    "mean_learned_frequency": mean_frequency,
                    "mean_frequency_error": mean_error,
                }
            )

            print(
                f"{noise_std:7.2f} | "
                f"{initial_frequency:9.2f} | "
                f"{recovery_rate:12.0%} | "
                f"{mean_frequency:14.6f} | "
                f"{mean_error:10.6f}"
            )

    with OUTPUT_PATH.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=[
                "noise_std",
                "initial_frequency",
                "recovery_rate",
                "mean_learned_frequency",
                "mean_frequency_error",
            ],
        )

        writer.writeheader()
        writer.writerows(rows)

    print(
        f"\nSaved noisy recovery results to {OUTPUT_PATH}"
    )

    recovery_rates = np.array(
        [
            [
                next(
                    row["recovery_rate"]
                    for row in rows
                    if row["noise_std"] == noise_std
                    and row["initial_frequency"]
                    == initial_frequency
                )
                for initial_frequency in INITIAL_FREQUENCIES
            ]
            for noise_std in NOISE_LEVELS
        ],
        dtype=float,
    )

    plot_recovery_heatmap(
        recovery_rates=recovery_rates,
        initial_frequencies=list(INITIAL_FREQUENCIES),
        noise_levels=list(NOISE_LEVELS),
        output_path=HEATMAP_PATH,
    )

    print(
        f"Saved recovery heatmap to {HEATMAP_PATH}"
    )


if __name__ == "__main__":
    main()
