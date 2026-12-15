"""Measure frequency recovery across initializations and random seeds."""

import torch

from neuralperiod.benchmark.config import BenchmarkConfig
from neuralperiod.data.periodic import (
    generate_periodic_dataset,
    sine_function,
)
from neuralperiod.evaluation.frequency_recovery import (
    summarize_frequency_recovery,
)
from neuralperiod.models.learned_harmonic import (
    get_frequency,
    make_learned_harmonic,
)
from neuralperiod.training.trainer import train_model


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

SEEDS = (0, 1, 2, 3, 4)


def main() -> None:
    """Measure frequency recovery over repeated seeded runs."""

    config = BenchmarkConfig(
        learning_rate=1e-3,
    )

    dataset = generate_periodic_dataset(
        function=sine_function,
        train_start=config.train_start,
        train_end=config.train_end,
        test_end=config.test_end,
        train_points=config.train_points,
        test_points=config.test_points,
    )

    print("\nNeuralPeriod Multi-Seed Frequency Recovery")
    print("=" * 72)

    print(
        "Initial ω | Recovery rate | "
        "Mean frequency error | Learned frequencies"
    )

    print("-" * 72)

    for initial_frequency in INITIAL_FREQUENCIES:
        learned_frequencies: list[float] = []

        for seed in SEEDS:
            torch.manual_seed(seed)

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

        summary = summarize_frequency_recovery(
            initial_frequency=initial_frequency,
            learned_frequencies=learned_frequencies,
        )

        frequencies = ", ".join(
            f"{value:.4f}"
            for value in summary.learned_frequencies
        )

        print(
            f"{summary.initial_frequency:9.2f} | "
            f"{summary.recovery_rate:12.0%} | "
            f"{summary.mean_frequency_error:20.6f} | "
            f"{frequencies}"
        )


if __name__ == "__main__":
    main()
