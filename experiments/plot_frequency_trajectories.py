"""Visualize learned-frequency trajectories during harmonic training."""

import torch

from neuralperiod.benchmark.config import BenchmarkConfig
from neuralperiod.data.periodic import (
    generate_periodic_dataset,
    sine_function,
)
from neuralperiod.models.learned_harmonic import (
    get_frequency,
    make_learned_harmonic,
)
from neuralperiod.training.trainer import train_model
from neuralperiod.visualization.plots import (
    plot_frequency_trajectories,
)


INITIAL_FREQUENCIES = (
    0.50,
    0.70,
    0.90,
    1.10,
    1.30,
    1.50,
)

OUTPUT_PATH = (
    "results/frequency_recovery/"
    "frequency_trajectories.png"
)


def main() -> None:
    """Train harmonic models and plot their frequency trajectories."""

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

    trajectories: dict[float, list[float]] = {}

    print("\nNeuralPeriod Frequency Trajectories")
    print("=" * 60)

    for initial_frequency in INITIAL_FREQUENCIES:
        torch.manual_seed(42)

        print(
            f"\nTraining from initial frequency "
            f"ω={initial_frequency:.2f}"
        )

        model = make_learned_harmonic(
            initial_frequency=initial_frequency,
        )

        result = train_model(
            model=model,
            x_train=dataset.x_train,
            y_train=dataset.y_train,
            epochs=config.epochs,
            learning_rate=config.learning_rate,
            parameter_trackers={
                "frequency": get_frequency,
            },
        )

        trajectory = result.parameter_history["frequency"]

        trajectories[initial_frequency] = trajectory

        print(
            f"Initial ω: {initial_frequency:.4f} "
            f"→ Final ω: {trajectory[-1]:.6f}"
        )

    plot_frequency_trajectories(
        trajectories=trajectories,
        output_path=OUTPUT_PATH,
        true_frequency=1.0,
    )

    print(
        f"\nSaved frequency trajectory plot to "
        f"{OUTPUT_PATH}"
    )


if __name__ == "__main__":
    main()
