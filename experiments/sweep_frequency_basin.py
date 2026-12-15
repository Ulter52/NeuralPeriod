"""Map the frequency-recovery basin around the true sine frequency."""

import torch

from neuralperiod.benchmark.config import BenchmarkConfig
from neuralperiod.data.periodic import (
    generate_periodic_dataset,
    sine_function,
)
from neuralperiod.evaluation.metrics import evaluate_predictions
from neuralperiod.models.learned_harmonic import (
    get_frequency,
    make_learned_harmonic,
)
from neuralperiod.training.trainer import train_model
from neuralperiod.visualization.plots import (
    plot_frequency_recovery_basin,
)


INITIAL_FREQUENCIES = tuple(
    round(0.50 + 0.05 * index, 2)
    for index in range(21)
)

OUTPUT_PATH = (
    "results/frequency_recovery/"
    "frequency_recovery_basin.png"
)


def main() -> None:
    """Measure and visualize frequency recovery across initialization."""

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

    learned_frequencies: list[float] = []

    print("\nNeuralPeriod Frequency Recovery Basin")
    print("=" * 94)

    print(
        "Initial ω | Learned ω | Train MSE | "
        "Test NMSE | Test R² | Recovered"
    )

    print("-" * 94)

    for initial_frequency in INITIAL_FREQUENCIES:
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

        model.eval()

        with torch.no_grad():
            train_predictions = model(
                dataset.x_train
            )

            test_predictions = model(
                dataset.x_test
            )

        training_metrics = evaluate_predictions(
            train_predictions,
            dataset.y_train,
        )

        extrapolation_metrics = evaluate_predictions(
            test_predictions,
            dataset.y_test,
        )

        learned_frequency = get_frequency(model)

        learned_frequencies.append(
            learned_frequency
        )

        recovered = (
            abs(learned_frequency - 1.0) < 0.01
            and extrapolation_metrics.nmse < 0.01
        )

        status = "YES" if recovered else "NO"

        print(
            f"{initial_frequency:9.2f} | "
            f"{learned_frequency:9.6f} | "
            f"{training_metrics.mse:9.6f} | "
            f"{extrapolation_metrics.nmse:9.6f} | "
            f"{extrapolation_metrics.r2:9.6f} | "
            f"{status}"
        )

    plot_frequency_recovery_basin(
        initial_frequencies=list(INITIAL_FREQUENCIES),
        learned_frequencies=learned_frequencies,
        output_path=OUTPUT_PATH,
        true_frequency=1.0,
    )

    print(
        f"\nSaved frequency recovery basin to "
        f"{OUTPUT_PATH}"
    )


if __name__ == "__main__":
    main()
