"""Analyze frequency recovery across random seeds."""

import torch

from neuralperiod.benchmark.config import BenchmarkConfig
from neuralperiod.data.periodic import generate_periodic_dataset, sine_function
from neuralperiod.evaluation.metrics import evaluate_predictions
from neuralperiod.models.learned_harmonic import make_learned_harmonic
from neuralperiod.training.trainer import train_model


SEEDS = (1, 2, 3, 4, 5)

INITIAL_FREQUENCY = 0.8


def main() -> None:
    """Measure the frequency learned from the sine training interval."""

    config = BenchmarkConfig(
        learning_rate=1e-3,
    )

    print("\nNeuralPeriod Frequency Recovery")
    print("=" * 72)
    print(
        "Seed | Initial ω | Learned ω | Train MSE | Test NMSE | Test R²"
    )
    print("-" * 72)

    for seed in SEEDS:
        torch.manual_seed(seed)

        dataset = generate_periodic_dataset(
            function=sine_function,
            train_start=config.train_start,
            train_end=config.train_end,
            test_end=config.test_end,
            train_points=config.train_points,
            test_points=config.test_points,
        )

        model = make_learned_harmonic(
            initial_frequency=INITIAL_FREQUENCY,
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

        learned_frequency = float(
            model.frequency.detach().cpu().item()
        )

        print(
            f"{seed:4d} | "
            f"{INITIAL_FREQUENCY:9.6f} | "
            f"{learned_frequency:9.6f} | "
            f"{training_metrics.mse:9.8f} | "
            f"{extrapolation_metrics.nmse:9.8f} | "
            f"{extrapolation_metrics.r2:9.8f}"
        )


if __name__ == "__main__":
    main()