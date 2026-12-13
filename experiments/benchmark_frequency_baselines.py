"""Benchmark explicit frequency baselines on the sine dataset."""

from pathlib import Path

import torch

from neuralperiod.benchmark.config import BenchmarkConfig
from neuralperiod.benchmark.multiseed import MultiSeedBenchmarkRunner
from neuralperiod.benchmark.storage import (
    save_aggregate_result,
    save_benchmark_result,
)
from neuralperiod.data.periodic import sine_function
from neuralperiod.models.learned_harmonic import (
    make_learned_harmonic,
)
from neuralperiod.models.oracle import make_sine_oracle


SEEDS = (1, 2, 3, 4, 5)


def make_learned_frequency_model():
    """Create the learned-frequency harmonic baseline."""

    return make_learned_harmonic(
        initial_frequency=0.8,
    )


def make_oracle_model():
    """Create the oracle-frequency harmonic baseline."""

    return make_sine_oracle()


def run_model(
    model_factory,
    model_name: str,
    learning_rate: float,
) -> None:
    """Run one frequency baseline across all seeds."""

    config = BenchmarkConfig(
        learning_rate=learning_rate,
    )

    runner = MultiSeedBenchmarkRunner(
        config=config,
        seeds=SEEDS,
    )

    results, aggregate = runner.run(
        model_factory=model_factory,
        model_name=model_name,
        function=sine_function,
        dataset_name="sine",
    )

    output_directory = (
        Path("results/benchmarks")
        / model_name
        / "sine"
    )

    for result in results:
        save_benchmark_result(
            result,
            output_directory
            / f"seed_{result.config.seed}.json",
        )

    save_aggregate_result(
        aggregate,
        output_directory / "aggregate.json",
    )

    print(f"\n{model_name}")
    print("-" * 50)

    print(
        "Training MSE:      "
        f"{aggregate.training_metrics.mse.mean:.8f}"
    )

    print(
        "Extrapolation MSE: "
        f"{aggregate.extrapolation_metrics.mse.mean:.8f}"
    )

    print(
        "Extrapolation NMSE:"
        f" {aggregate.extrapolation_metrics.nmse.mean:.8f}"
    )

    print(
        "Extrapolation R²:  "
        f"{aggregate.extrapolation_metrics.r2.mean:.8f}"
    )


def main() -> None:
    """Run learned and oracle frequency baselines."""

    torch.set_default_dtype(torch.float32)

    print("\nNeuralPeriod Frequency Baselines")
    print("=" * 50)

    run_model(
        model_factory=make_learned_frequency_model,
        model_name="learned_harmonic",
        learning_rate=1e-3,
    )

    run_model(
        model_factory=make_oracle_model,
        model_name="oracle_harmonic",
        learning_rate=1e-3,
    )


if __name__ == "__main__":
    main()