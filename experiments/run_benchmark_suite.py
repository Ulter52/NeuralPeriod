"""Run the complete NeuralPeriod benchmark suite."""

import argparse

from neuralperiod.benchmark.config import BenchmarkConfig
from neuralperiod.benchmark.suite import BenchmarkSuite


MODELS = (
    "constant",
    "mlp",
    "siren",
    "snake",
)

DATASETS = (
    "sine",
    "cosine",
    "multi_frequency",
)

SEEDS = (
    1,
    2,
    3,
    4,
    5,
)


def parse_args() -> argparse.Namespace:
    """Parse command-line options."""

    parser = argparse.ArgumentParser(
        description="Run the NeuralPeriod benchmark suite.",
    )

    parser.add_argument(
        "--models",
        nargs="+",
        choices=MODELS,
        default=list(MODELS),
        help="Models to run (default: all).",
    )

    return parser.parse_args()


def main() -> None:
    """Run all registered benchmark combinations."""

    models = tuple(parse_args().models)

    config = BenchmarkConfig()

    suite = BenchmarkSuite(
        config=config,
        seeds=SEEDS,
        output_directory="results/benchmarks",
    )

    print("\nNeuralPeriod Benchmark Suite")
    print("=" * 50)

    print(f"Models:   {', '.join(models)}")
    print(f"Datasets: {', '.join(DATASETS)}")
    print(f"Seeds:    {SEEDS}")

    total_runs = (
        len(models)
        * len(DATASETS)
        * len(SEEDS)
    )

    print(f"Total runs: {total_runs}")
    print("=" * 50)

    results = suite.run(
        model_names=models,
        dataset_names=DATASETS,
    )

    print("\nBenchmark Suite Complete")
    print("=" * 50)

    for result in results:
        training_mse = (
            result.aggregate
            .training_metrics
            .mse
        )

        mse = (
            result.aggregate
            .extrapolation_metrics
            .mse
        )

        print(
            f"{result.model_name:8s} "
            f"| {result.dataset_name:16s} "
            f"| Train MSE: {training_mse.mean:.6f} "
            f"| Extrapolation MSE: {mse.mean:.6f} "
            f"± {mse.std:.6f}"
        )

    print(
        "\nResults saved to results/benchmarks/"
    )


if __name__ == "__main__":
    main()