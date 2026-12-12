"""Rebuild aggregate benchmark files from existing seed results."""

from pathlib import Path

from neuralperiod.benchmark.aggregate import (
    AggregateBenchmarkResult,
    AggregateMetrics,
    MetricSummary,
)
from neuralperiod.benchmark.storage import (
    load_benchmark_result,
    save_aggregate_result,
)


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

SEEDS = (1, 2, 3, 4, 5)


def summarize(
    results: list[dict],
    section: str,
    metric: str,
) -> MetricSummary:
    """Calculate mean and standard deviation for a saved metric."""

    import numpy as np

    values = [
        result[section][metric]
        for result in results
    ]

    return MetricSummary(
        mean=float(np.mean(values)),
        std=float(np.std(values)),
    )


def build_metrics(
    results: list[dict],
    section: str,
) -> AggregateMetrics:
    """Build aggregate metrics from saved seed results."""

    return AggregateMetrics(
        mse=summarize(results, section, "mse"),
        mae=summarize(results, section, "mae"),
        rmse=summarize(results, section, "rmse"),
        nmse=summarize(results, section, "nmse"),
        r2=summarize(results, section, "r2"),
    )


def main() -> None:
    """Rebuild all benchmark aggregate files."""

    root = Path("results/benchmarks")

    for model_name in MODELS:
        for dataset_name in DATASETS:
            directory = (
                root
                / model_name
                / dataset_name
            )

            seed_results = [
                load_benchmark_result(
                    directory / f"seed_{seed}.json"
                )
                for seed in SEEDS
            ]

            aggregate = AggregateBenchmarkResult(
                model_name=model_name,
                dataset_name=dataset_name,
                seeds=SEEDS,
                training_metrics=build_metrics(
                    seed_results,
                    "training_metrics",
                ),
                extrapolation_metrics=build_metrics(
                    seed_results,
                    "extrapolation_metrics",
                ),
            )

            save_aggregate_result(
                aggregate,
                directory / "aggregate.json",
            )

            print(
                f"Rebuilt: {model_name}/{dataset_name}"
            )


if __name__ == "__main__":
    main()