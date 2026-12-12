"""Utilities for comparing NeuralPeriod benchmark results."""

from pathlib import Path

from neuralperiod.benchmark.storage import load_benchmark_result


def load_aggregate_results(
    paths: list[str | Path],
) -> list[dict]:
    """Load multiple aggregate benchmark result files."""

    results = []

    for path in paths:
        results.append(
            load_benchmark_result(path)
        )

    return results


def format_metric(
    metric: dict,
) -> str:
    """Format a mean and standard deviation."""

    return (
        f"{metric['mean']:.6f} "
        f"± {metric['std']:.6f}"
    )


def build_comparison_table(
    results: list[dict],
) -> str:
    """Create a benchmark comparison table."""

    if not results:
        raise ValueError(
            "results must contain at least one benchmark result"
        )

    lines = [
        "| Model | Dataset | Training MSE | "
        "Extrapolation MSE | Extrapolation NMSE | "
        "Extrapolation R² |",
        "| --- | --- | ---: | ---: | ---: | ---: |",
    ]

    for result in results:
        training = result["training_metrics"]
        extrapolation = result["extrapolation_metrics"]

        lines.append(
            "| "
            f"{result['model_name']} | "
            f"{result['dataset_name']} | "
            f"{format_metric(training['mse'])} | "
            f"{format_metric(extrapolation['mse'])} | "
            f"{format_metric(extrapolation['nmse'])} | "
            f"{format_metric(extrapolation['r2'])} |"
        )

    return "\n".join(lines)