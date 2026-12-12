"""Generate a cross-dataset NeuralPeriod benchmark comparison."""

from pathlib import Path

from neuralperiod.benchmark.storage import load_benchmark_result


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


def format_metric(metric: dict) -> str:
    """Format benchmark mean and standard deviation."""

    return (
        f"{metric['mean']:.6f} "
        f"± {metric['std']:.6f}"
    )


def main() -> None:
    """Generate the benchmark-suite comparison report."""

    rows: list[str] = []

    for model_name in MODELS:
        for dataset_name in DATASETS:
            path = (
                Path("results/benchmarks")
                / model_name
                / dataset_name
                / "aggregate.json"
            )

            result = load_benchmark_result(path)

            training = result["training_metrics"]
            extrapolation = result["extrapolation_metrics"]

            rows.append(
                "| "
                f"{model_name.upper()} | "
                f"{dataset_name} | "
                f"{format_metric(training['mse'])} | "
                f"{format_metric(extrapolation['mse'])} | "
                f"{format_metric(extrapolation['nmse'])} | "
                f"{format_metric(extrapolation['r2'])} | "
                f"{format_metric(extrapolation['mae'])} | "
                f"{format_metric(extrapolation['rmse'])} |"
            )

    table = "\n".join([
        "| Model | Dataset | Training MSE | "
        "Extrapolation MSE | Extrapolation NMSE | "
        "Extrapolation R² | Extrapolation MAE | "
        "Extrapolation RMSE |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
        *rows,
    ])

    report = (
        "# NeuralPeriod Benchmark Suite\n\n"
        "Results are reported as mean ± standard deviation "
        "across five random seeds.\n\n"
        "Training MSE measures whether a model successfully fits "
        "the observed training interval.\n\n"
        "Extrapolation NMSE compares prediction error with the "
        "variance of the unseen target signal. Values around 1 "
        "indicate performance near the trivial mean-predictor "
        "baseline, while values below 1 indicate improvement "
        "over that reference.\n\n"
        "Extrapolation R² provides the same comparison from another "
        "perspective: R² = 0 corresponds to mean-predictor-level "
        "performance, while negative values indicate performance "
        "worse than that trivial reference.\n\n"
        "The CONSTANT model predicts one learned value for every "
        "input and provides an explicit reference baseline.\n\n"
        f"{table}\n"
    )

    output_path = Path(
        "results/benchmarks/SUITE_COMPARISON.md"
    )

    output_path.write_text(
        report,
        encoding="utf-8",
    )

    print(report)

    print(
        f"Comparison saved to: {output_path}"
    )


if __name__ == "__main__":
    main()