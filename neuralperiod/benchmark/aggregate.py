"""Aggregation utilities for multi-seed NeuralPeriod benchmarks."""

from dataclasses import asdict, dataclass

import numpy as np

from neuralperiod.benchmark.result import BenchmarkResult


@dataclass(frozen=True)
class MetricSummary:
    """Mean and standard deviation for a benchmark metric."""

    mean: float
    std: float


@dataclass(frozen=True)
class AggregateMetrics:
    """Aggregated metrics across multiple benchmark runs."""

    mse: MetricSummary
    mae: MetricSummary
    rmse: MetricSummary
    nmse: MetricSummary
    r2: MetricSummary


@dataclass(frozen=True)
class AggregateBenchmarkResult:
    """Aggregated benchmark result across multiple random seeds."""

    model_name: str
    dataset_name: str
    seeds: tuple[int, ...]

    training_metrics: AggregateMetrics
    extrapolation_metrics: AggregateMetrics

    def to_dict(self) -> dict:
        """Convert the aggregate result into a serializable dictionary."""

        return asdict(self)


def _summarize(
    values: list[float],
) -> MetricSummary:
    """Calculate mean and standard deviation."""

    array = np.asarray(
        values,
        dtype=np.float64,
    )

    return MetricSummary(
        mean=float(np.mean(array)),
        std=float(np.std(array)),
    )


def aggregate_results(
    results: list[BenchmarkResult],
) -> AggregateBenchmarkResult:
    """Aggregate benchmark results from multiple seeds."""

    if not results:
        raise ValueError(
            "results must contain at least one benchmark result"
        )

    model_name = results[0].model_name
    dataset_name = results[0].dataset_name

    for result in results:
        if result.model_name != model_name:
            raise ValueError(
                "all results must use the same model"
            )

        if result.dataset_name != dataset_name:
            raise ValueError(
                "all results must use the same dataset"
            )

    training = AggregateMetrics(
        mse=_summarize([
            result.training_metrics.mse
            for result in results
        ]),
        mae=_summarize([
            result.training_metrics.mae
            for result in results
        ]),
        rmse=_summarize([
            result.training_metrics.rmse
            for result in results
        ]),
        nmse=_summarize([
            result.training_metrics.nmse
            for result in results
        ]),
        r2=_summarize([
            result.training_metrics.r2
            for result in results
        ]),
    )

    extrapolation = AggregateMetrics(
        mse=_summarize([
            result.extrapolation_metrics.mse
            for result in results
        ]),
        mae=_summarize([
            result.extrapolation_metrics.mae
            for result in results
        ]),
        rmse=_summarize([
            result.extrapolation_metrics.rmse
            for result in results
        ]),
        nmse=_summarize([
            result.extrapolation_metrics.nmse
            for result in results
        ]),
        r2=_summarize([
            result.extrapolation_metrics.r2
            for result in results
        ]),
    )

    return AggregateBenchmarkResult(
        model_name=model_name,
        dataset_name=dataset_name,
        seeds=tuple(
            result.config.seed
            for result in results
        ),
        training_metrics=training,
        extrapolation_metrics=extrapolation,
    )