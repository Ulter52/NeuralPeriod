"""Tests for multi-seed benchmark aggregation."""

import pytest

from neuralperiod.benchmark.aggregate import aggregate_results
from neuralperiod.benchmark.config import BenchmarkConfig
from neuralperiod.benchmark.result import BenchmarkResult
from neuralperiod.evaluation.metrics import EvaluationMetrics


def make_result(
    seed: int,
    extrapolation_mse: float,
) -> BenchmarkResult:
    """Create a benchmark result for aggregation tests."""

    return BenchmarkResult(
        model_name="MLP",
        dataset_name="sine",
        config=BenchmarkConfig(
            epochs=10,
            seed=seed,
        ),
        training_metrics=EvaluationMetrics(
            mse=0.1,
            mae=0.2,
            rmse=0.3,
            nmse=0.4,
            r2=0.5,
        ),
        extrapolation_metrics=EvaluationMetrics(
            mse=extrapolation_mse,
            mae=1.0,
            rmse=1.0,
            nmse=1.0,
            r2=0.0,
        ),
    )


def test_aggregate_results_calculates_mean() -> None:
    """Aggregation should calculate the correct mean."""

    results = [
        make_result(1, 1.0),
        make_result(2, 2.0),
        make_result(3, 3.0),
    ]

    aggregate = aggregate_results(results)

    assert (
        aggregate.extrapolation_metrics.mse.mean
        == pytest.approx(2.0)
    )

    assert aggregate.seeds == (1, 2, 3)


def test_aggregate_results_rejects_empty_input() -> None:
    """Aggregation should reject an empty result list."""

    with pytest.raises(ValueError):
        aggregate_results([])