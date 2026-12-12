"""Tests for NeuralPeriod benchmark results."""

from neuralperiod.benchmark.config import BenchmarkConfig
from neuralperiod.benchmark.result import BenchmarkResult
from neuralperiod.evaluation.metrics import EvaluationMetrics


def test_benchmark_result_stores_metadata() -> None:
    """Benchmark results should preserve experiment metadata."""

    config = BenchmarkConfig()

    training_metrics = EvaluationMetrics(
        mse=0.1,
        mae=0.2,
        rmse=0.3,
        nmse=0.4,
        r2=0.5,
    )

    extrapolation_metrics = EvaluationMetrics(
        mse=1.0,
        mae=1.1,
        rmse=1.2,
        nmse=1.3,
        r2=-0.3,
    )

    result = BenchmarkResult(
        model_name="MLP",
        dataset_name="sine",
        config=config,
        training_metrics=training_metrics,
        extrapolation_metrics=extrapolation_metrics,
    )

    assert result.model_name == "MLP"
    assert result.dataset_name == "sine"

    assert result.config.seed == 42

    assert result.training_metrics.mse == 0.1
    assert result.training_metrics.nmse == 0.4
    assert result.training_metrics.r2 == 0.5

    assert result.extrapolation_metrics.mse == 1.0
    assert result.extrapolation_metrics.nmse == 1.3
    assert result.extrapolation_metrics.r2 == -0.3


def test_benchmark_result_to_dict() -> None:
    """Benchmark results should convert to nested dictionaries."""

    result = BenchmarkResult(
        model_name="MLP",
        dataset_name="sine",
        config=BenchmarkConfig(),
        training_metrics=EvaluationMetrics(
            mse=0.1,
            mae=0.2,
            rmse=0.3,
            nmse=0.4,
            r2=0.5,
        ),
        extrapolation_metrics=EvaluationMetrics(
            mse=1.0,
            mae=1.1,
            rmse=1.2,
            nmse=1.3,
            r2=-0.3,
        ),
    )

    data = result.to_dict()

    assert data["model_name"] == "MLP"
    assert data["dataset_name"] == "sine"

    assert data["config"]["seed"] == 42

    assert data["training_metrics"]["mse"] == 0.1
    assert data["training_metrics"]["nmse"] == 0.4
    assert data["training_metrics"]["r2"] == 0.5

    assert data["extrapolation_metrics"]["mse"] == 1.0
    assert data["extrapolation_metrics"]["nmse"] == 1.3
    assert data["extrapolation_metrics"]["r2"] == -0.3