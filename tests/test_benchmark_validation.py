"""Tests for NeuralPeriod benchmark validation."""

from neuralperiod.benchmark.config import BenchmarkConfig
from neuralperiod.benchmark.result import BenchmarkResult
from neuralperiod.benchmark.validation import validate_benchmark_result
from neuralperiod.evaluation.metrics import EvaluationMetrics


def make_result(
    training_nmse: float,
    extrapolation_nmse: float,
) -> BenchmarkResult:
    """Create a benchmark result with controlled NMSE values."""

    return BenchmarkResult(
        model_name="TestModel",
        dataset_name="sine",
        config=BenchmarkConfig(
            epochs=10,
        ),
        training_metrics=EvaluationMetrics(
            mse=training_nmse,
            mae=0.0,
            rmse=0.0,
            nmse=training_nmse,
            r2=1.0 - training_nmse,
        ),
        extrapolation_metrics=EvaluationMetrics(
            mse=extrapolation_nmse,
            mae=0.0,
            rmse=0.0,
            nmse=extrapolation_nmse,
            r2=1.0 - extrapolation_nmse,
        ),
    )


def test_training_failure_detected() -> None:
    """Poor training fit should be flagged."""

    result = make_result(
        training_nmse=1.0,
        extrapolation_nmse=1.0,
    )

    validation = validate_benchmark_result(result)

    assert validation.training_fit_ok is False
    assert validation.status == "training_failure"


def test_fit_without_extrapolation_detected() -> None:
    """Good training fit with trivial test performance should be flagged."""

    result = make_result(
        training_nmse=0.01,
        extrapolation_nmse=1.2,
    )

    validation = validate_benchmark_result(result)

    assert validation.training_fit_ok is True
    assert validation.beats_trivial_baseline is False
    assert validation.status == "fit_but_no_extrapolation"


def test_useful_extrapolation_detected() -> None:
    """A fitted model below baseline NMSE should pass both checks."""

    result = make_result(
        training_nmse=0.01,
        extrapolation_nmse=0.5,
    )

    validation = validate_benchmark_result(result)

    assert validation.training_fit_ok is True
    assert validation.beats_trivial_baseline is True
    assert validation.status == "beats_trivial_baseline"