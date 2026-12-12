"""Tests for NeuralPeriod benchmark result storage."""

from neuralperiod.benchmark.config import BenchmarkConfig
from neuralperiod.benchmark.result import BenchmarkResult
from neuralperiod.benchmark.storage import (
    load_benchmark_result,
    save_benchmark_result,
)
from neuralperiod.evaluation.metrics import EvaluationMetrics


def create_test_result() -> BenchmarkResult:
    """Create a benchmark result for testing."""

    return BenchmarkResult(
        model_name="TestMLP",
        dataset_name="sine",
        config=BenchmarkConfig(
            epochs=10,
        ),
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


def test_save_benchmark_result(tmp_path) -> None:
    """A benchmark result should be saved successfully."""

    result = create_test_result()

    output_path = tmp_path / "benchmark.json"

    saved_path = save_benchmark_result(
        result,
        output_path,
    )

    assert saved_path.exists()


def test_saved_result_can_be_loaded(tmp_path) -> None:
    """Saved benchmark data should be readable."""

    result = create_test_result()

    output_path = tmp_path / "benchmark.json"

    save_benchmark_result(
        result,
        output_path,
    )

    loaded = load_benchmark_result(
        output_path
    )

    assert loaded["model_name"] == "TestMLP"
    assert loaded["dataset_name"] == "sine"

    assert loaded["config"]["epochs"] == 10

    assert loaded["training_metrics"]["mse"] == 0.1
    assert loaded["training_metrics"]["nmse"] == 0.4
    assert loaded["training_metrics"]["r2"] == 0.5

    assert loaded["extrapolation_metrics"]["mse"] == 1.0
    assert loaded["extrapolation_metrics"]["nmse"] == 1.3
    assert loaded["extrapolation_metrics"]["r2"] == -0.3