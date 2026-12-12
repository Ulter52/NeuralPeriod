"""Tests for NeuralPeriod benchmark comparisons."""

import pytest

from neuralperiod.benchmark.comparison import (
    build_comparison_table,
    format_metric,
)


def test_format_metric() -> None:
    """Metrics should use mean ± standard deviation."""

    metric = {
        "mean": 1.234567,
        "std": 0.123456,
    }

    formatted = format_metric(metric)

    assert formatted == "1.234567 ± 0.123456"


def test_build_comparison_table() -> None:
    """Comparison should produce a Markdown table."""

    results = [
        {
            "model_name": "MLP",
            "dataset_name": "sine",
            "training_metrics": {
                "mse": {
                    "mean": 0.0001,
                    "std": 0.00001,
                },
                "mae": {
                    "mean": 0.008,
                    "std": 0.001,
                },
                "rmse": {
                    "mean": 0.01,
                    "std": 0.0005,
                },
            },
            "extrapolation_metrics": {
                "mse": {
                    "mean": 4.0,
                    "std": 0.5,
                },
                "mae": {
                    "mean": 1.5,
                    "std": 0.2,
                },
                "rmse": {
                    "mean": 2.0,
                    "std": 0.1,
                },
            },
        }
    ]

    table = build_comparison_table(results)

    assert "MLP" in table
    assert "sine" in table
    assert "4.000000 ± 0.500000" in table


def test_comparison_table_reports_training_mse() -> None:
    """Training MSE should appear before the extrapolation metrics."""

    results = [
        {
            "model_name": "SIREN",
            "dataset_name": "sine",
            "training_metrics": {
                "mse": {"mean": 0.498598, "std": 0.005694},
                "mae": {"mean": 0.6, "std": 0.01},
                "rmse": {"mean": 0.7, "std": 0.01},
            },
            "extrapolation_metrics": {
                "mse": {"mean": 0.502372, "std": 0.003616},
                "mae": {"mean": 0.636399, "std": 0.002570},
                "rmse": {"mean": 0.708777, "std": 0.002553},
            },
        }
    ]

    lines = build_comparison_table(results).splitlines()

    assert "Training MSE" in lines[0]
    assert lines[0].index("Training MSE") < lines[0].index(
        "Extrapolation MSE"
    )

    row = lines[2]

    assert row.index("0.498598 ± 0.005694") < row.index(
        "0.502372 ± 0.003616"
    )


def test_empty_comparison_rejected() -> None:
    """Comparison should reject empty input."""

    with pytest.raises(ValueError):
        build_comparison_table([])
