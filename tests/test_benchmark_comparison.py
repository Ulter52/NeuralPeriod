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
    """Comparison should expose training and extrapolation quality."""

    results = [
        {
            "model_name": "MLP",
            "dataset_name": "sine",
            "training_metrics": {
                "mse": {
                    "mean": 0.01,
                    "std": 0.001,
                },
            },
            "extrapolation_metrics": {
                "mse": {
                    "mean": 4.0,
                    "std": 0.5,
                },
                "nmse": {
                    "mean": 8.0,
                    "std": 1.0,
                },
                "r2": {
                    "mean": -7.0,
                    "std": 1.0,
                },
            },
        }
    ]

    table = build_comparison_table(results)

    assert "Training MSE" in table
    assert "Extrapolation NMSE" in table
    assert "Extrapolation R²" in table

    assert "0.010000 ± 0.001000" in table
    assert "4.000000 ± 0.500000" in table
    assert "8.000000 ± 1.000000" in table
    assert "-7.000000 ± 1.000000" in table


def test_empty_comparison_rejected() -> None:
    """Comparison should reject empty input."""

    with pytest.raises(ValueError):
        build_comparison_table([])