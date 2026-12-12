"""Tests for NeuralPeriod evaluation metrics."""

import pytest
import torch

from neuralperiod.evaluation.metrics import evaluate_predictions


def test_perfect_predictions_have_zero_error() -> None:
    """Perfect predictions should produce ideal metrics."""

    targets = torch.tensor([
        [1.0],
        [0.0],
        [-1.0],
    ])

    metrics = evaluate_predictions(
        targets,
        targets,
    )

    assert metrics.mse == 0.0
    assert metrics.mae == 0.0
    assert metrics.rmse == 0.0
    assert metrics.nmse == 0.0
    assert metrics.r2 == pytest.approx(1.0)


def test_known_prediction_error() -> None:
    """Metrics should return correct values for known errors."""

    predictions = torch.tensor([
        [1.0],
        [2.0],
    ])

    targets = torch.tensor([
        [0.0],
        [2.0],
    ])

    metrics = evaluate_predictions(
        predictions,
        targets,
    )

    assert metrics.mse == pytest.approx(0.5)
    assert metrics.mae == pytest.approx(0.5)
    assert metrics.rmse == pytest.approx(0.5 ** 0.5)

    # Targets [0, 2] have mean 1 and variance 1.
    assert metrics.nmse == pytest.approx(0.5)
    assert metrics.r2 == pytest.approx(0.5)


def test_zero_predictor_is_baseline_level() -> None:
    """Zero predictions on a zero-mean signal should have NMSE 1."""

    targets = torch.tensor([
        [-1.0],
        [1.0],
        [-1.0],
        [1.0],
    ])

    predictions = torch.zeros_like(targets)

    metrics = evaluate_predictions(
        predictions,
        targets,
    )

    assert metrics.nmse == pytest.approx(1.0)
    assert metrics.r2 == pytest.approx(0.0)


def test_shape_mismatch_raises_error() -> None:
    """Different prediction/target shapes should be rejected."""

    predictions = torch.zeros(10, 1)
    targets = torch.zeros(20, 1)

    with pytest.raises(ValueError):
        evaluate_predictions(
            predictions,
            targets,
        )


def test_constant_targets_raise_error() -> None:
    """NMSE and R2 are undefined for constant targets."""

    predictions = torch.zeros(10, 1)
    targets = torch.ones(10, 1)

    with pytest.raises(ValueError):
        evaluate_predictions(
            predictions,
            targets,
        )