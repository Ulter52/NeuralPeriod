"""Evaluation metrics for NeuralPeriod experiments."""

from dataclasses import dataclass

import torch


@dataclass
class EvaluationMetrics:
    """Regression metrics used to evaluate model predictions."""

    mse: float
    mae: float
    rmse: float
    nmse: float
    r2: float


def evaluate_predictions(
    predictions: torch.Tensor,
    targets: torch.Tensor,
) -> EvaluationMetrics:
    """Calculate regression metrics for predictions."""

    if predictions.shape != targets.shape:
        raise ValueError(
            "predictions and targets must have the same shape"
        )

    predictions = predictions.detach().cpu()
    targets = targets.detach().cpu()

    error = predictions - targets

    mse = torch.mean(error ** 2).item()
    mae = torch.mean(torch.abs(error)).item()
    rmse = mse ** 0.5

    target_mean = torch.mean(targets)

    target_variance = torch.mean(
        (targets - target_mean) ** 2
    ).item()

    if target_variance == 0:
        raise ValueError(
            "NMSE and R2 are undefined for constant targets"
        )

    nmse = mse / target_variance

    total_squared_error = torch.sum(
        (targets - target_mean) ** 2
    )

    residual_squared_error = torch.sum(
        (targets - predictions) ** 2
    )

    r2 = (
        1.0
        - (
            residual_squared_error
            / total_squared_error
        ).item()
    )

    return EvaluationMetrics(
        mse=mse,
        mae=mae,
        rmse=rmse,
        nmse=nmse,
        r2=r2,
    )