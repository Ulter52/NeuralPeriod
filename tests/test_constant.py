"""Tests for the constant-prediction baseline."""

import pytest
import torch

from neuralperiod.models.constant import ConstantPredictor
from neuralperiod.training.trainer import train_model


def test_constant_output_shape() -> None:
    """The baseline should produce one prediction per input row."""

    model = ConstantPredictor()

    x = torch.randn(32, 1)

    assert model(x).shape == (32, 1)


def test_constant_ignores_input() -> None:
    """Every input should receive the same prediction."""

    model = ConstantPredictor(output_dim=2)

    x = torch.randn(16, 1)

    output = model(x)

    assert output.shape == (16, 2)
    assert torch.all(output == output[0])


def test_constant_starts_at_zero() -> None:
    """The untrained baseline should predict zero."""

    model = ConstantPredictor()

    x = torch.randn(8, 1)

    assert torch.all(model(x) == 0.0)


def test_constant_learns_training_mean() -> None:
    """Training with MSE should move the constant to the target mean."""

    torch.manual_seed(0)

    model = ConstantPredictor()

    x_train = torch.linspace(0.0, 1.0, 64).unsqueeze(1)
    y_train = 0.3 + 0.1 * torch.randn(64, 1)

    train_model(
        model=model,
        x_train=x_train,
        y_train=y_train,
        epochs=1000,
        learning_rate=0.01,
    )

    assert model.value.item() == pytest.approx(
        y_train.mean().item(),
        abs=1e-3,
    )


def test_constant_rejects_invalid_output_dim() -> None:
    """output_dim must be at least 1."""

    with pytest.raises(ValueError):
        ConstantPredictor(output_dim=0)
