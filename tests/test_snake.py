"""Tests for the Snake activation."""

import pytest
import torch

from neuralperiod.models.mlp import MLP
from neuralperiod.models.snake import Snake


def test_snake_matches_formula() -> None:
    """Snake should compute x + sin^2(a * x) / a."""

    activation = Snake(a=2.0)

    x = torch.linspace(-5.0, 5.0, 101)

    expected = x + torch.sin(2.0 * x) ** 2 / 2.0

    assert torch.allclose(
        activation(x),
        expected,
        atol=1e-6,
    )


def test_snake_preserves_shape() -> None:
    """Snake should be applied element-wise."""

    activation = Snake()

    x = torch.randn(16, 32)

    assert activation(x).shape == (16, 32)


def test_snake_frequency_is_trainable_by_default() -> None:
    """The frequency a should receive gradients when trainable."""

    activation = Snake()

    x = torch.randn(64)

    activation(x).sum().backward()

    assert isinstance(activation.a, torch.nn.Parameter)
    assert activation.a.grad is not None


def test_snake_fixed_frequency() -> None:
    """With trainable=False, a should not be a parameter."""

    activation = Snake(
        a=3.0,
        trainable=False,
    )

    assert list(activation.parameters()) == []
    assert activation.a.item() == pytest.approx(3.0)


@pytest.mark.parametrize("a", [0.0, -1.0])
def test_snake_rejects_non_positive_frequency(
    a: float,
) -> None:
    """a must be greater than zero."""

    with pytest.raises(ValueError):
        Snake(a=a)


def test_mlp_with_snake_activation() -> None:
    """MLP should accept Snake as its activation."""

    model = MLP(activation=Snake)

    x = torch.randn(32, 1)

    assert model(x).shape == (32, 1)

    snake_layers = [
        module
        for module in model.modules()
        if isinstance(module, Snake)
    ]

    assert len(snake_layers) == 3
