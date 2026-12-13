"""Tests for NeuralPeriod harmonic models."""

import pytest
import torch

from neuralperiod.models.harmonic import HarmonicModel


def test_harmonic_output_shape() -> None:
    """Harmonic model should return one output per input."""

    model = HarmonicModel()

    x = torch.randn(32, 1)

    output = model(x)

    assert output.shape == (32, 1)


def test_default_harmonic_matches_sine() -> None:
    """Default harmonic parameters should represent sin(x)."""

    model = HarmonicModel()

    x = torch.tensor([
        [0.0],
        [torch.pi / 2],
        [torch.pi],
        [3 * torch.pi / 2],
    ])

    output = model(x)

    expected = torch.sin(x)

    assert torch.allclose(
        output,
        expected,
        atol=1e-6,
    )


def test_fixed_frequency_is_not_trainable() -> None:
    """Fixed frequency should not be a trainable parameter."""

    model = HarmonicModel(
        frequency=1.0,
        learn_frequency=False,
    )

    parameter_names = {
        name
        for name, _ in model.named_parameters()
    }

    assert "frequency" not in parameter_names


def test_learnable_frequency_is_trainable() -> None:
    """Learnable frequency should appear as a parameter."""

    model = HarmonicModel(
        frequency=0.5,
        learn_frequency=True,
    )

    parameter_names = {
        name
        for name, _ in model.named_parameters()
    }

    assert "frequency" in parameter_names


def test_custom_frequency() -> None:
    """Harmonic model should support custom frequencies."""

    model = HarmonicModel(
        frequency=2.0,
    )

    x = torch.tensor([
        [0.0],
        [torch.pi / 4],
        [torch.pi / 2],
    ])

    output = model(x)

    expected = torch.sin(
        2.0 * x
    )

    assert torch.allclose(
        output,
        expected,
        atol=1e-6,
    )


@pytest.mark.parametrize(
    "frequency",
    [
        0.0,
        -1.0,
    ],
)
def test_invalid_frequency_rejected(
    frequency: float,
) -> None:
    """Frequency must be positive."""

    with pytest.raises(
        ValueError,
        match="frequency must be greater than zero",
    ):
        HarmonicModel(
            frequency=frequency,
        )