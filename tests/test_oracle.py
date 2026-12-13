"""Tests for NeuralPeriod oracle harmonic baselines."""

import torch

from neuralperiod.models.oracle import (
    make_cosine_oracle,
    make_sine_oracle,
)


def test_sine_oracle_matches_sine() -> None:
    """Sine oracle should exactly represent sin(x)."""

    model = make_sine_oracle()

    x = torch.linspace(
        0.0,
        4.0 * torch.pi,
        128,
    ).reshape(-1, 1)

    prediction = model(x)

    assert torch.allclose(
        prediction,
        torch.sin(x),
        atol=1e-6,
    )


def test_cosine_oracle_matches_cosine() -> None:
    """Cosine oracle should exactly represent cos(x)."""

    model = make_cosine_oracle()

    x = torch.linspace(
        0.0,
        4.0 * torch.pi,
        128,
    ).reshape(-1, 1)

    prediction = model(x)

    assert torch.allclose(
        prediction,
        torch.cos(x),
        atol=1e-6,
    )


def test_oracle_frequency_is_fixed() -> None:
    """Oracle frequency should not be trainable."""

    model = make_sine_oracle()

    parameter_names = {
        name
        for name, _ in model.named_parameters()
    }

    assert "frequency" not in parameter_names