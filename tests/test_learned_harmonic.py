"""Tests for the learnable harmonic baseline."""

import torch

from neuralperiod.models.learned_harmonic import (
    make_learned_harmonic,
)


def test_frequency_is_trainable() -> None:
    """Learned harmonic frequency should be trainable."""

    model = make_learned_harmonic()

    parameter_names = {
        name
        for name, _ in model.named_parameters()
    }

    assert "frequency" in parameter_names


def test_default_initial_frequency() -> None:
    """Default model should start from frequency 0.8."""

    model = make_learned_harmonic()

    assert torch.isclose(
        model.frequency.detach(),
        torch.tensor(0.8),
    )


def test_custom_initial_frequency() -> None:
    """Initial frequency should be configurable."""

    model = make_learned_harmonic(
        initial_frequency=0.5,
    )

    assert torch.isclose(
        model.frequency.detach(),
        torch.tensor(0.5),
    )


def test_frequency_receives_gradient() -> None:
    """Frequency should receive gradients during optimization."""

    model = make_learned_harmonic()

    x = torch.linspace(
        0.0,
        4.0 * torch.pi,
        128,
    ).reshape(-1, 1)

    target = torch.sin(x)

    prediction = model(x)

    loss = torch.mean(
        (prediction - target) ** 2
    )

    loss.backward()

    assert model.frequency.grad is not None