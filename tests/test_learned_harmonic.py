"""Tests for the learnable harmonic model utilities."""

import pytest
import torch

from neuralperiod.models.learned_harmonic import (
    get_frequency,
    make_learned_harmonic,
)
from neuralperiod.models.mlp import MLP


def test_get_frequency_returns_initial_frequency() -> None:
    """Frequency helper should expose the model frequency."""

    model = make_learned_harmonic(
        initial_frequency=0.75,
    )

    frequency = get_frequency(model)

    assert frequency == pytest.approx(0.75)


def test_get_frequency_rejects_non_harmonic_model() -> None:
    """Frequency tracking should reject incompatible models."""

    model = MLP(
        hidden_dim=16,
        hidden_layers=1,
    )

    with pytest.raises(
        TypeError,
        match="Frequency tracking requires a HarmonicModel",
    ):
        get_frequency(model)


def test_training_records_frequency_trajectory() -> None:
    """Learned harmonic frequency should be trackable during training."""

    from neuralperiod.data.periodic import generate_periodic_dataset
    from neuralperiod.training.trainer import train_model

    torch.manual_seed(42)

    dataset = generate_periodic_dataset(
        train_points=64,
        test_points=64,
    )

    model = make_learned_harmonic(
        initial_frequency=0.8,
    )

    result = train_model(
        model=model,
        x_train=dataset.x_train,
        y_train=dataset.y_train,
        epochs=20,
        learning_rate=1e-3,
        parameter_trackers={
            "frequency": get_frequency,
        },
    )

    trajectory = result.parameter_history["frequency"]

    assert len(trajectory) == 20
    assert all(
        isinstance(frequency, float)
        for frequency in trajectory
    )
    assert trajectory[-1] != pytest.approx(trajectory[0])
