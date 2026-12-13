"""Tests for NeuralPeriod training utilities."""

import torch

from neuralperiod.data.periodic import generate_periodic_dataset
from neuralperiod.models.mlp import MLP
from neuralperiod.training.trainer import train_model


def test_training_reduces_loss() -> None:
    """Training should reduce loss on a simple periodic dataset."""

    torch.manual_seed(42)

    dataset = generate_periodic_dataset(
        train_points=64,
        test_points=64,
    )

    model = MLP(
        hidden_dim=32,
        hidden_layers=2,
    )

    result = train_model(
        model=model,
        x_train=dataset.x_train,
        y_train=dataset.y_train,
        epochs=100,
        learning_rate=1e-3,
    )

    assert len(result.losses) == 100

    assert result.losses[-1] < result.losses[0]
    

def test_training_tracks_model_parameters() -> None:
    """Training should record requested model parameter trajectories."""

    torch.manual_seed(42)

    dataset = generate_periodic_dataset(
        train_points=64,
        test_points=64,
    )

    model = MLP(
        hidden_dim=16,
        hidden_layers=1,
    )

    result = train_model(
        model=model,
        x_train=dataset.x_train,
        y_train=dataset.y_train,
        epochs=20,
        learning_rate=1e-3,
        parameter_trackers={
            "first_weight": lambda trained_model: (
                trained_model.network[0]
                .weight.detach()
                .flatten()[0]
                .item()
            ),
        },
    )

    assert "first_weight" in result.parameter_history
    assert len(result.parameter_history["first_weight"]) == 20
    assert all(
        isinstance(value, float)
        for value in result.parameter_history["first_weight"]
    )


def test_training_runs_on_noisy_dataset() -> None:
    """Training utilities should accept noisy datasets unchanged."""

    torch.manual_seed(42)

    dataset = generate_periodic_dataset(
        train_points=64,
        test_points=64,
        noise_std=0.1,
        noise_seed=42,
    )

    model = MLP(
        hidden_dim=32,
        hidden_layers=2,
    )

    result = train_model(
        model=model,
        x_train=dataset.x_train,
        y_train=dataset.y_train,
        epochs=100,
        learning_rate=1e-3,
    )

    assert len(result.losses) == 100

    assert result.losses[-1] < result.losses[0]
