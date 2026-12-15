"""Training utilities for NeuralPeriod."""

from dataclasses import dataclass, field
from typing import Callable

import torch
from torch import nn
from torch.optim import Adam


ParameterTracker = Callable[[nn.Module], float]


@dataclass
class TrainingResult:
    """Stores information produced during training."""

    losses: list[float]
    parameter_history: dict[str, list[float]] = field(
        default_factory=dict
    )


def train_model(
    model: nn.Module,
    x_train: torch.Tensor,
    y_train: torch.Tensor,
    epochs: int = 3000,
    learning_rate: float = 1e-3,
    device: str = "cpu",
    parameter_trackers: dict[str, ParameterTracker] | None = None,
) -> TrainingResult:
    """Train a neural network using mean squared error."""

    model = model.to(device)
    x_train = x_train.to(device)
    y_train = y_train.to(device)

    optimizer = Adam(
        model.parameters(),
        lr=learning_rate,
    )

    loss_function = nn.MSELoss()

    losses: list[float] = []
    trackers = parameter_trackers or {}

    parameter_history: dict[str, list[float]] = {
        name: [] for name in trackers
    }

    model.train()

    for epoch in range(epochs):
        optimizer.zero_grad()

        predictions = model(x_train)

        loss = loss_function(
            predictions,
            y_train,
        )

        loss.backward()
        optimizer.step()

        losses.append(loss.item())

        for name, tracker in trackers.items():
            parameter_history[name].append(
                float(tracker(model))
            )

        if epoch % 500 == 0:
            print(
                f"Epoch {epoch:4d}/{epochs} "
                f"| Loss: {loss.item():.6f}"
            )

    return TrainingResult(
        losses=losses,
        parameter_history=parameter_history,
    )
