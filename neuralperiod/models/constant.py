"""Constant-prediction reference baseline for NeuralPeriod."""

import torch
from torch import nn


class ConstantPredictor(nn.Module):
    """
    Predict the same learned value for every input.

    Under mean squared error the optimal constant is the mean of the
    training targets. On the periodic benchmark datasets that mean is
    close to zero, so this model acts as a "predict zero" floor: a model
    whose extrapolation error is at or above this baseline has not
    extrapolated the periodic signal.
    """

    def __init__(
        self,
        output_dim: int = 1,
    ) -> None:
        super().__init__()

        if output_dim < 1:
            raise ValueError(
                "output_dim must be at least 1"
            )

        self.output_dim = output_dim

        self.value = nn.Parameter(
            torch.zeros(output_dim)
        )

    def forward(
        self,
        x: torch.Tensor,
    ) -> torch.Tensor:
        """Return the learned constant for every input row."""

        return self.value.expand(
            x.shape[0],
            self.output_dim,
        )
