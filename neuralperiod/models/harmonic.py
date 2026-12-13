"""Explicit harmonic models for periodic extrapolation."""

import torch
from torch import nn


class HarmonicModel(nn.Module):
    """Represent a single sinusoid with explicit harmonic parameters."""

    def __init__(
        self,
        frequency: float = 1.0,
        *,
        learn_frequency: bool = False,
    ) -> None:
        super().__init__()

        if frequency <= 0:
            raise ValueError(
                "frequency must be greater than zero"
            )

        self.amplitude = nn.Parameter(
            torch.tensor(1.0)
        )

        self.phase = nn.Parameter(
            torch.tensor(0.0)
        )

        self.bias = nn.Parameter(
            torch.tensor(0.0)
        )

        frequency_tensor = torch.tensor(
            float(frequency)
        )

        if learn_frequency:
            self.frequency = nn.Parameter(
                frequency_tensor
            )
        else:
            self.register_buffer(
                "frequency",
                frequency_tensor,
            )

    def forward(
        self,
        x: torch.Tensor,
    ) -> torch.Tensor:
        """Evaluate the harmonic model."""

        return (
            self.amplitude
            * torch.sin(
                self.frequency * x
                + self.phase
            )
            + self.bias
        )