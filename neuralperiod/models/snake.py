"""Snake activation for periodic extrapolation experiments.

Reference
---------
Liu Ziyin, Tilman Hartwig, Masahito Ueda.
"Neural Networks Fail to Learn Periodic Functions and How to Fix It."
NeurIPS 2020.
"""

import torch
from torch import nn


class Snake(nn.Module):
    """
    Snake activation: ``x + sin^2(a * x) / a``.

    The linear term lets the network follow trends, while the
    ``sin^2`` term gives it a periodic inductive bias.

    Parameters
    ----------
    a:
        Frequency of the periodic term. Must be greater than zero.
    trainable:
        If True, ``a`` is learned during training.
    """

    # Avoids division by zero if a trainable ``a`` moves towards 0.
    EPSILON = 1e-9

    def __init__(
        self,
        a: float = 1.0,
        trainable: bool = True,
    ) -> None:
        super().__init__()

        if a <= 0:
            raise ValueError(
                "a must be greater than zero"
            )

        value = torch.tensor(float(a))

        if trainable:
            self.a = nn.Parameter(value)
        else:
            self.register_buffer("a", value)

    def forward(
        self,
        x: torch.Tensor,
    ) -> torch.Tensor:
        """Apply the Snake activation."""

        return x + torch.sin(self.a * x) ** 2 / (
            self.a + self.EPSILON
        )
