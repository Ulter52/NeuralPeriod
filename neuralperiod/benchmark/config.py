"""Configuration objects for NeuralPeriod benchmarks."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class BenchmarkConfig:
    """Defines the experimental protocol for a benchmark run."""

    train_start: float = 0.0
    train_end: float = 4 * np.pi
    test_end: float = 12 * np.pi

    train_points: int = 256
    test_points: int = 512

    noise_std: float = 0.0

    epochs: int = 3000
    learning_rate: float = 1e-3

    seed: int = 42

    def __post_init__(self) -> None:
        """Validate benchmark configuration."""

        if self.train_end <= self.train_start:
            raise ValueError(
                "train_end must be greater than train_start"
            )

        if self.test_end <= self.train_end:
            raise ValueError(
                "test_end must be greater than train_end"
            )

        if self.train_points <= 0:
            raise ValueError(
                "train_points must be greater than zero"
            )

        if self.test_points <= 0:
            raise ValueError(
                "test_points must be greater than zero"
            )

        if not np.isfinite(self.noise_std) or self.noise_std < 0:
            raise ValueError(
                "noise_std must be a finite value greater than or equal to zero"
            )

        if self.epochs <= 0:
            raise ValueError(
                "epochs must be greater than zero"
            )

        if self.learning_rate <= 0:
            raise ValueError(
                "learning_rate must be greater than zero"
            )