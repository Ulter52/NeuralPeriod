"""Periodic dataset generation utilities for NeuralPeriod."""

from dataclasses import dataclass
from typing import Callable

import numpy as np
import torch
from torch import Tensor


@dataclass
class PeriodicDataset:
    """Container for training and extrapolation data."""

    x_train: Tensor
    y_train: Tensor
    x_test: Tensor
    y_test: Tensor


def sine_function(x: np.ndarray) -> np.ndarray:
    """Standard sine wave."""
    return np.sin(x)


def cosine_function(x: np.ndarray) -> np.ndarray:
    """Standard cosine wave."""
    return np.cos(x)


def multi_frequency_function(x: np.ndarray) -> np.ndarray:
    """Periodic signal containing multiple frequencies."""
    return np.sin(x) + 0.5 * np.sin(2 * x)


def generate_periodic_dataset(
    function: Callable[[np.ndarray], np.ndarray] = sine_function,
    train_start: float = 0.0,
    train_end: float = 4 * np.pi,
    test_end: float = 12 * np.pi,
    train_points: int = 256,
    test_points: int = 512,
    phase: float = 0.0,
    noise_std: float = 0.0,
    noise_seed: int | None = None,
) -> PeriodicDataset:
    """
    Generate training and extrapolation samples from a periodic function.

    Optional Gaussian noise is applied only to training targets. The
    extrapolation targets remain clean so evaluation measures recovery of
    the underlying periodic signal rather than reproduction of noise.

    Parameters
    ----------
    function:
        Periodic function used to generate targets.
    train_start:
        Beginning of the training interval.
    train_end:
        End of the training interval.
    test_end:
        End of the extrapolation interval.
    train_points:
        Number of training samples.
    test_points:
        Number of extrapolation samples.
    phase:
        Input-domain shift in the same units as x.
    noise_std:
        Standard deviation of Gaussian noise added to training targets.
    noise_seed:
        Optional random seed controlling training noise generation.

    Returns
    -------
    PeriodicDataset
        PyTorch tensors containing training and extrapolation data.
    """

    if train_end <= train_start:
        raise ValueError(
            "train_end must be greater than train_start"
        )

    if test_end <= train_end:
        raise ValueError(
            "test_end must be greater than train_end"
        )

    if train_points <= 0:
        raise ValueError(
            "train_points must be greater than zero"
        )

    if test_points <= 0:
        raise ValueError(
            "test_points must be greater than zero"
        )

    if not np.isfinite(noise_std):
        raise ValueError(
            "noise_std must be finite"
        )

    if noise_std < 0:
        raise ValueError(
            "noise_std must be non-negative"
        )

    x_train = np.linspace(
        train_start,
        train_end,
        train_points,
        dtype=np.float32,
    )

    x_test = np.linspace(
        train_end,
        test_end,
        test_points,
        dtype=np.float32,
    )

    y_train = function(
        x_train + phase
    ).astype(np.float32)

    y_test = function(
        x_test + phase
    ).astype(np.float32)

    if noise_std > 0:
        rng = np.random.default_rng(
            noise_seed
        )

        noise = rng.normal(
            loc=0.0,
            scale=noise_std,
            size=y_train.shape,
        ).astype(np.float32)

        y_train = y_train + noise

    return PeriodicDataset(
        x_train=torch.from_numpy(x_train).unsqueeze(1),
        y_train=torch.from_numpy(y_train).unsqueeze(1),
        x_test=torch.from_numpy(x_test).unsqueeze(1),
        y_test=torch.from_numpy(y_test).unsqueeze(1),
    )
