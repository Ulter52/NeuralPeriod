"""Tests for periodic dataset noise support."""

import pytest
import torch

from neuralperiod.data.periodic import generate_periodic_dataset


def test_training_noise_is_reproducible() -> None:
    """Training noise should be reproducible with a fixed seed."""

    first = generate_periodic_dataset(
        train_points=64,
        test_points=64,
        noise_std=0.1,
        noise_seed=42,
    )

    second = generate_periodic_dataset(
        train_points=64,
        test_points=64,
        noise_std=0.1,
        noise_seed=42,
    )

    assert torch.equal(
        first.y_train,
        second.y_train,
    )


def test_training_noise_does_not_change_test_targets() -> None:
    """Noise should affect training but not clean test targets."""

    clean = generate_periodic_dataset(
        train_points=64,
        test_points=64,
    )

    noisy = generate_periodic_dataset(
        train_points=64,
        test_points=64,
        noise_std=0.2,
        noise_seed=42,
    )

    assert not torch.equal(
        clean.y_train,
        noisy.y_train,
    )

    assert torch.equal(
        clean.y_test,
        noisy.y_test,
    )


def test_negative_noise_std_is_rejected() -> None:
    """Noise standard deviation cannot be negative."""

    with pytest.raises(
        ValueError,
        match="noise_std must be non-negative",
    ):
        generate_periodic_dataset(
            noise_std=-0.1,
        )
