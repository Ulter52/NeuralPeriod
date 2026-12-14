"""Tests for NeuralPeriod periodic datasets."""

import numpy as np
import pytest
import torch

from neuralperiod.data.periodic import (
    generate_periodic_dataset,
    sine_function,
)


def test_dataset_shapes() -> None:
    """Dataset should return tensors with expected shapes."""

    dataset = generate_periodic_dataset(
        train_points=100,
        test_points=200,
    )

    assert dataset.x_train.shape == (100, 1)
    assert dataset.y_train.shape == (100, 1)

    assert dataset.x_test.shape == (200, 1)
    assert dataset.y_test.shape == (200, 1)


def test_dataset_uses_float32() -> None:
    """Dataset tensors should use float32 for PyTorch models."""

    dataset = generate_periodic_dataset()

    assert dataset.x_train.dtype == torch.float32
    assert dataset.y_train.dtype == torch.float32
    assert dataset.x_test.dtype == torch.float32
    assert dataset.y_test.dtype == torch.float32


def test_sine_targets_are_correct() -> None:
    """Generated targets should actually represent sin(x)."""

    dataset = generate_periodic_dataset(
        function=sine_function,
    )

    expected = torch.sin(dataset.x_train)

    assert torch.allclose(
        dataset.y_train,
        expected,
        atol=1e-6,
    )


def test_training_range() -> None:
    """Training data should cover the configured interval."""

    dataset = generate_periodic_dataset()

    assert np.isclose(
        dataset.x_train[0].item(),
        0.0,
    )

    assert np.isclose(
        dataset.x_train[-1].item(),
        4 * np.pi,
        atol=1e-5,
    )


def test_invalid_training_range_raises_error() -> None:
    """Invalid intervals should be rejected."""

    with pytest.raises(ValueError):
        generate_periodic_dataset(
            train_start=10.0,
            train_end=5.0,
        )


@pytest.mark.parametrize("phase", [0.0, np.pi / 2, -np.pi / 4])
def test_phase_shifts_targets_only(phase: float) -> None:
    options = dict(train_points=17, test_points=23)
    original = generate_periodic_dataset(**options)
    shifted = generate_periodic_dataset(phase=phase, **options)
    repeated = generate_periodic_dataset(phase=phase, **options)

    for split, size in [("train", 17), ("test", 23)]:
        x = getattr(shifted, f"x_{split}")
        y = getattr(shifted, f"y_{split}")
        assert x.shape == y.shape == (size, 1)
        assert torch.equal(x, getattr(original, f"x_{split}"))
        assert torch.equal(y, getattr(repeated, f"y_{split}"))
        torch.testing.assert_close(y, torch.sin(x + phase))
        if phase == 0:
            assert torch.equal(y, getattr(original, f"y_{split}"))


def test_input_shift_scales_angular_phase_with_frequency() -> None:
    """A pi/4 input shift advances a double-frequency sine by pi/2."""

    def double_frequency(x: np.ndarray) -> np.ndarray:
        return np.sin(2 * x)

    dataset = generate_periodic_dataset(
        function=double_frequency,
        phase=np.pi / 4,
    )

    # sin(2x + pi/2) = cos(2x), an independent reference for both splits.
    torch.testing.assert_close(dataset.y_train, torch.cos(2 * dataset.x_train))
    torch.testing.assert_close(dataset.y_test, torch.cos(2 * dataset.x_test))
