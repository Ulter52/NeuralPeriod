"""Tests for NeuralPeriod benchmark configuration."""

import numpy as np
import pytest

from neuralperiod.benchmark.config import BenchmarkConfig


def test_default_benchmark_configuration() -> None:
    config = BenchmarkConfig()

    assert config.train_start == 0.0
    assert np.isclose(config.train_end, 4 * np.pi)
    assert np.isclose(config.test_end, 12 * np.pi)

    assert config.train_points == 256
    assert config.test_points == 512

    assert config.epochs == 3000
    assert config.learning_rate == pytest.approx(1e-3)

    assert config.seed == 42

    assert config.noise_std == 0.0


def test_invalid_training_interval() -> None:
    with pytest.raises(ValueError):
        BenchmarkConfig(
            train_start=10.0,
            train_end=5.0,
        )


def test_invalid_extrapolation_interval() -> None:
    with pytest.raises(ValueError):
        BenchmarkConfig(
            train_end=10.0,
            test_end=5.0,
        )


def test_invalid_epoch_count() -> None:
    with pytest.raises(ValueError):
        BenchmarkConfig(
            epochs=0,
        )


def test_positional_argument_order_is_preserved() -> None:
    """Existing positional arguments should keep their meaning."""

    config = BenchmarkConfig(
        1.0,
        5.0,
        9.0,
        64,
        128,
        10,
        0.01,
        7,
    )

    assert config.train_start == 1.0
    assert config.train_end == 5.0
    assert config.test_end == 9.0

    assert config.train_points == 64
    assert config.test_points == 128

    assert config.epochs == 10
    assert config.learning_rate == pytest.approx(0.01)

    assert config.seed == 7

    assert config.noise_std == 0.0


def test_noise_std_is_accepted_after_seed() -> None:
    """noise_std is the last field, so it follows seed positionally."""

    config = BenchmarkConfig(
        0.0,
        4 * np.pi,
        12 * np.pi,
        256,
        512,
        3000,
        1e-3,
        42,
        0.25,
    )

    assert config.seed == 42
    assert config.noise_std == 0.25


@pytest.mark.parametrize(
    "noise_std",
    [
        -0.1,
        float("nan"),
        float("inf"),
        float("-inf"),
    ],
    ids=["negative", "nan", "positive_inf", "negative_inf"],
)
def test_invalid_noise_std(noise_std: float) -> None:
    """Negative and non-finite noise levels should be rejected."""

    with pytest.raises(
        ValueError,
        match="noise_std",
    ):
        BenchmarkConfig(
            noise_std=noise_std,
        )
