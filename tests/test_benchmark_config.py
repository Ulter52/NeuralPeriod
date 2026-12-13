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

    assert config.noise_std == 0.0

    assert config.epochs == 3000
    assert config.learning_rate == pytest.approx(1e-3)

    assert config.seed == 42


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

def test_invalid_noise_std() -> None:
    with pytest.raises(ValueError):
        BenchmarkConfig(
            noise_std=-0.1,
        )
