"""Tests for global frequency search."""

import numpy as np
import pytest
import torch

from neuralperiod.data.periodic import generate_periodic_dataset
from neuralperiod.models.frequency_search import (
    default_frequency_range,
    estimate_frequency_fft,
    fit_sinusoid,
    frequency_scan,
    make_searched_harmonic,
    search_frequency,
)


def _dataset(frequency: float, phase: float = 0.7, **kwargs):
    return generate_periodic_dataset(
        function=lambda x: np.sin(frequency * x + phase) + 0.3,
        **kwargs,
    )


@pytest.mark.parametrize("frequency", [0.3, 1.0, 2.7, 5.0])
def test_search_recovers_frequency_without_initial_guess(frequency):
    data = _dataset(frequency)

    fit = search_frequency(data.x_train, data.y_train)

    assert fit.frequency == pytest.approx(frequency, abs=1e-4)
    assert fit.amplitude == pytest.approx(1.0, abs=1e-3)
    assert fit.bias == pytest.approx(0.3, abs=1e-3)


def test_search_is_robust_to_noise():
    data = _dataset(1.0, noise_std=0.4, noise_seed=3)

    fit = search_frequency(data.x_train, data.y_train)

    assert fit.frequency == pytest.approx(1.0, abs=0.05)


def test_fit_sinusoid_is_exact_at_true_frequency():
    data = _dataset(2.0)

    fit = fit_sinusoid(data.x_train, data.y_train, 2.0)

    assert fit.sse < 1e-6
    assert fit.phase == pytest.approx(0.7, abs=1e-3)


def test_scan_minimum_is_at_true_frequency():
    data = _dataset(1.0)
    grid = np.linspace(0.3, 3.0, 541)

    sse = frequency_scan(data.x_train, data.y_train, grid)

    assert grid[int(np.argmin(sse))] == pytest.approx(1.0, abs=0.01)


def test_searched_harmonic_extrapolates_beyond_training_window():
    data = _dataset(2.7)

    model = make_searched_harmonic(data.x_train, data.y_train)

    prediction = model(data.x_test)

    assert torch.mean((prediction - data.y_test) ** 2).item() < 1e-6


def test_searched_harmonic_can_keep_frequency_fixed():
    data = _dataset(1.0)

    model = make_searched_harmonic(
        data.x_train, data.y_train, learn_frequency=False
    )

    assert not isinstance(model.frequency, torch.nn.Parameter)


def test_fft_estimate_is_close_to_true_frequency():
    data = _dataset(2.7)

    estimate = estimate_frequency_fft(data.x_train, data.y_train)

    assert estimate == pytest.approx(2.7, abs=0.05)


def test_fft_rejects_nonuniform_sampling():
    x = np.array([0.0, 0.1, 0.5, 0.6, 1.5, 2.0])
    y = np.sin(x)

    with pytest.raises(ValueError):
        estimate_frequency_fft(x, y)


def test_default_range_uses_window_and_sampling():
    x = np.linspace(0.0, 4 * np.pi, 256)

    low, high = default_frequency_range(x)

    assert low == pytest.approx(0.25)
    assert high > low


@pytest.mark.parametrize(
    "kwargs",
    [
        {"min_frequency": -1.0},
        {"min_frequency": 2.0, "max_frequency": 1.0},
        {"num_frequencies": 2},
    ],
)
def test_search_validates_arguments(kwargs):
    data = _dataset(1.0)

    with pytest.raises(ValueError):
        search_frequency(data.x_train, data.y_train, **kwargs)


def test_search_rejects_mismatched_or_non_finite_inputs():
    with pytest.raises(ValueError):
        search_frequency(np.arange(10.0), np.arange(9.0))

    with pytest.raises(ValueError):
        search_frequency(np.arange(10.0), np.full(10, np.nan))


def test_harmonic_from_fit_reproduces_the_fit():
    from neuralperiod.models.frequency_search import harmonic_from_fit

    data = _dataset(1.5)
    fit = fit_sinusoid(data.x_train, data.y_train, 1.5)

    model = harmonic_from_fit(fit)

    assert torch.mean((model(data.x_train) - data.y_train) ** 2).item() < 1e-8
