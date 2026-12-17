"""Tests for greedy multi-frequency search."""

import numpy as np
import pytest
import torch

from neuralperiod.data.periodic import (
    generate_periodic_dataset,
    multi_frequency_function,
)
from neuralperiod.models.multi_frequency_search import (
    MultiHarmonicModel,
    fit_sinusoids,
    make_searched_multi_harmonic,
    multi_harmonic_from_fit,
    search_frequencies,
)


def _quasi(x):
    return np.sin(x) + 0.7 * np.sin(np.sqrt(5.0) * x)


def _three(x):
    return (
        np.sin(0.6 * x)
        + 0.6 * np.sin(1.7 * x + 1.0)
        + 0.4 * np.sin(3.1 * x + 2.0)
        + 0.2
    )


def _nmse(model, data) -> float:
    with torch.no_grad():
        prediction = model(data.x_test)

    error = torch.mean((prediction - data.y_test) ** 2)

    return (error / data.y_test.var(unbiased=False)).item()


def test_recovers_repository_multi_frequency_dataset():
    data = generate_periodic_dataset(function=multi_frequency_function)

    fit = search_frequencies(data.x_train, data.y_train, num_components=2)

    assert fit.frequencies == pytest.approx((1.0, 2.0), abs=1e-3)
    assert fit.amplitudes == pytest.approx((1.0, 0.5), abs=1e-3)


def test_recovers_incommensurate_frequencies_and_extrapolates():
    data = generate_periodic_dataset(function=_quasi)

    model = make_searched_multi_harmonic(
        data.x_train, data.y_train, num_components=2
    )

    assert _nmse(model, data) < 1e-8


def test_recovers_three_components():
    data = generate_periodic_dataset(function=_three)

    fit = search_frequencies(data.x_train, data.y_train, num_components=3)

    assert fit.frequencies == pytest.approx((0.6, 1.7, 3.1), abs=5e-3)
    assert fit.bias == pytest.approx(0.2, abs=5e-3)


def test_variance_gain_stops_before_fitting_noise():
    data = generate_periodic_dataset(
        function=_quasi, noise_std=0.2, noise_seed=1
    )

    fit = search_frequencies(
        data.x_train,
        data.y_train,
        num_components=5,
        min_variance_gain=0.01,
    )

    assert len(fit.frequencies) == 2


def test_frequencies_are_returned_in_increasing_order():
    data = generate_periodic_dataset(function=_three)

    fit = search_frequencies(data.x_train, data.y_train, num_components=3)

    assert list(fit.frequencies) == sorted(fit.frequencies)


def test_fit_sinusoids_is_exact_at_true_frequencies():
    data = generate_periodic_dataset(function=multi_frequency_function)

    fit = fit_sinusoids(data.x_train, data.y_train, [1.0, 2.0])

    assert fit.sse < 1e-6


def test_model_output_shape_and_fit_roundtrip():
    data = generate_periodic_dataset(function=multi_frequency_function)
    fit = fit_sinusoids(data.x_train, data.y_train, [1.0, 2.0])

    model = multi_harmonic_from_fit(fit)

    output = model(data.x_train)

    assert output.shape == data.y_train.shape
    assert torch.mean((output - data.y_train) ** 2).item() < 1e-8


def test_frequency_can_be_trainable_or_fixed():
    fixed = MultiHarmonicModel([1.0, 2.0])
    learned = MultiHarmonicModel([1.0, 2.0], learn_frequency=True)

    assert not isinstance(fixed.frequency, torch.nn.Parameter)
    assert isinstance(learned.frequency, torch.nn.Parameter)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"num_components": 0},
        {"polish_sweeps": -1},
        {"min_variance_gain": 1.0},
        {"min_frequency": 2.0, "max_frequency": 1.0},
        {"num_frequencies": 2},
    ],
)
def test_search_validates_arguments(kwargs):
    data = generate_periodic_dataset(function=multi_frequency_function)

    with pytest.raises(ValueError):
        search_frequencies(data.x_train, data.y_train, **kwargs)


def test_model_rejects_invalid_frequencies():
    with pytest.raises(ValueError):
        MultiHarmonicModel([])

    with pytest.raises(ValueError):
        MultiHarmonicModel([1.0, -2.0])


def test_constant_signal_with_gain_threshold_raises():
    x = np.linspace(0.0, 4 * np.pi, 256)
    y = np.full_like(x, 3.0)

    with pytest.raises(ValueError):
        search_frequencies(x, y, num_components=2, min_variance_gain=0.5)


def test_auto_selection_finds_two_components_for_harmonic_signal():
    data = generate_periodic_dataset(function=multi_frequency_function)

    fit = search_frequencies(
        data.x_train,
        data.y_train,
        num_components=5,
        min_variance_gain=0.01,
    )

    assert len(fit.frequencies) == 2
    assert fit.frequencies == pytest.approx((1.0, 2.0), abs=1e-3)
