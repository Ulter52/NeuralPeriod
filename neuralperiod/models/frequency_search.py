"""Global frequency search for harmonic periodic extrapolation.

For a fixed angular frequency ``w`` the model

    y = c1 * sin(w x) + c2 * cos(w x) + b

is linear in ``(c1, c2, b)``, so the best amplitude, phase and bias can be
computed exactly by least squares. Scanning ``w`` over a grid and keeping the
frequency with the smallest residual is a global search that does not depend
on gradient descent or on a good initial frequency (the "variable projection"
idea). The result can initialize a trainable ``HarmonicModel``.
"""

from dataclasses import dataclass

import numpy as np
import torch

from neuralperiod.models.harmonic import HarmonicModel


@dataclass(frozen=True)
class SinusoidFit:
    """Exact least-squares sinusoid fit at one frequency."""

    frequency: float
    amplitude: float
    phase: float
    bias: float
    sse: float


def _as_1d(values, name: str) -> np.ndarray:
    array = np.asarray(
        values.detach().cpu().numpy()
        if isinstance(values, torch.Tensor)
        else values,
        dtype=np.float64,
    ).reshape(-1)

    if array.size == 0:
        raise ValueError(f"{name} must not be empty")

    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must be finite")

    return array


def _validate_pair(x, y) -> tuple[np.ndarray, np.ndarray]:
    x_array = _as_1d(x, "x")
    y_array = _as_1d(y, "y")

    if x_array.shape != y_array.shape:
        raise ValueError("x and y must contain the same number of samples")

    if x_array.size < 4:
        raise ValueError("at least 4 samples are required")

    return x_array, y_array


def fit_sinusoid(x, y, frequency: float) -> SinusoidFit:
    """Fit ``A sin(w x + phi) + b`` exactly for a fixed frequency."""

    x_array, y_array = _validate_pair(x, y)

    if frequency <= 0:
        raise ValueError("frequency must be greater than zero")

    design = np.column_stack(
        [
            np.sin(frequency * x_array),
            np.cos(frequency * x_array),
            np.ones_like(x_array),
        ]
    )

    coefficients, *_ = np.linalg.lstsq(design, y_array, rcond=None)
    c_sin, c_cos, bias = coefficients

    residual = y_array - design @ coefficients

    return SinusoidFit(
        frequency=float(frequency),
        amplitude=float(np.hypot(c_sin, c_cos)),
        phase=float(np.arctan2(c_cos, c_sin)),
        bias=float(bias),
        sse=float(residual @ residual),
    )


def frequency_scan(
    x,
    y,
    frequencies,
) -> np.ndarray:
    """Return the exact least-squares residual for each frequency."""

    x_array, y_array = _validate_pair(x, y)
    grid = np.asarray(frequencies, dtype=np.float64).reshape(-1)

    if grid.size == 0:
        raise ValueError("frequencies must not be empty")

    if np.any(grid <= 0):
        raise ValueError("frequencies must be greater than zero")

    # Center the data so the bias term is handled by the mean.
    x_mean_free_y = y_array - y_array.mean()
    sse = np.empty(grid.size, dtype=np.float64)

    for index, frequency in enumerate(grid):
        sin_column = np.sin(frequency * x_array)
        cos_column = np.cos(frequency * x_array)

        design = np.column_stack(
            [
                sin_column - sin_column.mean(),
                cos_column - cos_column.mean(),
            ]
        )

        coefficients, *_ = np.linalg.lstsq(
            design,
            x_mean_free_y,
            rcond=None,
        )

        residual = x_mean_free_y - design @ coefficients
        sse[index] = residual @ residual

    return sse


def default_frequency_range(x) -> tuple[float, float]:
    """Return a conservative search range for a sampled signal.

    The lower bound is half a cycle across the observation window, since a
    shorter feature cannot be told apart from a slow trend. The upper bound
    is the Nyquist frequency of the median sample spacing.
    """

    x_array = _as_1d(x, "x")
    span = float(x_array.max() - x_array.min())

    if span <= 0:
        raise ValueError("x must span a positive interval")

    spacing = float(np.median(np.diff(np.sort(x_array))))

    return np.pi / span, np.pi / spacing


def search_frequency(
    x,
    y,
    min_frequency: float | None = None,
    max_frequency: float | None = None,
    num_frequencies: int = 4000,
    refine: bool = True,
) -> SinusoidFit:
    """Find the best-fitting sinusoid frequency by global grid search.

    A coarse grid scan locates the global minimum of the least-squares
    residual. With ``refine=True`` the minimum is then polished with a
    golden-section search inside the neighboring grid cells.
    """

    x_array, y_array = _validate_pair(x, y)

    default_min, default_max = default_frequency_range(x_array)
    low = default_min if min_frequency is None else float(min_frequency)
    high = default_max if max_frequency is None else float(max_frequency)

    if low <= 0 or high <= low:
        raise ValueError(
            "frequency range must satisfy 0 < min_frequency < max_frequency"
        )

    if num_frequencies < 3:
        raise ValueError("num_frequencies must be at least 3")

    grid = np.linspace(low, high, num_frequencies)
    sse = frequency_scan(x_array, y_array, grid)
    best = int(np.argmin(sse))

    best_frequency = float(grid[best])

    if refine:
        left = float(grid[max(best - 1, 0)])
        right = float(grid[min(best + 1, grid.size - 1)])
        best_frequency = _golden_section(
            lambda value: frequency_scan(
                x_array, y_array, [value]
            )[0],
            left,
            right,
        )

    return fit_sinusoid(x_array, y_array, best_frequency)


def _golden_section(function, left: float, right: float, tol: float = 1e-8):
    """Minimize a unimodal function on ``[left, right]``."""

    ratio = (np.sqrt(5.0) - 1.0) / 2.0
    c = right - ratio * (right - left)
    d = left + ratio * (right - left)
    fc, fd = function(c), function(d)

    while abs(right - left) > tol:
        if fc < fd:
            right, d, fd = d, c, fc
            c = right - ratio * (right - left)
            fc = function(c)
        else:
            left, c, fc = c, d, fd
            d = left + ratio * (right - left)
            fd = function(d)

    return float((left + right) / 2.0)


def estimate_frequency_fft(
    x,
    y,
    padding_factor: int = 16,
) -> float:
    """Estimate the dominant angular frequency with a zero-padded FFT.

    Requires approximately uniform sampling. This is a fast baseline that
    the global search can be compared with; its resolution is limited by the
    observation window, which the search does not share.
    """

    x_array, y_array = _validate_pair(x, y)
    order = np.argsort(x_array)
    x_array, y_array = x_array[order], y_array[order]

    spacing = np.diff(x_array)

    if not np.allclose(spacing, spacing[0], rtol=1e-3, atol=1e-9):
        raise ValueError("estimate_frequency_fft requires uniform sampling")

    if padding_factor < 1:
        raise ValueError("padding_factor must be at least 1")

    centered = y_array - y_array.mean()
    size = centered.size * padding_factor

    spectrum = np.abs(np.fft.rfft(centered * np.hanning(centered.size), n=size))
    spectrum[0] = 0.0

    frequencies = 2.0 * np.pi * np.fft.rfftfreq(size, d=spacing[0])

    return float(frequencies[int(np.argmax(spectrum))])


def harmonic_from_fit(
    fit: SinusoidFit,
    *,
    learn_frequency: bool = True,
) -> HarmonicModel:
    """Create a ``HarmonicModel`` whose parameters equal a sinusoid fit."""

    model = HarmonicModel(
        frequency=fit.frequency,
        learn_frequency=learn_frequency,
    )

    with torch.no_grad():
        model.amplitude.fill_(fit.amplitude)
        model.phase.fill_(fit.phase)
        model.bias.fill_(fit.bias)

    return model


def make_searched_harmonic(
    x_train,
    y_train,
    *,
    learn_frequency: bool = True,
    **search_options,
) -> HarmonicModel:
    """Build a ``HarmonicModel`` initialized by global frequency search.

    Amplitude, phase, bias and frequency all start from the exact
    least-squares optimum, so gradient fine-tuning only has to polish them.
    """

    fit = search_frequency(x_train, y_train, **search_options)

    return harmonic_from_fit(fit, learn_frequency=learn_frequency)
