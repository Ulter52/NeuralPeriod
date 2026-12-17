"""Greedy multi-frequency search for periodic extrapolation.

A signal made of ``K`` sinusoids,

    y = b + sum_k A_k sin(w_k x + phi_k),

is linear in the amplitudes and phases once the frequencies are fixed. The
search therefore works like matching pursuit:

1. Scan the residual for the single best frequency (see ``frequency_search``).
2. Re-fit every amplitude, phase and the bias jointly by least squares.
3. Polish each frequency in turn while the others stay fixed, then repeat
   for the next component.

The result initializes a ``MultiHarmonicModel`` that extrapolates all
components beyond the training window.
"""

from dataclasses import dataclass

import numpy as np
import torch
from torch import nn

from neuralperiod.models.frequency_search import (
    _golden_section,
    _validate_pair,
    default_frequency_range,
    frequency_scan,
)


@dataclass(frozen=True)
class MultiSinusoidFit:
    """Joint least-squares fit of several sinusoids and a bias."""

    frequencies: tuple[float, ...]
    amplitudes: tuple[float, ...]
    phases: tuple[float, ...]
    bias: float
    sse: float


def _design(x: np.ndarray, frequencies) -> np.ndarray:
    columns = []

    for frequency in frequencies:
        columns.append(np.sin(frequency * x))
        columns.append(np.cos(frequency * x))

    columns.append(np.ones_like(x))

    return np.column_stack(columns)


def fit_sinusoids(x, y, frequencies) -> MultiSinusoidFit:
    """Fit amplitudes, phases and bias exactly for fixed frequencies."""

    x_array, y_array = _validate_pair(x, y)
    grid = [float(value) for value in np.asarray(frequencies).reshape(-1)]

    if not grid:
        raise ValueError("at least one frequency is required")

    if any(value <= 0 for value in grid):
        raise ValueError("frequencies must be greater than zero")

    design = _design(x_array, grid)

    coefficients, *_ = np.linalg.lstsq(design, y_array, rcond=None)
    residual = y_array - design @ coefficients

    sin_terms = coefficients[0:-1:2]
    cos_terms = coefficients[1:-1:2]

    return MultiSinusoidFit(
        frequencies=tuple(grid),
        amplitudes=tuple(float(v) for v in np.hypot(sin_terms, cos_terms)),
        phases=tuple(float(v) for v in np.arctan2(cos_terms, sin_terms)),
        bias=float(coefficients[-1]),
        sse=float(residual @ residual),
    )


def _joint_sse(x: np.ndarray, y: np.ndarray, frequencies) -> float:
    design = _design(x, frequencies)
    coefficients, *_ = np.linalg.lstsq(design, y, rcond=None)
    residual = y - design @ coefficients

    return float(residual @ residual)


def _polish(
    x: np.ndarray,
    y: np.ndarray,
    frequencies: list[float],
    cell: float,
    sweeps: int,
) -> list[float]:
    """Refine each frequency in turn while the others stay fixed."""

    polished = list(frequencies)

    for _ in range(sweeps):
        for index in range(len(polished)):
            others = polished[:index] + polished[index + 1:]

            def objective(value: float, others=others) -> float:
                return _joint_sse(x, y, others + [value])

            left = max(polished[index] - 2.0 * cell, 1e-6)
            right = polished[index] + 2.0 * cell
            polished[index] = _golden_section(objective, left, right)

    return polished


def search_frequencies(
    x,
    y,
    num_components: int = 2,
    min_frequency: float | None = None,
    max_frequency: float | None = None,
    num_frequencies: int = 4000,
    polish_sweeps: int = 3,
    min_variance_gain: float | None = None,
) -> MultiSinusoidFit:
    """Find several sinusoid frequencies by greedy search with joint re-fits.

    ``num_components`` is the maximum number of sinusoids. If
    ``min_variance_gain`` is given, a new component is kept only when it
    removes at least that fraction of the signal variance, which stops the
    search from fitting noise.
    """

    x_array, y_array = _validate_pair(x, y)

    if num_components < 1:
        raise ValueError("num_components must be at least 1")

    if polish_sweeps < 0:
        raise ValueError("polish_sweeps must not be negative")

    if min_variance_gain is not None and not 0 <= min_variance_gain < 1:
        raise ValueError("min_variance_gain must be in [0, 1)")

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
    cell = float(grid[1] - grid[0])
    total_variance = float(np.sum((y_array - y_array.mean()) ** 2))

    frequencies: list[float] = []
    current_sse = total_variance
    residual = y_array - y_array.mean()

    for _ in range(num_components):
        sse = frequency_scan(x_array, residual, grid)
        candidate = float(grid[int(np.argmin(sse))])

        trial = _polish(
            x_array,
            y_array,
            frequencies + [candidate],
            cell,
            polish_sweeps,
        )
        trial_sse = _joint_sse(x_array, y_array, trial)

        if min_variance_gain is not None:
            gain = (
                (current_sse - trial_sse) / total_variance
                if total_variance > 0
                else 0.0
            )

            if gain < min_variance_gain:
                break

        frequencies = trial
        current_sse = trial_sse

        design = _design(x_array, frequencies)
        coefficients, *_ = np.linalg.lstsq(design, y_array, rcond=None)
        residual = y_array - design @ coefficients

    if not frequencies:
        raise ValueError("no component met min_variance_gain")

    order = np.argsort(frequencies)
    ordered = [frequencies[int(i)] for i in order]

    return fit_sinusoids(x_array, y_array, ordered)


class MultiHarmonicModel(nn.Module):
    """Sum of sinusoids with explicit frequency, amplitude and phase."""

    def __init__(
        self,
        frequencies,
        *,
        learn_frequency: bool = False,
    ) -> None:
        super().__init__()

        values = torch.as_tensor(
            np.asarray(frequencies, dtype=np.float32)
        ).reshape(-1)

        if values.numel() == 0:
            raise ValueError("at least one frequency is required")

        if bool((values <= 0).any()):
            raise ValueError("frequencies must be greater than zero")

        self.amplitude = nn.Parameter(torch.ones_like(values))
        self.phase = nn.Parameter(torch.zeros_like(values))
        self.bias = nn.Parameter(torch.tensor(0.0))

        if learn_frequency:
            self.frequency = nn.Parameter(values.clone())
        else:
            self.register_buffer("frequency", values.clone())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Evaluate the sum of sinusoids for inputs of shape ``(N, 1)``."""

        waves = self.amplitude * torch.sin(
            x * self.frequency + self.phase
        )

        return waves.sum(dim=1, keepdim=True) + self.bias


def multi_harmonic_from_fit(
    fit: MultiSinusoidFit,
    *,
    learn_frequency: bool = False,
) -> MultiHarmonicModel:
    """Create a ``MultiHarmonicModel`` whose parameters equal a fit."""

    model = MultiHarmonicModel(
        fit.frequencies,
        learn_frequency=learn_frequency,
    )

    with torch.no_grad():
        model.amplitude.copy_(torch.tensor(fit.amplitudes))
        model.phase.copy_(torch.tensor(fit.phases))
        model.bias.fill_(fit.bias)

    return model


def make_searched_multi_harmonic(
    x_train,
    y_train,
    *,
    learn_frequency: bool = False,
    **search_options,
) -> MultiHarmonicModel:
    """Build a ``MultiHarmonicModel`` initialized by multi-frequency search."""

    fit = search_frequencies(x_train, y_train, **search_options)

    return multi_harmonic_from_fit(fit, learn_frequency=learn_frequency)
