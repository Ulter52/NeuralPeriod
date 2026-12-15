"""Utilities for analyzing learned-frequency recovery."""

from dataclasses import dataclass


@dataclass(frozen=True)
class FrequencyRecoveryResult:
    """Summary of frequency recovery across repeated runs."""

    initial_frequency: float
    learned_frequencies: list[float]
    recovery_rate: float
    mean_frequency_error: float


def frequency_error(
    learned_frequency: float,
    true_frequency: float = 1.0,
) -> float:
    """Return absolute error from the true frequency."""

    return abs(
        learned_frequency - true_frequency
    )


def is_frequency_recovered(
    learned_frequency: float,
    true_frequency: float = 1.0,
    tolerance: float = 0.01,
) -> bool:
    """Return whether a learned frequency is within tolerance."""

    return (
        frequency_error(
            learned_frequency,
            true_frequency,
        )
        < tolerance
    )


def summarize_frequency_recovery(
    initial_frequency: float,
    learned_frequencies: list[float],
    true_frequency: float = 1.0,
    tolerance: float = 0.01,
) -> FrequencyRecoveryResult:
    """Summarize frequency recovery across repeated runs."""

    if not learned_frequencies:
        raise ValueError(
            "At least one learned frequency is required."
        )

    recovered = [
        is_frequency_recovered(
            learned_frequency=value,
            true_frequency=true_frequency,
            tolerance=tolerance,
        )
        for value in learned_frequencies
    ]

    errors = [
        frequency_error(
            learned_frequency=value,
            true_frequency=true_frequency,
        )
        for value in learned_frequencies
    ]

    return FrequencyRecoveryResult(
        initial_frequency=initial_frequency,
        learned_frequencies=learned_frequencies,
        recovery_rate=sum(recovered) / len(recovered),
        mean_frequency_error=sum(errors) / len(errors),
    )
