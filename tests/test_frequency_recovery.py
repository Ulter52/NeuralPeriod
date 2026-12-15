"""Tests for frequency recovery analysis."""

import pytest

from neuralperiod.evaluation.frequency_recovery import (
    frequency_error,
    is_frequency_recovered,
    summarize_frequency_recovery,
)


def test_frequency_error() -> None:
    """Frequency error should measure absolute distance."""

    assert frequency_error(0.8) == pytest.approx(0.2)
    assert frequency_error(1.2) == pytest.approx(0.2)


def test_frequency_recovery_within_tolerance() -> None:
    """Values close to the true frequency should recover."""

    assert is_frequency_recovered(1.005)
    assert not is_frequency_recovered(1.05)


def test_summarize_frequency_recovery() -> None:
    """Recovery summary should aggregate repeated runs."""

    result = summarize_frequency_recovery(
        initial_frequency=0.8,
        learned_frequencies=[
            1.000,
            0.999,
            1.100,
            1.002,
        ],
    )

    assert result.initial_frequency == 0.8
    assert result.recovery_rate == pytest.approx(0.75)
    assert result.mean_frequency_error == pytest.approx(
        (0.0 + 0.001 + 0.1 + 0.002) / 4
    )


def test_summary_rejects_empty_runs() -> None:
    """Recovery summaries require at least one run."""

    with pytest.raises(
        ValueError,
        match="At least one learned frequency",
    ):
        summarize_frequency_recovery(
            initial_frequency=0.8,
            learned_frequencies=[],
        )
