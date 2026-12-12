"""Validation utilities for NeuralPeriod benchmark results."""

from dataclasses import dataclass

from neuralperiod.benchmark.result import BenchmarkResult


@dataclass(frozen=True)
class BenchmarkValidation:
    """Diagnostic status for a completed benchmark run."""

    training_fit_ok: bool
    beats_trivial_baseline: bool
    status: str


def validate_benchmark_result(
    result: BenchmarkResult,
    training_nmse_threshold: float = 0.1,
) -> BenchmarkValidation:
    """Diagnose training fit and extrapolation quality."""

    training_fit_ok = (
        result.training_metrics.nmse
        < training_nmse_threshold
    )

    beats_trivial_baseline = (
        result.extrapolation_metrics.nmse
        < 1.0
    )

    if not training_fit_ok:
        status = "training_failure"

    elif not beats_trivial_baseline:
        status = "fit_but_no_extrapolation"

    else:
        status = "beats_trivial_baseline"

    return BenchmarkValidation(
        training_fit_ok=training_fit_ok,
        beats_trivial_baseline=beats_trivial_baseline,
        status=status,
    )