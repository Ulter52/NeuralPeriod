"""Learnable harmonic baseline for periodic extrapolation."""

from neuralperiod.models.harmonic import HarmonicModel


def make_learned_harmonic(
    initial_frequency: float = 0.8,
) -> HarmonicModel:
    """Create a harmonic model with a trainable frequency."""

    return HarmonicModel(
        frequency=initial_frequency,
        learn_frequency=True,
    )