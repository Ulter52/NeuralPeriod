"""Learnable harmonic baseline for periodic extrapolation."""

from torch import nn

from neuralperiod.models.harmonic import HarmonicModel


def make_learned_harmonic(
    initial_frequency: float = 0.8,
) -> HarmonicModel:
    """Create a harmonic model with a trainable frequency."""

    return HarmonicModel(
        frequency=initial_frequency,
        learn_frequency=True,
    )


def get_frequency(model: nn.Module) -> float:
    """Return the current learned frequency of a harmonic model."""

    if not isinstance(model, HarmonicModel):
        raise TypeError(
            "Frequency tracking requires a HarmonicModel."
        )

    return float(
        model.frequency.detach().cpu().item()
    )
