"""Oracle harmonic baselines for periodic extrapolation."""

from neuralperiod.models.harmonic import HarmonicModel


def make_sine_oracle() -> HarmonicModel:
    """Create a harmonic model with the true sine frequency."""

    return HarmonicModel(
        frequency=1.0,
        learn_frequency=False,
    )


def make_cosine_oracle() -> HarmonicModel:
    """Create a harmonic model configured to represent cosine."""

    model = HarmonicModel(
        frequency=1.0,
        learn_frequency=False,
    )

    model.phase.data.fill_(
        1.5707963267948966
    )

    return model