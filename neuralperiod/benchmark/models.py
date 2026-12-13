"""Model registry for NeuralPeriod benchmarks."""

from dataclasses import dataclass

from neuralperiod.benchmark.runner import ModelFactory
from neuralperiod.models.constant import ConstantPredictor
from neuralperiod.models.harmonic import HarmonicModel
from neuralperiod.models.learned_harmonic import make_learned_harmonic
from neuralperiod.models.mlp import MLP
from neuralperiod.models.siren import SIREN
from neuralperiod.models.snake import Snake


@dataclass(frozen=True)
class ModelSpec:
    """Definition and training settings for a benchmark model."""

    factory: ModelFactory
    learning_rate: float


def make_mlp() -> MLP:
    """Create the standard NeuralPeriod MLP baseline."""

    return MLP(
        input_dim=1,
        hidden_dim=128,
        hidden_layers=3,
        output_dim=1,
    )


def make_siren() -> SIREN:
    """Create the standard NeuralPeriod SIREN baseline."""

    return SIREN(
        input_dim=1,
        hidden_dim=128,
        hidden_layers=3,
        output_dim=1,
        first_omega_0=30.0,
        hidden_omega_0=30.0,
    )


def make_snake_mlp() -> MLP:
    """Create the MLP baseline with Snake activations instead of Tanh."""

    return MLP(
        input_dim=1,
        hidden_dim=128,
        hidden_layers=3,
        output_dim=1,
        activation=Snake,
    )


def make_constant() -> ConstantPredictor:
    """Create the constant-prediction reference baseline."""

    return ConstantPredictor(
        output_dim=1,
    )


def make_learned_frequency() -> HarmonicModel:
    """Create a harmonic model with a learnable frequency."""

    return make_learned_harmonic(
        initial_frequency=0.8,
    )


MODELS: dict[str, ModelSpec] = {
    "constant": ModelSpec(
        factory=make_constant,
        learning_rate=1e-3,
    ),
    "mlp": ModelSpec(
        factory=make_mlp,
        learning_rate=1e-3,
    ),
    "siren": ModelSpec(
        factory=make_siren,
        learning_rate=1e-4,
    ),
    "snake": ModelSpec(
        factory=make_snake_mlp,
        learning_rate=1e-3,
    ),
    "learned_harmonic": ModelSpec(
        factory=make_learned_frequency,
        learning_rate=1e-3,
    ),
}


def get_model_spec(
    name: str,
) -> ModelSpec:
    """Return the benchmark specification for a model."""

    try:
        return MODELS[name]
    except KeyError as error:
        available = ", ".join(sorted(MODELS))

        raise ValueError(
            f"Unknown model '{name}'. "
            f"Available models: {available}"
        ) from error


def get_model_factory(
    name: str,
) -> ModelFactory:
    """Return the factory registered for a model."""

    return get_model_spec(name).factory


def list_models() -> tuple[str, ...]:
    """Return the names of all registered benchmark models."""

    return tuple(MODELS.keys())