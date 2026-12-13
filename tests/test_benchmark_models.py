"""Tests for the NeuralPeriod benchmark model registry."""

import pytest

from neuralperiod.benchmark.models import (
    get_model_factory,
    get_model_spec,
    list_models,
)
from neuralperiod.models.constant import ConstantPredictor
from neuralperiod.models.harmonic import HarmonicModel
from neuralperiod.models.mlp import MLP
from neuralperiod.models.siren import SIREN


def test_registered_models() -> None:
    """Standard benchmark models should be registered."""

    models = list_models()

    assert "constant" in models
    assert "mlp" in models
    assert "siren" in models
    assert "snake" in models
    assert "learned_harmonic" in models


def test_constant_factory() -> None:
    """Constant registry entry should create a constant predictor."""

    factory = get_model_factory("constant")

    model = factory()

    assert isinstance(
        model,
        ConstantPredictor,
    )


def test_mlp_factory() -> None:
    """MLP registry entry should create an MLP."""

    factory = get_model_factory("mlp")

    model = factory()

    assert isinstance(
        model,
        MLP,
    )


def test_siren_factory() -> None:
    """SIREN registry entry should create a SIREN."""

    factory = get_model_factory("siren")

    model = factory()

    assert isinstance(
        model,
        SIREN,
    )


def test_snake_factory() -> None:
    """Snake registry entry should create an MLP."""

    factory = get_model_factory("snake")

    model = factory()

    assert isinstance(
        model,
        MLP,
    )


def test_learned_harmonic_factory() -> None:
    """Registry should create a learnable harmonic model."""

    factory = get_model_factory(
        "learned_harmonic"
    )

    model = factory()

    assert isinstance(
        model,
        HarmonicModel,
    )

    parameter_names = {
        name
        for name, _ in model.named_parameters()
    }

    assert "frequency" in parameter_names


def test_factories_create_new_models() -> None:
    """Factories should return fresh model instances."""

    factory = get_model_factory("mlp")

    first = factory()
    second = factory()

    assert first is not second


def test_model_specific_learning_rates() -> None:
    """Models should expose their benchmark learning rates."""

    constant = get_model_spec("constant")
    mlp = get_model_spec("mlp")
    siren = get_model_spec("siren")
    snake = get_model_spec("snake")
    learned_harmonic = get_model_spec(
        "learned_harmonic"
    )

    assert constant.learning_rate == pytest.approx(
        1e-3
    )

    assert mlp.learning_rate == pytest.approx(
        1e-3
    )

    assert siren.learning_rate == pytest.approx(
        1e-4
    )

    assert snake.learning_rate == pytest.approx(
        1e-3
    )

    assert (
        learned_harmonic.learning_rate
        == pytest.approx(1e-3)
    )


def test_unknown_model_rejected() -> None:
    """Unknown model names should raise a clear error."""

    with pytest.raises(
        ValueError,
        match="Unknown model",
    ):
        get_model_spec(
            "does_not_exist"
        )