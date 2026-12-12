"""Tests for the NeuralPeriod benchmark model registry."""

import pytest

from neuralperiod.benchmark.models import (
    get_model_factory,
    get_model_spec,
    list_models,
)
from neuralperiod.models.constant import ConstantPredictor
from neuralperiod.models.mlp import MLP
from neuralperiod.models.siren import SIREN
from neuralperiod.models.snake import Snake


def test_registered_models() -> None:
    """Standard benchmark models should be registered."""

    models = list_models()

    assert "mlp" in models
    assert "siren" in models
    assert "snake" in models
    assert "constant" in models


def test_mlp_factory() -> None:
    """MLP registry entry should create an MLP."""

    factory = get_model_factory("mlp")

    model = factory()

    assert isinstance(model, MLP)


def test_siren_factory() -> None:
    """SIREN registry entry should create a SIREN."""

    factory = get_model_factory("siren")

    model = factory()

    assert isinstance(model, SIREN)


def test_snake_factory() -> None:
    """Snake registry entry should create an MLP with Snake activations."""

    factory = get_model_factory("snake")

    model = factory()

    assert isinstance(model, MLP)
    assert any(
        isinstance(module, Snake)
        for module in model.modules()
    )


def test_constant_factory() -> None:
    """Constant registry entry should create a ConstantPredictor."""

    factory = get_model_factory("constant")

    model = factory()

    assert isinstance(model, ConstantPredictor)


def test_factories_create_new_models() -> None:
    """Factories should return fresh model instances."""

    factory = get_model_factory("mlp")

    first = factory()
    second = factory()

    assert first is not second


def test_model_specific_learning_rates() -> None:
    """Models should expose their benchmark learning rates."""

    mlp = get_model_spec("mlp")
    siren = get_model_spec("siren")

    assert mlp.learning_rate == pytest.approx(1e-3)
    assert siren.learning_rate == pytest.approx(1e-4)


def test_unknown_model_rejected() -> None:
    """Unknown model names should raise a clear error."""

    with pytest.raises(
        ValueError,
        match="Unknown model",
    ):
        get_model_spec("does_not_exist")