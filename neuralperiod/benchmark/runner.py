"""Benchmark execution utilities for NeuralPeriod."""

import random
from typing import Callable

import numpy as np
import torch
from torch import nn

from neuralperiod.benchmark.config import BenchmarkConfig
from neuralperiod.benchmark.result import BenchmarkResult
from neuralperiod.data.periodic import generate_periodic_dataset
from neuralperiod.evaluation.metrics import evaluate_predictions
from neuralperiod.training.trainer import train_model


ModelFactory = Callable[[], nn.Module]
PeriodicFunction = Callable[[np.ndarray], np.ndarray]


class BenchmarkRunner:
    """Run models using a standardized NeuralPeriod benchmark protocol."""

    def __init__(
        self,
        config: BenchmarkConfig | None = None,
        device: str = "cpu",
    ) -> None:
        self.config = config or BenchmarkConfig()
        self.device = device

    def _set_seed(self) -> None:
        """Set random seeds for reproducible benchmark runs."""

        random.seed(self.config.seed)
        np.random.seed(self.config.seed)
        torch.manual_seed(self.config.seed)

        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(self.config.seed)

    def run(
        self,
        model_factory: ModelFactory,
        model_name: str,
        function: PeriodicFunction,
        dataset_name: str,
    ) -> BenchmarkResult:
        """Train and evaluate a model under the benchmark protocol."""

        # Seed BEFORE constructing the model.
        self._set_seed()

        model = model_factory()
        model = model.to(self.device)

        dataset = generate_periodic_dataset(
            function=function,
            train_start=self.config.train_start,
            train_end=self.config.train_end,
            test_end=self.config.test_end,
            train_points=self.config.train_points,
            test_points=self.config.test_points,
            noise_std=self.config.noise_std,
            noise_seed=self.config.seed,
        )

        train_model(
            model=model,
            x_train=dataset.x_train,
            y_train=dataset.y_train,
            epochs=self.config.epochs,
            learning_rate=self.config.learning_rate,
            device=self.device,
        )

        model.eval()

        with torch.no_grad():
            train_predictions = model(
                dataset.x_train.to(self.device)
            )

            test_predictions = model(
                dataset.x_test.to(self.device)
            )

        training_metrics = evaluate_predictions(
            train_predictions,
            dataset.y_train,
        )

        extrapolation_metrics = evaluate_predictions(
            test_predictions,
            dataset.y_test,
        )

        return BenchmarkResult(
            model_name=model_name,
            dataset_name=dataset_name,
            config=self.config,
            training_metrics=training_metrics,
            extrapolation_metrics=extrapolation_metrics,
        )