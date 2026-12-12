"""Benchmark suite execution for NeuralPeriod."""

from dataclasses import dataclass, replace
from pathlib import Path

from neuralperiod.benchmark.aggregate import AggregateBenchmarkResult
from neuralperiod.benchmark.config import BenchmarkConfig
from neuralperiod.benchmark.datasets import get_dataset_function
from neuralperiod.benchmark.models import get_model_spec
from neuralperiod.benchmark.multiseed import MultiSeedBenchmarkRunner
from neuralperiod.benchmark.storage import (
    save_aggregate_result,
    save_benchmark_result,
)


@dataclass(frozen=True)
class SuiteResult:
    """Result produced for one model-dataset combination."""

    model_name: str
    dataset_name: str
    aggregate: AggregateBenchmarkResult


class BenchmarkSuite:
    """Run multiple models across multiple periodic datasets."""

    def __init__(
        self,
        config: BenchmarkConfig | None = None,
        seeds: tuple[int, ...] = (1, 2, 3, 4, 5),
        output_directory: str | Path = "results/benchmarks",
        device: str = "cpu",
    ) -> None:
        if not seeds:
            raise ValueError(
                "seeds must contain at least one seed"
            )

        self.config = config or BenchmarkConfig()
        self.seeds = seeds
        self.output_directory = Path(output_directory)
        self.device = device

    def run(
        self,
        model_names: tuple[str, ...],
        dataset_names: tuple[str, ...],
    ) -> list[SuiteResult]:
        """Run every requested model-dataset combination."""

        if not model_names:
            raise ValueError(
                "model_names must contain at least one model"
            )

        if not dataset_names:
            raise ValueError(
                "dataset_names must contain at least one dataset"
            )

        suite_results: list[SuiteResult] = []

        for model_name in model_names:
            model_spec = get_model_spec(model_name)

            model_factory = model_spec.factory

            model_config = replace(
                self.config,
                learning_rate=model_spec.learning_rate,
            )

            for dataset_name in dataset_names:
                function = get_dataset_function(dataset_name)

                runner = MultiSeedBenchmarkRunner(
                    config=model_config,
                    seeds=self.seeds,
                    device=self.device,
                )

                results, aggregate = runner.run(
                    model_factory=model_factory,
                    model_name=model_name,
                    function=function,
                    dataset_name=dataset_name,
                )

                output_directory = (
                    self.output_directory
                    / model_name
                    / dataset_name
                )

                for result in results:
                    save_benchmark_result(
                        result,
                        output_directory
                        / f"seed_{result.config.seed}.json",
                    )

                save_aggregate_result(
                    aggregate,
                    output_directory / "aggregate.json",
                )

                suite_results.append(
                    SuiteResult(
                        model_name=model_name,
                        dataset_name=dataset_name,
                        aggregate=aggregate,
                    )
                )

        return suite_results