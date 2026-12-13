# Running NeuralPeriod benchmarks

Benchmarks measure how well a model fits a periodic signal in the training
interval and how well it predicts outside that interval. Run the commands
below from the repository root.

## Set up the environment

With Python 3.10 or later, create and activate a virtual environment using the
[development setup](../CONTRIBUTING.md#development-setup), then install the
development dependencies and run the test suite.

```sh
python -m pip install -e ".[dev]"
python -m pytest -v
```

## Run a benchmark

```sh
python -m experiments.benchmark_mlp
```

This fits the MLP on 256 sine samples from 0 to 4π and evaluates it on
512 samples from 4π to 12π. Training updates the model's weights.
Evaluation measures the fitted model's errors on each
interval. The benchmark runs both steps, prints the metrics, and saves
`results/benchmarks/mlp_sine_seed42.json`.

Run the same MLP experiment with seeds 1 through 5 to see how much the result
varies with the random seed.

```sh
python -m experiments.benchmark_mlp_multiseed
```

Look in `results/benchmarks/mlp/sine/` for `seed_1.json` through `seed_5.json`
and `aggregate.json`. The aggregate reports the mean and standard deviation
for each metric across the five seeds.

## Run the suite

```sh
python -m experiments.run_benchmark_suite --models constant
python -m experiments.run_benchmark_suite
```

The first command runs just the constant reference model. The second runs
the constant, MLP, SIREN, and Snake models on the sine, cosine, and
multi-frequency datasets with five seeds each. It takes longer because it runs
60 combinations. Both commands save results in
`results/benchmarks/<model>/<dataset>/`. Rerunning a model and dataset replaces
its saved result files. Save a copy first if you need to compare two runs.

## Read the metrics

Start with the extrapolation metrics when comparing models trained and tested
on the same intervals.

| Metric | What it measures |
| --- | --- |
| MAE | The average absolute prediction error in the original signal units. |
| MSE | The average squared error, which gives larger errors more weight. |
| RMSE | The square root of MSE, back in the original signal units. |
| NMSE | MSE divided by the target variance. A value below 1 beats predicting the mean of the evaluated targets. |
| R² | How the squared error compares to predicting that same target mean. A value below 0 means the model did worse. |

The constant model learns its prediction from the training data. Compare
its extrapolation metrics on the same dataset to see whether a new model
beats that reference.

## Add a model

1. Implement the model under [`neuralperiod/models/`](../neuralperiod/models/).
2. Add a factory function that returns a fresh model to
   [`neuralperiod/benchmark/models.py`](../neuralperiod/benchmark/models.py).
   Register it with a unique name and learning rate using `ModelSpec`.
3. If the model belongs in the standard suite, add its name to `MODELS` in
   [`experiments/run_benchmark_suite.py`](../experiments/run_benchmark_suite.py).
   Run the suite with `--models <name>` to check that model by itself.
4. Add a registry test alongside [the existing model tests](../tests/test_benchmark_models.py).
   Use the same datasets, intervals, and seeds when comparing to a baseline,
   and record the learning rate and other settings you used.
