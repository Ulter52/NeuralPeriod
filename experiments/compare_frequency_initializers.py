"""Compare frequency-recovery strategies for the harmonic model.

Methods
-------
gradient w0=0.8   Learned harmonic trained by Adam from the repository default.
gradient w0=0.55  Same, started outside the known recovery basin.
fft init          Zero-padded FFT peak, then exact least-squares fit.
global search     Variable-projection grid search plus refinement.

Each method is evaluated on clean extrapolation data after training on noisy
observations of a sine with the given true frequency.
"""

import numpy as np
import torch

from neuralperiod.data.periodic import generate_periodic_dataset
from neuralperiod.evaluation.frequency_recovery import is_frequency_recovered
from neuralperiod.evaluation.metrics import evaluate_predictions
from neuralperiod.models.frequency_search import (
    estimate_frequency_fft,
    fit_sinusoid,
    harmonic_from_fit,
    make_searched_harmonic,
)
from neuralperiod.models.learned_harmonic import (
    get_frequency,
    make_learned_harmonic,
)
from neuralperiod.training.trainer import train_model


TRUE_FREQUENCIES = (1.0, 2.7)
NOISE_LEVELS = (0.0, 0.2, 0.4)
SEEDS = (1, 2, 3, 4, 5)
TOLERANCE = 0.05
METHODS = (
    "gradient w0=0.8",
    "gradient w0=0.55",
    "fft init",
    "global search",
)


def run_method(method, dataset):
    if method.startswith("gradient"):
        initial = float(method.split("=")[1])
        torch.manual_seed(0)
        model = make_learned_harmonic(initial_frequency=initial)
        train_model(
            model,
            dataset.x_train,
            dataset.y_train,
            epochs=3000,
            learning_rate=1e-3,
        )
        frequency = get_frequency(model)
    elif method == "fft init":
        frequency = estimate_frequency_fft(dataset.x_train, dataset.y_train)
        model = harmonic_from_fit(
            fit_sinusoid(dataset.x_train, dataset.y_train, frequency)
        )
    else:
        model = make_searched_harmonic(dataset.x_train, dataset.y_train)
        frequency = get_frequency(model)

    with torch.no_grad():
        metrics = evaluate_predictions(model(dataset.x_test), dataset.y_test)

    return frequency, metrics.nmse


def main() -> None:
    print("\nNeuralPeriod frequency initializer comparison")
    print(f"Recovery tolerance: |learned - true| < {TOLERANCE}, "
          f"{len(SEEDS)} noise seeds per cell\n")

    for true_frequency in TRUE_FREQUENCIES:
        print(f"True frequency = {true_frequency}")
        header = f"{'noise':>6} | " + " | ".join(f"{m:>17}" for m in METHODS)
        print(header)
        print("-" * len(header))

        for noise in NOISE_LEVELS:
            cells = []
            for method in METHODS:
                hits, nmses = 0, []
                for seed in SEEDS:
                    dataset = generate_periodic_dataset(
                        function=lambda x, w=true_frequency: np.sin(w * x),
                        noise_std=noise,
                        noise_seed=seed,
                    )
                    frequency, nmse = run_method(method, dataset)
                    hits += is_frequency_recovered(
                        frequency, true_frequency, TOLERANCE
                    )
                    nmses.append(nmse)
                cells.append(
                    f"{hits}/{len(SEEDS)} nmse={np.median(nmses):.1e}"
                )
            print(f"{noise:>6.2f} | " + " | ".join(f"{c:>17}" for c in cells))
        print()


if __name__ == "__main__":
    main()
