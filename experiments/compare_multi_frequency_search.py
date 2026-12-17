"""Evaluate multi-frequency search on signals with several sinusoids.

For each signal and noise level the model is fitted on the training window
only and scored on the clean extrapolation window.

Methods
-------
single (K=1)   One sinusoid, as in the global frequency search.
fixed K        The true number of components is given.
auto K         Up to 5 components; stop when a new one explains less than
               1% of the signal variance.
"""

import numpy as np
import torch

from neuralperiod.data.periodic import (
    generate_periodic_dataset,
    multi_frequency_function,
)
from neuralperiod.models.multi_frequency_search import (
    multi_harmonic_from_fit,
    search_frequencies,
)


SIGNALS = {
    "multi_frequency (1, 2)": (multi_frequency_function, 2),
    "incommensurate (1, sqrt5)": (
        lambda x: np.sin(x) + 0.7 * np.sin(np.sqrt(5.0) * x),
        2,
    ),
    "three components (0.6, 1.7, 3.1)": (
        lambda x: (
            np.sin(0.6 * x)
            + 0.6 * np.sin(1.7 * x + 1.0)
            + 0.4 * np.sin(3.1 * x + 2.0)
            + 0.2
        ),
        3,
    ),
}

NOISE_LEVELS = (0.0, 0.2, 0.4)
SEEDS = (1, 2, 3, 4, 5)


def nmse(model, dataset) -> float:
    with torch.no_grad():
        prediction = model(dataset.x_test)

    error = torch.mean((prediction - dataset.y_test) ** 2)

    return (error / dataset.y_test.var(unbiased=False)).item()


def run(dataset, true_k):
    results = {}

    options = {
        "single (K=1)": {"num_components": 1},
        f"fixed K={true_k}": {"num_components": true_k},
        "auto K": {"num_components": 5, "min_variance_gain": 0.01},
    }

    for name, kwargs in options.items():
        fit = search_frequencies(dataset.x_train, dataset.y_train, **kwargs)
        results[name] = (
            nmse(multi_harmonic_from_fit(fit), dataset),
            len(fit.frequencies),
        )

    return results


def main() -> None:
    print("\nNeuralPeriod multi-frequency search")
    print(f"Median extrapolation NMSE over {len(SEEDS)} noise seeds "
          "(lower is better; 1.0 = constant predictor)\n")

    for name, (function, true_k) in SIGNALS.items():
        print(name)
        header = (
            f"{'noise':>6} | {'single (K=1)':>14} | "
            f"{'fixed K=' + str(true_k):>14} | {'auto K':>14} | auto picks K"
        )
        print(header)
        print("-" * len(header))

        for noise in NOISE_LEVELS:
            collected = {}
            chosen = []

            for seed in SEEDS:
                dataset = generate_periodic_dataset(
                    function=function,
                    noise_std=noise,
                    noise_seed=seed,
                )

                for method, (score, count) in run(dataset, true_k).items():
                    collected.setdefault(method, []).append(score)

                    if method == "auto K":
                        chosen.append(count)

            cells = [
                f"{np.median(collected[m]):>14.2e}"
                for m in ("single (K=1)", f"fixed K={true_k}", "auto K")
            ]
            correct = sum(count == true_k for count in chosen)

            print(
                f"{noise:>6.2f} | " + " | ".join(cells)
                + f" | {correct}/{len(SEEDS)} correct"
            )

        print()


if __name__ == "__main__":
    main()
