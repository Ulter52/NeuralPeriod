"""Plot frequency-estimation robustness from noisy recovery results."""

import csv

from neuralperiod.visualization.plots import (
    plot_noise_robustness,
)


INPUT_PATH = (
    "results/frequency_recovery/"
    "noisy_frequency_recovery.csv"
)

OUTPUT_PATH = (
    "results/frequency_recovery/"
    "frequency_noise_robustness.png"
)

BASIN_MIN = 0.70
BASIN_MAX = 1.30


def main() -> None:
    """Plot mean frequency error within the clean recovery basin."""

    grouped_errors: dict[float, list[float]] = {}

    with open(
        INPUT_PATH,
        newline="",
        encoding="utf-8",
    ) as file:
        reader = csv.DictReader(file)

        for row in reader:
            noise_std = float(row["noise_std"])
            initial_frequency = float(
                row["initial_frequency"]
            )

            if not (
                BASIN_MIN
                <= initial_frequency
                <= BASIN_MAX
            ):
                continue

            error = float(
                row["mean_frequency_error"]
            )

            grouped_errors.setdefault(
                noise_std,
                [],
            ).append(error)

    noise_levels = sorted(grouped_errors)

    mean_errors = [
        sum(grouped_errors[noise])
        / len(grouped_errors[noise])
        for noise in noise_levels
    ]

    print(
        "\nNoise σ | Mean frequency error "
        "inside recovery basin"
    )
    print("-" * 50)

    for noise, error in zip(
        noise_levels,
        mean_errors,
    ):
        print(
            f"{noise:7.2f} | {error:.6f}"
        )

    plot_noise_robustness(
        noise_levels=noise_levels,
        mean_errors=mean_errors,
        output_path=OUTPUT_PATH,
    )

    print(
        f"\nSaved robustness plot to {OUTPUT_PATH}"
    )


if __name__ == "__main__":
    main()
