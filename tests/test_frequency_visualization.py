"""Tests for frequency-recovery visualizations."""

from pathlib import Path

import pytest

from neuralperiod.visualization.plots import (
    plot_frequency_trajectories,
)


def test_plot_frequency_trajectories_creates_file(
    tmp_path: Path,
) -> None:
    """Trajectory plotting should create an output image."""

    output_path = tmp_path / "trajectory.png"

    trajectories = {
        0.5: [0.50, 0.55, 0.63],
        0.8: [0.80, 0.84, 0.90],
        1.2: [1.20, 1.15, 1.09],
    }

    plot_frequency_trajectories(
        trajectories=trajectories,
        output_path=str(output_path),
        true_frequency=1.0,
    )

    assert output_path.exists()
    assert output_path.stat().st_size > 0


def test_plot_frequency_trajectories_rejects_empty_input(
    tmp_path: Path,
) -> None:
    """Trajectory plotting should reject empty input."""

    output_path = tmp_path / "trajectory.png"

    with pytest.raises(
        ValueError,
        match="At least one frequency trajectory",
    ):
        plot_frequency_trajectories(
            trajectories={},
            output_path=str(output_path),
        )


def test_plot_frequency_recovery_basin_creates_file(
    tmp_path: Path,
) -> None:
    """Recovery-basin plotting should create an image."""

    from neuralperiod.visualization.plots import (
        plot_frequency_recovery_basin,
    )

    output_path = tmp_path / "basin.png"

    plot_frequency_recovery_basin(
        initial_frequencies=[0.5, 0.8, 1.0, 1.2, 1.5],
        learned_frequencies=[0.2, 1.0, 1.0, 1.0, 1.7],
        output_path=str(output_path),
    )

    assert output_path.exists()
    assert output_path.stat().st_size > 0


def test_plot_frequency_recovery_basin_rejects_mismatched_data(
    tmp_path: Path,
) -> None:
    """Recovery-basin plotting should require aligned results."""

    from neuralperiod.visualization.plots import (
        plot_frequency_recovery_basin,
    )

    with pytest.raises(
        ValueError,
        match="must have equal length",
    ):
        plot_frequency_recovery_basin(
            initial_frequencies=[0.5, 1.0],
            learned_frequencies=[1.0],
            output_path=str(tmp_path / "basin.png"),
        )


def test_plot_recovery_heatmap_creates_file(
    tmp_path: Path,
) -> None:
    """Recovery heatmap should create an output image."""

    import numpy as np

    from neuralperiod.visualization.plots import (
        plot_recovery_heatmap,
    )

    output_path = tmp_path / "heatmap.png"

    rates = np.array(
        [
            [0.0, 1.0, 1.0],
            [0.0, 0.8, 1.0],
        ]
    )

    plot_recovery_heatmap(
        recovery_rates=rates,
        initial_frequencies=[0.5, 1.0, 1.5],
        noise_levels=[0.0, 0.2],
        output_path=str(output_path),
    )

    assert output_path.exists()
    assert output_path.stat().st_size > 0
