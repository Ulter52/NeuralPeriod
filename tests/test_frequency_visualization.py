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
