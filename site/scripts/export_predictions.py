"""Export real model predictions for the website figures.

Trains the repository's benchmark models on sin(x) over [0, 4*pi] (seed 42,
3000 epochs, same settings as the benchmark) and records predictions over
[0, 12*pi]. Also exports multi-frequency search predictions for a signal with
two incommensurate frequencies.

Run from the repository root:
    python site/scripts/export_predictions.py
"""

import json
import random
from pathlib import Path

import numpy as np
import torch

from neuralperiod.benchmark.config import BenchmarkConfig
from neuralperiod.benchmark.models import MODELS
from neuralperiod.data.periodic import generate_periodic_dataset
from neuralperiod.evaluation.metrics import evaluate_predictions
from neuralperiod.models.frequency_search import make_searched_harmonic
from neuralperiod.models.multi_frequency_search import (
    make_searched_multi_harmonic,
    search_frequencies,
)
from neuralperiod.training.trainer import train_model

OUTPUT = Path(__file__).resolve().parents[1] / "src" / "data" / "predictions.json"
POINTS = 360


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def rounded(values) -> list[float]:
    if isinstance(values, torch.Tensor):
        values = values.detach().cpu().numpy()
    return [round(float(v), 5) for v in np.asarray(values).reshape(-1)]


def main() -> None:
    config = BenchmarkConfig()
    dataset = generate_periodic_dataset(
        function=np.sin,
        train_end=config.train_end,
        test_end=config.test_end,
        train_points=config.train_points,
        test_points=config.test_points,
    )

    grid = torch.linspace(0.0, config.test_end, POINTS).unsqueeze(1)
    result = {
        "x": rounded(grid),
        "trainEnd": float(config.train_end),
        "truth": rounded(np.sin(grid.numpy())),
        "single": {},
    }

    for name in ("mlp", "siren", "snake", "constant"):
        spec = MODELS[name]
        seed_everything(config.seed)
        model = spec.factory()
        train_model(
            model,
            dataset.x_train,
            dataset.y_train,
            epochs=config.epochs,
            learning_rate=spec.learning_rate,
        )
        model.eval()
        with torch.no_grad():
            curve = model(grid)
            test = evaluate_predictions(model(dataset.x_test), dataset.y_test)
        result["single"][name] = {
            "prediction": rounded(curve),
            "extrapolationNmse": round(test.nmse, 6),
        }
        print(f"{name}: extrapolation NMSE {test.nmse:.4f}")

    searched = make_searched_harmonic(dataset.x_train, dataset.y_train)
    with torch.no_grad():
        curve = searched(grid)
        test = evaluate_predictions(searched(dataset.x_test), dataset.y_test)
    result["single"]["search"] = {
        "prediction": rounded(curve),
        "extrapolationNmse": float(f"{test.nmse:.3e}"),
    }
    print(f"global search: extrapolation NMSE {test.nmse:.2e}")

    def quasi(x):
        return np.sin(x) + 0.7 * np.sin(np.sqrt(5.0) * x)

    multi = generate_periodic_dataset(
        function=quasi,
        train_end=config.train_end,
        test_end=config.test_end,
        train_points=config.train_points,
        test_points=config.test_points,
    )
    result["multi"] = {
        "truth": rounded(quasi(grid.numpy())),
        "components": {},
    }

    for k in (1, 2, 3):
        fit = search_frequencies(multi.x_train, multi.y_train, num_components=k)
        model = make_searched_multi_harmonic(
            multi.x_train, multi.y_train, num_components=k
        )
        with torch.no_grad():
            curve = model(grid)
            test = evaluate_predictions(model(multi.x_test), multi.y_test)
        result["multi"]["components"][str(k)] = {
            "frequencies": [round(f, 4) for f in fit.frequencies],
            "amplitudes": [round(a, 4) for a in fit.amplitudes],
            "prediction": rounded(curve),
            "extrapolationNmse": float(f"{test.nmse:.3e}"),
        }
        print(f"multi K={k}: freqs {fit.frequencies} NMSE {test.nmse:.2e}")

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(result, separators=(",", ":")))
    print(f"wrote {OUTPUT} ({OUTPUT.stat().st_size / 1024:.0f} KB)")


if __name__ == "__main__":
    main()
