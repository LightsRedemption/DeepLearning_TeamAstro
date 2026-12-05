"""Bootstrap confidence intervals for differences between models.

Each model's saved per-source predictions are aligned by Gaia DR3
source_id. Sources are resampled with replacement, and the paired
difference in standardized MSE (and in per-target MAE) is recomputed
for every resample. A 95% interval that excludes zero indicates that
the difference is larger than the variation expected from the finite
validation or test sample. The intervals do not include variation from
retraining with different random seeds.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd


TARGETS = ("TEFF", "LOGG", "FE_H", "N_O", "AL_FE")

DEFAULT_MODEL_DIRS = {
    "ridge": Path("results/tuned_baselines/ridge"),
    "extra_trees": Path("results/tuned_baselines/extra_trees"),
    "baseline_mlp": Path("results/baseline_mlp"),
    "deeper_mlp": Path("results/deeper_mlp"),
}

DEFAULT_COMPARISONS = (
    ("baseline_mlp", "deeper_mlp"),
    ("baseline_mlp", "extra_trees"),
    ("extra_trees", "ridge"),
)


def load_predictions(
    model_dirs: dict[str, Path],
    split: str,
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Load truth and predictions for one split, aligned by source_id."""

    truth = None
    reference_ids = None
    predictions = {}

    for model, directory in model_dirs.items():
        path = directory / split / "predictions.csv"

        if not path.exists():
            raise FileNotFoundError(f"Missing predictions file: {path}")

        frame = pd.read_csv(path).sort_values("source_id")
        ids = frame["source_id"].to_numpy()

        if reference_ids is None:
            reference_ids = ids
            truth = frame[[f"true_{t}" for t in TARGETS]].to_numpy(
                dtype=np.float64
            )
        elif not np.array_equal(ids, reference_ids):
            raise ValueError(
                f"{model} {split} predictions do not cover the same "
                "source_id values as the other models"
            )

        predictions[model] = frame[
            [f"pred_{t}" for t in TARGETS]
        ].to_numpy(dtype=np.float64)

    return truth, predictions


def paired_bootstrap(
    per_source_a: np.ndarray,
    per_source_b: np.ndarray,
    n_boot: int,
    rng: np.random.Generator,
) -> tuple[float, float, float]:
    """Return the mean difference a - b and its 95% bootstrap interval."""

    differences = np.asarray(per_source_a) - np.asarray(per_source_b)
    n = len(differences)
    indices = rng.integers(0, n, size=(n_boot, n))
    resampled = differences[indices].mean(axis=1)

    return (
        float(differences.mean()),
        float(np.percentile(resampled, 2.5)),
        float(np.percentile(resampled, 97.5)),
    )


def compare_models(
    truth: np.ndarray,
    predictions: dict[str, np.ndarray],
    target_scale: np.ndarray,
    comparisons,
    n_boot: int,
    seed: int,
) -> list[dict]:
    """Bootstrap standardized-MSE and per-target MAE differences."""

    rng = np.random.default_rng(seed)
    rows = []

    squared = {
        model: (((pred - truth) / target_scale) ** 2).mean(axis=1)
        for model, pred in predictions.items()
    }
    absolute = {
        model: np.abs(pred - truth)
        for model, pred in predictions.items()
    }

    for model_a, model_b in comparisons:
        metrics = [("standardized_mse", squared[model_a], squared[model_b])]
        metrics += [
            (f"mae_{target}", absolute[model_a][:, k], absolute[model_b][:, k])
            for k, target in enumerate(TARGETS)
        ]

        for metric, values_a, values_b in metrics:
            difference, low, high = paired_bootstrap(
                values_a, values_b, n_boot, rng
            )
            rows.append(
                {
                    "model_a": model_a,
                    "model_b": model_b,
                    "metric": metric,
                    "a_minus_b": difference,
                    "ci95_low": low,
                    "ci95_high": high,
                    "interval_excludes_zero": bool(low > 0 or high < 0),
                }
            )

    return rows


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Paired bootstrap intervals for differences between the "
            "four compared models."
        )
    )
    parser.add_argument(
        "--target-scaler",
        type=Path,
        default=Path("results/baseline_mlp/target_scaler.joblib"),
        help="Training-fitted target scaler used for standardized MSE.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("results/metrics/bootstrap_model_differences.csv"),
    )
    parser.add_argument("--n-boot", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    target_scale = joblib.load(args.target_scaler).scale_
    rows = []

    for split in ("validation", "test"):
        truth, predictions = load_predictions(DEFAULT_MODEL_DIRS, split)
        for row in compare_models(
            truth,
            predictions,
            target_scale,
            DEFAULT_COMPARISONS,
            n_boot=args.n_boot,
            seed=args.seed,
        ):
            rows.append({"split": split, "n_sources": len(truth), **row})

    frame = pd.DataFrame(rows)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(args.output, index=False)

    summary = frame[frame["metric"] == "standardized_mse"]
    print(summary.to_string(index=False))
    print(f"\nSaved {len(frame)} rows to {args.output}")


if __name__ == "__main__":
    main()
