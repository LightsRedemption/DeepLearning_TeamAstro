"""Tune Ridge and Extra Trees using the fixed validation partition."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler


RIDGE_ALPHAS = (
    1e-4,
    1e-3,
    1e-2,
    1e-1,
    1.0,
    10.0,
    100.0,
    1000.0,
)

EXTRA_TREES_ESTIMATORS = (200, 300, 500)
EXTRA_TREES_MAX_FEATURES = ("sqrt", 0.5, 1.0)
EXTRA_TREES_MIN_SAMPLES_LEAF = (1, 2, 4)

REQUIRED_KEYS = (
    "X_train",
    "y_train",
    "X_validation",
    "y_validation",
)


def standardized_mse(
    y_true_scaled: np.ndarray,
    y_pred_scaled: np.ndarray,
) -> float:
    """Return mean squared error over rows and all five outputs."""

    y_true_scaled = np.asarray(y_true_scaled)
    y_pred_scaled = np.asarray(y_pred_scaled)

    if y_true_scaled.shape != y_pred_scaled.shape:
        raise ValueError(
            "Validation targets and predictions must have equal shapes"
        )

    if y_true_scaled.ndim != 2:
        raise ValueError(
            "Validation targets and predictions must be two-dimensional"
        )

    return float(np.mean((y_true_scaled - y_pred_scaled) ** 2))


def tune_ridge(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_validation: np.ndarray,
    y_validation: np.ndarray,
    alphas=RIDGE_ALPHAS,
) -> tuple[pd.DataFrame, float]:
    """Select Ridge alpha with standardized validation MSE."""

    feature_scaler = StandardScaler()
    target_scaler = StandardScaler()

    X_train_scaled = feature_scaler.fit_transform(X_train)
    X_validation_scaled = feature_scaler.transform(X_validation)

    y_train_scaled = target_scaler.fit_transform(y_train)
    y_validation_scaled = target_scaler.transform(y_validation)

    rows = []

    for alpha in alphas:
        start = time.perf_counter()

        model = Ridge(alpha=float(alpha))
        model.fit(X_train_scaled, y_train_scaled)

        predictions_scaled = model.predict(X_validation_scaled)
        objective = standardized_mse(
            y_validation_scaled,
            predictions_scaled,
        )

        rows.append(
            {
                "alpha": float(alpha),
                "standardized_validation_mse": objective,
                "search_seconds": time.perf_counter() - start,
            }
        )

    frame = pd.DataFrame(rows)
    best_index = frame["standardized_validation_mse"].idxmin()
    frame["selected"] = False
    frame.loc[best_index, "selected"] = True

    selected_alpha = float(frame.loc[best_index, "alpha"])
    return frame, selected_alpha


def tune_extra_trees(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_validation: np.ndarray,
    y_validation: np.ndarray,
    estimators=EXTRA_TREES_ESTIMATORS,
    max_features_values=EXTRA_TREES_MAX_FEATURES,
    min_samples_leaf_values=EXTRA_TREES_MIN_SAMPLES_LEAF,
    seed: int = 42,
    jobs: int = -1,
) -> tuple[pd.DataFrame, dict]:
    """Select Extra Trees settings with standardized validation MSE.

    The trees are fitted to standardized targets so that each of the five
    labels carries equal weight in the split criterion, as in
    ``train_model.train_extra_trees``.
    """

    target_scaler = StandardScaler()
    y_train_scaled = target_scaler.fit_transform(y_train)

    y_validation_scaled = target_scaler.transform(y_validation)
    rows = []

    for n_estimators in estimators:
        for max_features in max_features_values:
            for min_samples_leaf in min_samples_leaf_values:
                start = time.perf_counter()

                model = ExtraTreesRegressor(
                    n_estimators=int(n_estimators),
                    max_features=max_features,
                    min_samples_leaf=int(min_samples_leaf),
                    random_state=seed,
                    n_jobs=jobs,
                )

                model.fit(X_train, y_train_scaled)
                predictions_scaled = model.predict(X_validation)

                objective = standardized_mse(
                    y_validation_scaled,
                    predictions_scaled,
                )

                rows.append(
                    {
                        "n_estimators": int(n_estimators),
                        "max_features": max_features,
                        "min_samples_leaf": int(min_samples_leaf),
                        "standardized_validation_mse": objective,
                        "search_seconds": time.perf_counter() - start,
                    }
                )

    frame = pd.DataFrame(rows)
    best_index = frame["standardized_validation_mse"].idxmin()
    frame["selected"] = False
    frame.loc[best_index, "selected"] = True

    selected_row = frame.loc[best_index]

    selected = {
        "n_estimators": int(selected_row["n_estimators"]),
        "max_features": selected_row["max_features"],
        "min_samples_leaf": int(
            selected_row["min_samples_leaf"]
        ),
    }

    if isinstance(selected["max_features"], np.generic):
        selected["max_features"] = selected[
            "max_features"
        ].item()

    return frame, selected


def load_search_data(path: Path) -> dict[str, np.ndarray]:
    """Load only training and validation arrays for model selection."""

    if not path.exists():
        raise FileNotFoundError(f"Data file does not exist: {path}")

    with np.load(path, allow_pickle=False) as data:
        missing = [key for key in REQUIRED_KEYS if key not in data.files]

        if missing:
            raise KeyError(
                f"Model-ready NPZ lacks required keys: {missing}"
            )

        arrays = {
            key: np.asarray(data[key])
            for key in REQUIRED_KEYS
        }

    if arrays["X_train"].shape[1] != 108:
        raise ValueError("Training features must have 108 columns")

    if arrays["X_validation"].shape[1] != 108:
        raise ValueError("Validation features must have 108 columns")

    if arrays["y_train"].shape[1] != 5:
        raise ValueError("Training targets must have five columns")

    if arrays["y_validation"].shape[1] != 5:
        raise ValueError("Validation targets must have five columns")

    for key, value in arrays.items():
        if not np.isfinite(value).all():
            raise ValueError(f"{key} contains nonfinite values")

    return arrays


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Tune Ridge and Extra Trees using training and validation "
            "data only."
        )
    )

    parser.add_argument(
        "--model",
        choices=["ridge", "extra_trees", "all"],
        default="all",
    )

    parser.add_argument(
        "--data",
        type=Path,
        default=Path("data/model_ready_splits.npz"),
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("results/metrics"),
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42,
    )

    parser.add_argument(
        "--jobs",
        type=int,
        default=-1,
    )

    return parser.parse_args()


def main() -> None:
    args = parse_args()
    arrays = load_search_data(args.data)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    print("VALIDATION-ONLY BASELINE SEARCH")
    print(f"Data: {args.data}")
    print(f"Training rows: {len(arrays['X_train']):,}")
    print(
        f"Validation rows: "
        f"{len(arrays['X_validation']):,}"
    )
    print("The held-out test partition is not loaded or used.")
    print()

    summary_path = (
        args.output_dir / "baseline_validation_search_summary.json"
    )

    # Re-running one model keeps the other model's saved result.
    summary = (
        json.loads(summary_path.read_text(encoding="utf-8"))
        if summary_path.exists() and args.model != "all"
        else {}
    )
    summary.update(
        {
            "data": str(args.data),
            "seed": args.seed,
            "selection_partition": "validation",
            "test_partition_used_for_selection": False,
        }
    )

    if args.model in {"ridge", "all"}:
        ridge_results, selected_alpha = tune_ridge(
            arrays["X_train"],
            arrays["y_train"],
            arrays["X_validation"],
            arrays["y_validation"],
        )

        ridge_path = (
            args.output_dir / "ridge_validation_search.csv"
        )
        ridge_results.to_csv(ridge_path, index=False)

        summary["ridge"] = {
            "selected_alpha": selected_alpha,
            "selected_standardized_validation_mse": float(
                ridge_results.loc[
                    ridge_results["selected"],
                    "standardized_validation_mse",
                ].iloc[0]
            ),
            "candidate_count": len(ridge_results),
            "output": str(ridge_path),
        }

        print(f"Selected Ridge alpha: {selected_alpha}")
        print(f"Saved Ridge search: {ridge_path}")
        print()

    if args.model in {"extra_trees", "all"}:
        tree_results, selected_tree_config = tune_extra_trees(
            arrays["X_train"],
            arrays["y_train"],
            arrays["X_validation"],
            arrays["y_validation"],
            seed=args.seed,
            jobs=args.jobs,
        )

        tree_path = (
            args.output_dir
            / "extra_trees_validation_search.csv"
        )
        tree_results.to_csv(tree_path, index=False)

        selected_tree_row = tree_results[
            tree_results["selected"]
        ].iloc[0]

        summary["extra_trees"] = {
            "selected_configuration": selected_tree_config,
            "selected_standardized_validation_mse": float(
                selected_tree_row[
                    "standardized_validation_mse"
                ]
            ),
            "candidate_count": len(tree_results),
            "output": str(tree_path),
        }

        print(
            "Selected Extra Trees configuration: "
            f"{selected_tree_config}"
        )
        print(f"Saved Extra Trees search: {tree_path}")
        print()

    summary_path.write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )

    print(f"Saved search summary: {summary_path}")


if __name__ == "__main__":
    main()
