"""Regenerate final comparison outputs after baseline tuning."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


TARGETS = ("TEFF", "LOGG", "FE_H", "N_O", "AL_FE")
MODELS = ("ridge", "extra_trees", "baseline_mlp", "deeper_mlp")

DISPLAY_NAMES = {
    "ridge": "Ridge",
    "extra_trees": "Extra Trees",
    "baseline_mlp": "Baseline MLP",
    "deeper_mlp": "Deeper MLP",
}

VALIDATION_OBJECTIVES = {
    "ridge": 0.4596408009529114,
    "extra_trees": 0.30877570953354766,
    "baseline_mlp": 0.218281,
    "deeper_mlp": 0.219965,
}


def load_metrics(path: Path) -> dict:
    """Load one saved metrics JSON file."""

    if not path.exists():
        raise FileNotFoundError(f"Missing metrics file: {path}")

    return json.loads(path.read_text(encoding="utf-8"))


def validated_rows(
    metrics: dict,
    model: str,
    split: str,
) -> list[dict]:
    """Convert saved metrics into comparison rows."""

    rows = []

    for target in TARGETS:
        values = metrics[target]

        for required in ("mae", "rmse", "r2"):
            if required not in values:
                raise KeyError(
                    f"{model} {split} {target} lacks {required}"
                )

        rows.append(
            {
                "model": model,
                "split": split,
                "target": target,
                "mae": float(values["mae"]),
                "rmse": float(values["rmse"]),
                "r2": float(values["r2"]),
            }
        )

    return rows


def create_metric_figure(
    comparison: pd.DataFrame,
    target: str,
    metric: str,
    output_path: Path,
) -> None:
    """Create one held-out comparison figure."""

    subset = comparison[
        (comparison["split"] == "test")
        & (comparison["target"] == target)
    ].copy()

    subset["model_order"] = subset["model"].map(
        {name: index for index, name in enumerate(MODELS)}
    )
    subset = subset.sort_values("model_order")

    labels = [
        DISPLAY_NAMES[name]
        for name in subset["model"]
    ]
    values = subset[metric].to_numpy()

    figure, axis = plt.subplots(figsize=(8, 5))
    bars = axis.bar(labels, values)

    metric_name = metric.upper()
    target_name = target.replace("_", "/")

    axis.set_title(
        f"Held-Out Test {metric_name}: {target_name}"
    )
    axis.set_ylabel(metric_name)
    axis.tick_params(axis="x", rotation=20)

    for bar, value in zip(bars, values):
        axis.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height(),
            f"{value:.4f}",
            ha="center",
            va="bottom",
        )

    figure.tight_layout()
    figure.savefig(output_path, dpi=200)
    plt.close(figure)


def create_validation_figure(output_path: Path) -> None:
    """Plot the comparable validation-selection objectives."""

    models = list(MODELS)
    labels = [DISPLAY_NAMES[name] for name in models]
    values = [VALIDATION_OBJECTIVES[name] for name in models]

    figure, axis = plt.subplots(figsize=(8, 5))
    bars = axis.bar(labels, values)

    axis.set_title("Validation-Based Model Selection")
    axis.set_ylabel("Standardized Validation MSE")
    axis.tick_params(axis="x", rotation=20)

    for bar, value in zip(bars, values):
        axis.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height(),
            f"{value:.6f}",
            ha="center",
            va="bottom",
        )

    figure.tight_layout()
    figure.savefig(output_path, dpi=200)
    plt.close(figure)


def main() -> None:
    results_dir = Path("results")
    figures_dir = results_dir / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)

    comparison_path = results_dir / "model_comparison.csv"
    summary_path = results_dir / "model_selection_summary.json"

    backup_dir = results_dir / "pre_tuning_backup"
    backup_dir.mkdir(parents=True, exist_ok=True)

    if comparison_path.exists():
        backup_comparison = (
            backup_dir / "model_comparison_before_tuning.csv"
        )
        if not backup_comparison.exists():
            shutil.copy2(comparison_path, backup_comparison)

    if summary_path.exists():
        backup_summary = (
            backup_dir / "model_selection_summary_before_tuning.json"
        )
        if not backup_summary.exists():
            shutil.copy2(summary_path, backup_summary)

    old_comparison = pd.read_csv(comparison_path)

    mlp_rows = old_comparison[
        old_comparison["model"].isin(
            ["baseline_mlp", "deeper_mlp"]
        )
    ].copy()

    expected_mlp_rows = 2 * 2 * len(TARGETS)
    if len(mlp_rows) != expected_mlp_rows:
        raise ValueError(
            "Existing comparison does not contain the expected "
            f"{expected_mlp_rows} MLP rows"
        )

    new_rows = []

    for model in ("ridge", "extra_trees"):
        for split in ("validation", "test"):
            path = (
                results_dir
                / "tuned_baselines"
                / model
                / split
                / "metrics.json"
            )

            metrics = load_metrics(path)

            new_rows.extend(
                validated_rows(metrics, model, split)
            )

    comparison = pd.concat(
        [pd.DataFrame(new_rows), mlp_rows],
        ignore_index=True,
    )

    model_order = {
        name: index
        for index, name in enumerate(MODELS)
    }
    split_order = {"validation": 0, "test": 1}
    target_order = {
        name: index
        for index, name in enumerate(TARGETS)
    }

    comparison["_model_order"] = comparison["model"].map(
        model_order
    )
    comparison["_split_order"] = comparison["split"].map(
        split_order
    )
    comparison["_target_order"] = comparison["target"].map(
        target_order
    )

    comparison = comparison.sort_values(
        ["_model_order", "_split_order", "_target_order"]
    ).drop(
        columns=[
            "_model_order",
            "_split_order",
            "_target_order",
        ]
    )

    comparison.to_csv(comparison_path, index=False)

    for target in TARGETS:
        slug = target.lower()

        create_metric_figure(
            comparison,
            target,
            "mae",
            figures_dir / f"test_mae_{slug}.png",
        )

        create_metric_figure(
            comparison,
            target,
            "rmse",
            figures_dir / f"test_rmse_{slug}.png",
        )

    validation_figure = (
        figures_dir / "validation_model_selection.png"
    )
    create_validation_figure(validation_figure)

    objective_rows = [
        {
            "model": model,
            "standardized_validation_mse": (
                VALIDATION_OBJECTIVES[model]
            ),
            "selected": model == "baseline_mlp",
        }
        for model in MODELS
    ]

    objective_path = (
        results_dir / "validation_model_comparison.csv"
    )
    pd.DataFrame(objective_rows).to_csv(
        objective_path,
        index=False,
    )

    summary = {
        "selected_model": "baseline_mlp",
        "selected_checkpoint": (
            "results/baseline_mlp/best_model.pt"
        ),
        "selection_metric": (
            "standardized validation mean-squared error"
        ),
        "selected_standardized_validation_mse": 0.218281,
        "best_epoch": 113,
        "training_sources": 31255,
        "validation_sources": 6697,
        "test_sources": 6698,
        "total_available_sources": 44650,
        "input_features": 108,
        "targets": list(TARGETS),
        "test_partition_used_for_selection": False,
        "selection_reason": (
            "The baseline MLP had the lowest standardized "
            "validation MSE among the four compared models. "
            "The held-out test partition was used only for final "
            "reporting."
        ),
        "validation_selection": {
            "ridge": {
                "method": "alpha grid search",
                "selected_hyperparameters": {
                    "alpha": 100.0,
                },
                "standardized_validation_mse": (
                    VALIDATION_OBJECTIVES["ridge"]
                ),
            },
            "extra_trees": {
                "method": "27-configuration grid search",
                "selected_hyperparameters": {
                    "n_estimators": 500,
                    "max_features": 1.0,
                    "min_samples_leaf": 1,
                },
                "standardized_validation_mse": (
                    VALIDATION_OBJECTIVES["extra_trees"]
                ),
            },
            "baseline_mlp": {
                "method": (
                    "validation loss with early stopping and "
                    "best-checkpoint restoration"
                ),
                "best_epoch": 113,
                "standardized_validation_mse": (
                    VALIDATION_OBJECTIVES["baseline_mlp"]
                ),
            },
            "deeper_mlp": {
                "method": (
                    "validation loss with early stopping and "
                    "best-checkpoint restoration"
                ),
                "best_epoch": 67,
                "standardized_validation_mse": (
                    VALIDATION_OBJECTIVES["deeper_mlp"]
                ),
            },
        },
    }

    summary_path.write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )

    print(f"Saved comparison: {comparison_path}")
    print(f"Saved validation comparison: {objective_path}")
    print(f"Saved model-selection summary: {summary_path}")
    print(f"Saved figures under: {figures_dir}")
    print()
    print("Selected model: baseline_mlp")
    print(
        "Selected standardized validation MSE: 0.218281"
    )
    print(
        "The held-out test partition was not used for selection."
    )


if __name__ == "__main__":
    main()
