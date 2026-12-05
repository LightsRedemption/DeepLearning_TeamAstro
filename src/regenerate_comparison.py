"""Regenerate the four-model comparison tables and figures.

Every number is read from saved outputs: the tuned baselines' per-target
metrics from their ``{validation,test}/metrics.json`` and their
validation objectives from the search summary written by
``tune_baselines.py``; the MLPs' per-target rows from the existing
``results/model_comparison.csv`` and their best validation loss from
their ``timing.json``. The selected model is the one with the lowest
standardized validation MSE; the test partition plays no part in it.
"""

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

MODEL_DIRS = {
    "ridge": Path("results/tuned_baselines/ridge"),
    "extra_trees": Path("results/tuned_baselines/extra_trees"),
    "baseline_mlp": Path("results/baseline_mlp"),
    "deeper_mlp": Path("results/deeper_mlp"),
}

SEARCH_SUMMARY = Path("results/metrics/baseline_validation_search_summary.json")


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


def load_validation_selection() -> dict[str, dict]:
    """Collect each model's validation objective and selected setting."""

    search = load_metrics(SEARCH_SUMMARY)
    selection = {
        "ridge": {
            "method": "alpha grid search",
            "selected_hyperparameters": {
                "alpha": search["ridge"]["selected_alpha"],
            },
            "standardized_validation_mse": search["ridge"][
                "selected_standardized_validation_mse"
            ],
        },
        "extra_trees": {
            "method": (
                f"{search['extra_trees']['candidate_count']}-configuration "
                "grid search on standardized targets"
            ),
            "selected_hyperparameters": search["extra_trees"][
                "selected_configuration"
            ],
            "standardized_validation_mse": search["extra_trees"][
                "selected_standardized_validation_mse"
            ],
        },
    }

    for model in ("baseline_mlp", "deeper_mlp"):
        timing = load_metrics(MODEL_DIRS[model] / "timing.json")
        selection[model] = {
            "method": (
                "validation loss with early stopping and "
                "best-checkpoint restoration"
            ),
            "best_epoch": timing["best_epoch"],
            "standardized_validation_mse": timing["best_validation_loss"],
        }

    return selection


def create_validation_figure(
    objectives: dict[str, float],
    output_path: Path,
) -> None:
    """Plot the comparable validation-selection objectives."""

    models = list(MODELS)
    labels = [DISPLAY_NAMES[name] for name in models]
    values = [objectives[name] for name in models]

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

    # The MLP metrics.json files predate the R2 field, and the MLPs were
    # not retrained, so their rows are carried over from the existing
    # comparison. The tuned baselines are read from their metrics files.
    mlp_models = ["baseline_mlp", "deeper_mlp"]
    old_comparison = pd.read_csv(comparison_path, float_precision="round_trip")
    mlp_rows = old_comparison[old_comparison["model"].isin(mlp_models)]

    expected_mlp_rows = len(mlp_models) * 2 * len(TARGETS)
    if len(mlp_rows) != expected_mlp_rows:
        raise ValueError(
            "Existing comparison does not contain the expected "
            f"{expected_mlp_rows} MLP rows"
        )

    rows = []

    for model in ("ridge", "extra_trees"):
        for split in ("validation", "test"):
            path = MODEL_DIRS[model] / split / "metrics.json"
            rows.extend(validated_rows(load_metrics(path), model, split))

    comparison = pd.concat(
        [pd.DataFrame(rows), mlp_rows],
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

    selection = load_validation_selection()
    objectives = {
        model: selection[model]["standardized_validation_mse"]
        for model in MODELS
    }
    selected_model = min(objectives, key=objectives.get)

    validation_figure = (
        figures_dir / "validation_model_selection.png"
    )
    create_validation_figure(objectives, validation_figure)

    objective_rows = [
        {
            "model": model,
            "standardized_validation_mse": objectives[model],
            "selected": model == selected_model,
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

    partition_sizes = {
        split: int(
            len(pd.read_csv(Path("data/splits") / f"{split}_source_ids.csv"))
        )
        for split in ("train", "validation", "test")
    }

    summary = {
        "selected_model": selected_model,
        "selected_checkpoint": str(MODEL_DIRS[selected_model] / "best_model.pt")
        if selected_model.endswith("mlp")
        else str(MODEL_DIRS[selected_model]),
        "selection_metric": (
            "standardized validation mean-squared error"
        ),
        "selected_standardized_validation_mse": objectives[selected_model],
        "training_sources": partition_sizes["train"],
        "validation_sources": partition_sizes["validation"],
        "test_sources": partition_sizes["test"],
        "total_available_sources": sum(partition_sizes.values()),
        "input_features": 108,
        "targets": list(TARGETS),
        "test_partition_used_for_selection": False,
        "selection_reason": (
            f"The selected model, {DISPLAY_NAMES[selected_model]}, had the "
            "lowest standardized validation MSE among the four compared "
            "models. The held-out "
            "test partition was used only for final reporting."
        ),
        "validation_selection": selection,
    }
    if "best_epoch" in selection[selected_model]:
        summary["best_epoch"] = selection[selected_model]["best_epoch"]

    summary_path.write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )

    print(f"Saved comparison: {comparison_path}")
    print(f"Saved validation comparison: {objective_path}")
    print(f"Saved model-selection summary: {summary_path}")
    print(f"Saved figures under: {figures_dir}")
    print()
    print(f"Selected model: {selected_model}")
    print(
        "Selected standardized validation MSE: "
        f"{objectives[selected_model]:.6f}"
    )
    print(
        "The held-out test partition was not used for selection."
    )


if __name__ == "__main__":
    main()
