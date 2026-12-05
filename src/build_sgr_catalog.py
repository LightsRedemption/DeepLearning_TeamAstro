"""Flag and catalogue the Sagittarius predictions.

This runs after ``predict_sagittarius.py``:

1. Flag each predicted label that falls outside the label range of the
   APOGEE stars the model was built from (all three partitions of the
   model-ready NPZ, 44,650 stars). A flagged prediction is an
   extrapolation the model was never shown an example of.
2. Attach the predictions to the unambiguous DR2-to-DR3 catalogue
   (``data/sgr_dr3_xp_matches.csv``) by DR3 source_id. Predictions for
   sources that are not in that catalogue are written to a separate file.
3. Keep catalogue rows with no range flag as the final science catalogue.

Outputs, all in --output-dir:

- sgr_predictions_with_quality_flags.csv: every prediction with flags
- sgr_predictions_in_training_domain.csv: predictions with no flag
- sgr_predictions_with_catalog.csv: predictions matched to the catalogue
- sgr_predictions_unmatched_to_catalog.csv: predictions not in it
- sgr_science_catalog_in_training_domain.csv: matched and unflagged
- sgr_prediction_quality_summary.csv: per-target ranges and flag counts
- sgr_catalog_summary.json: row counts for each output
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

try:
    from .preprocessing import TARGET_NAMES
except ImportError:
    from preprocessing import TARGET_NAMES


FLAG_COLUMNS = [f"{target}_outside_training_range" for target in TARGET_NAMES]


def label_range(npz_path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Return per-target minimum and maximum over all labelled stars."""

    with np.load(npz_path, allow_pickle=False) as data:
        names = tuple(str(name) for name in data["target_names"])
        if names != TARGET_NAMES:
            raise ValueError(f"Unexpected target order in {npz_path}: {names}")
        labels = np.vstack(
            [data["y_train"], data["y_validation"], data["y_test"]]
        )

    return labels.min(axis=0), labels.max(axis=0)


def flag_predictions(
    predictions: pd.DataFrame,
    minimum: np.ndarray,
    maximum: np.ndarray,
) -> pd.DataFrame:
    """Add one outside-range flag per target, an any-flag and a count."""

    flagged = predictions.copy()

    for k, target in enumerate(TARGET_NAMES):
        values = flagged[f"pred_{target}"]
        flagged[FLAG_COLUMNS[k]] = (values < minimum[k]) | (values > maximum[k])

    flagged["outside_any_training_range"] = flagged[FLAG_COLUMNS].any(axis=1)
    flagged["number_of_range_flags"] = flagged[FLAG_COLUMNS].sum(axis=1)
    return flagged


def quality_summary(
    flagged: pd.DataFrame,
    minimum: np.ndarray,
    maximum: np.ndarray,
) -> pd.DataFrame:
    """Per-target label range, prediction range and flag counts."""

    rows = []

    for k, target in enumerate(TARGET_NAMES):
        predicted = flagged[f"pred_{target}"]
        outside = flagged[FLAG_COLUMNS[k]]
        rows.append(
            {
                "target": target,
                "training_minimum": minimum[k],
                "training_maximum": maximum[k],
                "prediction_minimum": predicted.min(),
                "prediction_maximum": predicted.max(),
                "outside_training_range": int(outside.sum()),
                "outside_percentage": 100.0 * float(outside.mean()),
            }
        )

    return pd.DataFrame(rows)


def build_catalog(
    predictions: pd.DataFrame,
    catalog: pd.DataFrame,
    minimum: np.ndarray,
    maximum: np.ndarray,
) -> dict[str, pd.DataFrame]:
    """Return every output table, keyed by file stem."""

    if predictions["source_id"].duplicated().any():
        raise ValueError("Predictions contain duplicate source_id values")
    if catalog["dr3_source_id"].duplicated().any():
        raise ValueError("The catalogue contains duplicate dr3_source_id values")

    flagged = flag_predictions(predictions, minimum, maximum)
    in_range = ~flagged["outside_any_training_range"]
    in_catalog = flagged["source_id"].isin(set(catalog["dr3_source_id"]))

    matched = catalog.merge(
        flagged,
        left_on="dr3_source_id",
        right_on="source_id",
        how="inner",
    )

    return {
        "sgr_predictions_with_quality_flags": flagged,
        "sgr_predictions_in_training_domain": flagged[in_range].reset_index(
            drop=True
        ),
        "sgr_predictions_with_catalog": matched,
        "sgr_predictions_unmatched_to_catalog": flagged[
            ~in_catalog
        ].reset_index(drop=True),
        "sgr_science_catalog_in_training_domain": matched[
            ~matched["outside_any_training_range"]
        ].reset_index(drop=True),
        "sgr_prediction_quality_summary": quality_summary(
            flagged, minimum, maximum
        ),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Flag and catalogue the Sagittarius predictions."
    )
    parser.add_argument(
        "--predictions",
        type=Path,
        default=Path("results/sgr_preliminary_predictions.csv"),
        help="Output of predict_sagittarius.py.",
    )
    parser.add_argument(
        "--catalog",
        type=Path,
        default=Path("data/sgr_dr3_xp_matches.csv"),
        help="Unambiguous DR2-to-DR3 Sagittarius matches with XP.",
    )
    parser.add_argument(
        "--labels",
        type=Path,
        default=Path("data/model_ready_splits.npz"),
        help="Model-ready NPZ whose labels define the training range.",
    )
    parser.add_argument("--output-dir", type=Path, default=Path("results"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    # round_trip parsing keeps every float exactly as written, so the
    # catalogue columns pass through unchanged.
    predictions = pd.read_csv(
        args.predictions,
        dtype={"source_id": "int64"},
        float_precision="round_trip",
    )
    catalog = pd.read_csv(
        args.catalog,
        dtype={"dr2_source_id": "int64", "dr3_source_id": "int64"},
        float_precision="round_trip",
    )
    minimum, maximum = label_range(args.labels)
    outputs = build_catalog(predictions, catalog, minimum, maximum)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    counts = {}

    for stem, frame in outputs.items():
        frame.to_csv(args.output_dir / f"{stem}.csv", index=False)
        counts[stem] = len(frame)

    summary = {
        "predictions": str(args.predictions),
        "catalog": str(args.catalog),
        "label_range_source": f"{args.labels} (train, validation and test labels)",
        "prediction_rows": counts["sgr_predictions_with_quality_flags"],
        "rows_with_any_range_flag": int(
            outputs["sgr_predictions_with_quality_flags"][
                "outside_any_training_range"
            ].sum()
        ),
        "rows_in_training_domain": counts["sgr_predictions_in_training_domain"],
        "catalog_rows": len(catalog),
        "predictions_matched_to_catalog": counts["sgr_predictions_with_catalog"],
        "predictions_not_in_catalog": counts[
            "sgr_predictions_unmatched_to_catalog"
        ],
        "science_catalog_rows": counts["sgr_science_catalog_in_training_domain"],
    }
    (args.output_dir / "sgr_catalog_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )

    for key, value in summary.items():
        print(f"{key}: {value}")


if __name__ == "__main__":
    main()
