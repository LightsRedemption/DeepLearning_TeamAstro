"""Rebuild data/model_ready_splits.npz from the downloaded XP spectra.

This is the step between the downloads and model training:

1. Read the combined XP table written by ``combine_training_xp.py`` and
   convert each star's 55 BP and 55 RP coefficients into 108 features
   with ``preprocessing.preprocess_many``. Sagittarius inference uses the
   same function.
2. Keep the APOGEE label rows from the stratified download list whose
   source has valid XP features. File order is preserved, because
   ``create_splits.py`` shuffles by position. The result is saved as the
   available-label CSV, which is the input to ``create_splits.py``.
3. Recompute the seed-42 source-ID splits from that CSV. If split files
   already exist they must match exactly, so the NPZ and the committed
   split files cannot silently disagree. If none exist they are written.
4. Gather float32 features and targets for each partition, in split-file
   order, and save a compressed NPZ.

Run from the repository root:

    python src/build_model_ready_data.py

To check a rebuild against an existing file without replacing it:

    python src/build_model_ready_data.py \\
        --output results_local_test/model_ready_splits.npz \\
        --compare-to data/model_ready_splits.npz
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from astropy.table import Table

try:
    from .create_splits import create_splits
    from .preprocessing import TARGET_NAMES, preprocess_many
except ImportError:
    from create_splits import create_splits
    from preprocessing import TARGET_NAMES, preprocess_many


PARTITIONS = ("train", "validation", "test")


def preprocess_xp_table(
    source_ids,
    bp_rows,
    rp_rows,
) -> pd.DataFrame:
    """Return valid 108-feature rows indexed by source_id."""

    source_ids = np.asarray(source_ids, dtype=np.int64)

    if len(np.unique(source_ids)) != len(source_ids):
        raise ValueError("The XP table contains duplicate source_id values")

    result = preprocess_many(bp_rows, rp_rows)
    rejected = int((~result.valid_mask).sum())

    if rejected:
        print(f"Rejected {rejected:,} XP rows during preprocessing")

    return pd.DataFrame(
        result.features,
        index=pd.Index(source_ids[result.valid_mask], name="source_id"),
    )


def select_available_labels(
    labels: pd.DataFrame,
    valid_source_ids,
) -> pd.DataFrame:
    """Keep label rows with valid XP features, preserving file order."""

    if labels["source_id"].duplicated().any():
        raise ValueError("The label table contains duplicate source_id values")

    missing_targets = [name for name in TARGET_NAMES if name not in labels]
    if missing_targets:
        raise KeyError(f"The label table lacks targets: {missing_targets}")

    keep = labels["source_id"].isin(set(np.asarray(valid_source_ids)))
    return labels[keep].reset_index(drop=True)


def resolve_splits(
    available_labels: pd.DataFrame,
    splits_dir: Path,
    seed: int,
) -> dict[str, np.ndarray]:
    """Recompute splits and check them against any saved split files."""

    computed = {
        name: values.to_numpy(dtype=np.int64)
        for name, values in create_splits(
            available_labels["source_id"], seed
        ).items()
    }
    paths = {
        name: splits_dir / f"{name}_source_ids.csv" for name in PARTITIONS
    }
    existing = [path for path in paths.values() if path.exists()]

    if not existing:
        splits_dir.mkdir(parents=True, exist_ok=True)
        for name, values in computed.items():
            pd.DataFrame({"source_id": values}).to_csv(
                paths[name], index=False
            )
        print(f"Wrote new split files to {splits_dir}")
        return computed

    if len(existing) != len(paths):
        raise FileNotFoundError(
            f"{splits_dir} holds only some of the three split files"
        )

    for name, path in paths.items():
        saved = pd.read_csv(path, dtype={"source_id": "int64"})
        if not np.array_equal(saved["source_id"].to_numpy(), computed[name]):
            raise ValueError(
                f"{path} does not match the seed-{seed} split of the "
                "available labels. The labels or spectra differ from "
                "the ones the saved splits were made from."
            )

    print(f"Saved splits in {splits_dir} match the recomputed splits")
    return computed


def assemble_arrays(
    features: pd.DataFrame,
    available_labels: pd.DataFrame,
    splits: dict[str, np.ndarray],
) -> dict[str, np.ndarray]:
    """Gather float32 features and targets in split-file order."""

    targets = available_labels.set_index("source_id")[list(TARGET_NAMES)]
    arrays: dict[str, np.ndarray] = {}

    for name in PARTITIONS:
        ids = np.asarray(splits[name], dtype=np.int64)
        arrays[f"X_{name}"] = features.loc[ids].to_numpy(dtype=np.float32)
        arrays[f"y_{name}"] = targets.loc[ids].to_numpy(dtype=np.float32)
        arrays[f"{name}_source_ids"] = ids

    arrays["target_names"] = np.array(TARGET_NAMES)
    return arrays


def compare_to_existing(arrays: dict[str, np.ndarray], path: Path) -> bool:
    """Print whether every array matches an existing NPZ exactly."""

    all_equal = True

    with np.load(path, allow_pickle=False) as existing:
        if set(existing.files) != set(arrays):
            print(f"Key sets differ: {sorted(existing.files)} vs {sorted(arrays)}")
            all_equal = False

        for key, value in arrays.items():
            if key not in existing.files:
                continue
            equal = np.array_equal(existing[key], value)
            all_equal &= equal
            print(f"  {key:<24} {'identical' if equal else 'DIFFERS'}")

    return all_equal


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument(
        "--xp",
        type=Path,
        default=Path("data/apogee_dr17_xp_training_combined.fits"),
        help="Combined XP table from combine_training_xp.py.",
    )
    parser.add_argument(
        "--labels",
        type=Path,
        default=Path("data/apogee_training_stratified_100k.csv"),
        help="Stratified APOGEE download list with the five targets.",
    )
    parser.add_argument(
        "--available-output",
        type=Path,
        default=Path("data/apogee_training_available_44650.csv"),
        help="Where to write the labels of stars with valid XP.",
    )
    parser.add_argument("--splits-dir", type=Path, default=Path("data/splits"))
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/model_ready_splits.npz"),
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--compare-to",
        type=Path,
        help="Existing NPZ to compare the rebuilt arrays against.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Replace --output if it already exists.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()

    if args.output.exists() and not args.overwrite:
        raise FileExistsError(
            f"{args.output} exists. Pass --overwrite or choose another --output."
        )

    table = Table.read(args.xp)
    features = preprocess_xp_table(
        table["source_id"],
        list(table["bp_coefficients"]),
        list(table["rp_coefficients"]),
    )
    print(f"XP rows: {len(table):,}; valid feature rows: {len(features):,}")

    labels = pd.read_csv(args.labels, dtype={"source_id": "int64"})
    available = select_available_labels(labels, features.index)
    args.available_output.parent.mkdir(parents=True, exist_ok=True)
    available.to_csv(args.available_output, index=False)
    print(
        f"Label rows: {len(labels):,}; with valid XP: {len(available):,} "
        f"-> {args.available_output}"
    )

    splits = resolve_splits(available, args.splits_dir, args.seed)
    arrays = assemble_arrays(features, available, splits)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output, **arrays)

    for name in PARTITIONS:
        print(f"{name}: {len(arrays[f'{name}_source_ids']):,} sources")
    print(f"Saved {args.output}")

    if args.compare_to is not None:
        print(f"Comparing with {args.compare_to}:")
        if not compare_to_existing(arrays, args.compare_to):
            print("The rebuilt arrays differ from the existing file.")
            return 1
        print("The rebuilt arrays are identical to the existing file.")

    return 0


if __name__ == "__main__":
    sys.exit(main())
