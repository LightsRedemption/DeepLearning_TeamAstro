"""Create a deterministic sample of the fixed model-ready partitions."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np


REQUIRED_KEYS = (
    "X_train",
    "y_train",
    "train_source_ids",
    "X_validation",
    "y_validation",
    "validation_source_ids",
    "X_test",
    "y_test",
    "test_source_ids",
    "target_names",
)

PARTITIONS = {
    "train": ("X_train", "y_train", "train_source_ids"),
    "validation": (
        "X_validation",
        "y_validation",
        "validation_source_ids",
    ),
    "test": ("X_test", "y_test", "test_source_ids"),
}


def validate_model_ready_data(data) -> None:
    """Validate the schema and integrity of a model-ready NPZ."""

    missing = [key for key in REQUIRED_KEYS if key not in data.files]
    if missing:
        raise KeyError(
            "Model-ready NPZ is missing required keys: "
            f"{missing}"
        )

    target_names = np.asarray(data["target_names"])

    if target_names.shape != (5,):
        raise ValueError(
            "target_names must have shape (5,); "
            f"got {target_names.shape}"
        )

    for partition, (x_key, y_key, id_key) in PARTITIONS.items():
        features = np.asarray(data[x_key])
        targets = np.asarray(data[y_key])
        source_ids = np.asarray(data[id_key])

        if features.ndim != 2 or features.shape[1] != 108:
            raise ValueError(
                f"{x_key} must have shape (rows, 108); "
                f"got {features.shape}"
            )

        if targets.ndim != 2 or targets.shape[1] != 5:
            raise ValueError(
                f"{y_key} must have shape (rows, 5); "
                f"got {targets.shape}"
            )

        if source_ids.ndim != 1:
            raise ValueError(
                f"{id_key} must be one-dimensional; "
                f"got {source_ids.shape}"
            )

        row_count = features.shape[0]
        if targets.shape[0] != row_count:
            raise ValueError(
                f"{partition} feature and target row counts differ"
            )

        if source_ids.shape[0] != row_count:
            raise ValueError(
                f"{partition} feature and source-ID row counts differ"
            )

        if not np.isfinite(features).all():
            raise ValueError(f"{x_key} contains nonfinite values")

        if not np.isfinite(targets).all():
            raise ValueError(f"{y_key} contains nonfinite values")

        if len(np.unique(source_ids)) != len(source_ids):
            raise ValueError(
                f"{id_key} contains duplicate source IDs"
            )

    train_ids = np.asarray(data["train_source_ids"])
    validation_ids = np.asarray(data["validation_source_ids"])
    test_ids = np.asarray(data["test_source_ids"])

    if np.intersect1d(train_ids, validation_ids).size:
        raise ValueError(
            "Training and validation source IDs overlap"
        )

    if np.intersect1d(train_ids, test_ids).size:
        raise ValueError("Training and test source IDs overlap")

    if np.intersect1d(validation_ids, test_ids).size:
        raise ValueError(
            "Validation and test source IDs overlap"
        )


def select_indices(
    row_count: int,
    sample_size: int,
    seed: int,
) -> np.ndarray:
    """Select deterministic row indices without replacement."""

    if sample_size <= 0:
        raise ValueError("Sample sizes must be positive")

    if sample_size > row_count:
        raise ValueError(
            f"Requested {sample_size} rows from a partition "
            f"containing only {row_count} rows"
        )

    rng = np.random.default_rng(seed)
    indices = rng.choice(
        row_count,
        size=sample_size,
        replace=False,
    )

    return np.sort(indices)


def create_sample(
    input_path: Path,
    output_path: Path,
    train_size: int,
    validation_size: int,
    test_size: int,
    seed: int,
) -> None:
    """Create and save a deterministic partition-preserving sample."""

    if not input_path.exists():
        raise FileNotFoundError(
            f"Input NPZ does not exist: {input_path}"
        )

    with np.load(input_path, allow_pickle=False) as data:
        validate_model_ready_data(data)

        sizes = {
            "train": train_size,
            "validation": validation_size,
            "test": test_size,
        }

        sampled = {}

        # Use a distinct deterministic seed for each fixed partition.
        partition_seeds = {
            "train": seed,
            "validation": seed + 1,
            "test": seed + 2,
        }

        for partition, (x_key, y_key, id_key) in PARTITIONS.items():
            indices = select_indices(
                row_count=data[x_key].shape[0],
                sample_size=sizes[partition],
                seed=partition_seeds[partition],
            )

            sampled[x_key] = np.asarray(
                data[x_key][indices],
                dtype=np.float32,
            )

            sampled[y_key] = np.asarray(
                data[y_key][indices],
                dtype=np.float32,
            )

            sampled[id_key] = np.asarray(
                data[id_key][indices],
            )

        sampled["target_names"] = np.asarray(
            data["target_names"]
        )

    train_ids = sampled["train_source_ids"]
    validation_ids = sampled["validation_source_ids"]
    test_ids = sampled["test_source_ids"]

    if np.intersect1d(train_ids, validation_ids).size:
        raise RuntimeError(
            "Sampled training and validation IDs overlap"
        )

    if np.intersect1d(train_ids, test_ids).size:
        raise RuntimeError(
            "Sampled training and test IDs overlap"
        )

    if np.intersect1d(validation_ids, test_ids).size:
        raise RuntimeError(
            "Sampled validation and test IDs overlap"
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)

    np.savez_compressed(
        output_path,
        **sampled,
    )

    size_bytes = output_path.stat().st_size
    size_mib = size_bytes / (1024 ** 2)

    print(f"Input: {input_path}")
    print(f"Output: {output_path}")
    print(f"Seed: {seed}")
    print()
    print("Selected rows:")
    print(f"  Training:   {train_size:,}")
    print(f"  Validation: {validation_size:,}")
    print(f"  Test:       {test_size:,}")
    print()
    print("Output arrays:")

    for key in REQUIRED_KEYS:
        value = sampled[key]
        print(
            f"  {key}: shape={value.shape}, "
            f"dtype={value.dtype}"
        )

    print()
    print("Source-ID overlap:")
    print("  Training/validation: 0")
    print("  Training/test: 0")
    print("  Validation/test: 0")
    print()
    print(
        f"Compressed file size: {size_bytes:,} bytes "
        f"({size_mib:.2f} MiB)"
    )
    print("Sample NPZ created successfully.")


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""

    parser = argparse.ArgumentParser(
        description=(
            "Create a deterministic sample from the existing fixed "
            "model-ready partitions."
        )
    )

    parser.add_argument(
        "--input",
        type=Path,
        default=Path("data/model_ready_splits.npz"),
        help="Full model-ready NPZ",
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/sample_model_ready_splits.npz"),
        help="Compressed sample NPZ",
    )

    parser.add_argument(
        "--train-size",
        type=int,
        default=3000,
    )

    parser.add_argument(
        "--validation-size",
        type=int,
        default=500,
    )

    parser.add_argument(
        "--test-size",
        type=int,
        default=500,
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42,
    )

    return parser.parse_args()


def main() -> None:
    args = parse_args()

    create_sample(
        input_path=args.input,
        output_path=args.output,
        train_size=args.train_size,
        validation_size=args.validation_size,
        test_size=args.test_size,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
