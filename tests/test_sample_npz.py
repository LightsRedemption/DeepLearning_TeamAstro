from pathlib import Path

import numpy as np
import pytest

from src.create_sample_npz import (
    REQUIRED_KEYS,
    create_sample,
    validate_model_ready_data,
)


SAMPLE_PATH = Path("data/sample_model_ready_splits.npz")


def write_fixture(path: Path) -> None:
    """Write a small valid model-ready NPZ for sampling tests."""

    rng = np.random.default_rng(42)

    np.savez_compressed(
        path,
        X_train=rng.normal(size=(20, 108)).astype(np.float32),
        y_train=rng.normal(size=(20, 5)).astype(np.float32),
        train_source_ids=np.arange(1000, 1020, dtype=np.int64),
        X_validation=rng.normal(size=(10, 108)).astype(np.float32),
        y_validation=rng.normal(size=(10, 5)).astype(np.float32),
        validation_source_ids=np.arange(2000, 2010, dtype=np.int64),
        X_test=rng.normal(size=(10, 108)).astype(np.float32),
        y_test=rng.normal(size=(10, 5)).astype(np.float32),
        test_source_ids=np.arange(3000, 3010, dtype=np.int64),
        target_names=np.array(
            ["TEFF", "LOGG", "FE_H", "N_O", "AL_FE"]
        ),
    )


def test_committed_sample_schema():
    """The committed sample must match the training-data schema."""

    assert SAMPLE_PATH.exists(), (
        "Missing committed sample NPZ: "
        "data/sample_model_ready_splits.npz"
    )

    with np.load(SAMPLE_PATH, allow_pickle=False) as data:
        validate_model_ready_data(data)

        assert set(REQUIRED_KEYS) <= set(data.files)

        assert data["X_train"].shape == (3000, 108)
        assert data["y_train"].shape == (3000, 5)
        assert data["train_source_ids"].shape == (3000,)

        assert data["X_validation"].shape == (500, 108)
        assert data["y_validation"].shape == (500, 5)
        assert data["validation_source_ids"].shape == (500,)

        assert data["X_test"].shape == (500, 108)
        assert data["y_test"].shape == (500, 5)
        assert data["test_source_ids"].shape == (500,)

        assert data["X_train"].dtype == np.float32
        assert data["y_train"].dtype == np.float32
        assert data["X_validation"].dtype == np.float32
        assert data["y_validation"].dtype == np.float32
        assert data["X_test"].dtype == np.float32
        assert data["y_test"].dtype == np.float32

        assert data["target_names"].tolist() == [
            "TEFF",
            "LOGG",
            "FE_H",
            "N_O",
            "AL_FE",
        ]

        for key in (
            "X_train",
            "y_train",
            "X_validation",
            "y_validation",
            "X_test",
            "y_test",
        ):
            assert np.isfinite(data[key]).all()


def test_committed_sample_source_ids_do_not_overlap():
    """The sample must preserve disjoint fixed partitions."""

    with np.load(SAMPLE_PATH, allow_pickle=False) as data:
        train_ids = data["train_source_ids"]
        validation_ids = data["validation_source_ids"]
        test_ids = data["test_source_ids"]

        assert np.intersect1d(train_ids, validation_ids).size == 0
        assert np.intersect1d(train_ids, test_ids).size == 0
        assert np.intersect1d(validation_ids, test_ids).size == 0


def test_same_seed_selects_same_source_ids(tmp_path):
    """Repeated generation with the same seed must be deterministic."""

    input_path = tmp_path / "input.npz"
    first_path = tmp_path / "first.npz"
    second_path = tmp_path / "second.npz"

    write_fixture(input_path)

    arguments = {
        "input_path": input_path,
        "train_size": 8,
        "validation_size": 4,
        "test_size": 4,
        "seed": 42,
    }

    create_sample(output_path=first_path, **arguments)
    create_sample(output_path=second_path, **arguments)

    with (
        np.load(first_path, allow_pickle=False) as first,
        np.load(second_path, allow_pickle=False) as second,
    ):
        for key in (
            "train_source_ids",
            "validation_source_ids",
            "test_source_ids",
        ):
            assert np.array_equal(first[key], second[key])


def test_sampling_remains_inside_original_partitions(tmp_path):
    """Sampling must not combine and recreate the fixed partitions."""

    input_path = tmp_path / "input.npz"
    output_path = tmp_path / "sample.npz"

    write_fixture(input_path)

    create_sample(
        input_path=input_path,
        output_path=output_path,
        train_size=8,
        validation_size=4,
        test_size=4,
        seed=42,
    )

    with np.load(output_path, allow_pickle=False) as sample:
        assert set(sample["train_source_ids"]) <= set(
            range(1000, 1020)
        )
        assert set(sample["validation_source_ids"]) <= set(
            range(2000, 2010)
        )
        assert set(sample["test_source_ids"]) <= set(
            range(3000, 3010)
        )


def test_missing_required_key_is_rejected(tmp_path):
    """A malformed input must fail with a clear missing-key error."""

    path = tmp_path / "missing_key.npz"

    np.savez_compressed(
        path,
        X_train=np.zeros((4, 108), dtype=np.float32),
    )

    with np.load(path, allow_pickle=False) as data:
        with pytest.raises(KeyError, match="missing required keys"):
            validate_model_ready_data(data)


def test_oversized_sample_is_rejected(tmp_path):
    """A requested sample cannot exceed its original partition."""

    input_path = tmp_path / "input.npz"
    output_path = tmp_path / "sample.npz"

    write_fixture(input_path)

    with pytest.raises(ValueError, match="only 20 rows"):
        create_sample(
            input_path=input_path,
            output_path=output_path,
            train_size=21,
            validation_size=4,
            test_size=4,
            seed=42,
        )
