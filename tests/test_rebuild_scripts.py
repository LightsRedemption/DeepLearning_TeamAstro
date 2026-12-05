import numpy as np
import pandas as pd
import pytest

from src.build_model_ready_data import (
    assemble_arrays,
    preprocess_xp_table,
    resolve_splits,
    select_available_labels,
)
from src.build_sgr_catalog import build_catalog
from src.preprocessing import TARGET_NAMES, preprocess_one


def make_xp(n_sources=40, bad_index=3):
    rng = np.random.default_rng(0)
    ids = np.arange(1000, 1000 + n_sources, dtype=np.int64)
    bp = rng.normal(size=(n_sources, 55)) + 5.0
    rp = rng.normal(size=(n_sources, 55)) + 5.0
    bp[bad_index, 0] = 0.0
    return ids, bp, rp


def make_labels(ids):
    rng = np.random.default_rng(1)
    frame = pd.DataFrame({"source_id": ids})
    for target in TARGET_NAMES:
        frame[target] = rng.normal(size=len(ids))
    return frame


def test_model_ready_arrays_are_aligned_by_source_id(tmp_path):
    ids, bp, rp = make_xp()
    features = preprocess_xp_table(ids, list(bp), list(rp))

    # One label row has no XP spectrum and one spectrum is invalid.
    labels = make_labels(np.append(ids, 9999)[::-1])
    available = select_available_labels(labels, features.index)

    assert 9999 not in set(available["source_id"])
    assert ids[3] not in set(available["source_id"])
    assert len(available) == len(ids) - 1
    # File order is kept, because create_splits shuffles by position.
    expected_order = [i for i in labels["source_id"] if i in set(features.index)]
    assert available["source_id"].tolist() == expected_order

    splits = resolve_splits(available, tmp_path / "splits", seed=42)
    arrays = assemble_arrays(features, available, splits)

    all_ids = np.concatenate(
        [arrays[f"{name}_source_ids"] for name in ("train", "validation", "test")]
    )
    assert sorted(all_ids) == sorted(available["source_id"])

    lookup = labels.set_index("source_id")
    for row in (0, -1):
        source = arrays["test_source_ids"][row]
        position = int(np.flatnonzero(ids == source)[0])
        np.testing.assert_allclose(
            arrays["X_test"][row],
            preprocess_one(bp[position], rp[position]).astype(np.float32),
        )
        np.testing.assert_allclose(
            arrays["y_test"][row],
            lookup.loc[source, list(TARGET_NAMES)].to_numpy(np.float32),
        )

    assert arrays["X_train"].dtype == np.float32
    assert arrays["y_train"].dtype == np.float32


def test_saved_splits_are_reused_and_checked(tmp_path):
    ids, bp, rp = make_xp()
    features = preprocess_xp_table(ids, list(bp), list(rp))
    available = select_available_labels(make_labels(ids), features.index)
    splits_dir = tmp_path / "splits"

    first = resolve_splits(available, splits_dir, seed=42)
    second = resolve_splits(available, splits_dir, seed=42)
    for name in first:
        np.testing.assert_array_equal(first[name], second[name])

    with pytest.raises(ValueError, match="does not match"):
        resolve_splits(available, splits_dir, seed=7)


def test_duplicate_xp_sources_are_rejected():
    ids, bp, rp = make_xp()
    ids[1] = ids[0]
    with pytest.raises(ValueError, match="duplicate"):
        preprocess_xp_table(ids, list(bp), list(rp))


def make_predictions(values):
    frame = pd.DataFrame({"source_id": np.arange(1, len(values) + 1)})
    for k, target in enumerate(TARGET_NAMES):
        frame[f"pred_{target}"] = [row[k] for row in values]
    return frame


def test_sgr_catalog_flags_and_joins():
    minimum = np.zeros(5)
    maximum = np.ones(5)
    predictions = make_predictions(
        [
            [0.5, 0.5, 0.5, 0.5, 0.5],  # in range, in catalogue
            [1.5, 0.5, 0.5, 0.5, 0.5],  # Teff too high, in catalogue
            [0.5, -0.1, 0.5, 0.5, 2.0],  # two flags, in catalogue
            [0.5, 0.5, 0.5, 0.5, 0.5],  # in range, not in catalogue
            [1.0, 0.0, 0.5, 0.5, 0.5],  # on the boundary counts as inside
        ]
    )
    catalog = pd.DataFrame(
        {
            "dr2_source_id": [105, 101, 102, 103, 200],
            "dr3_source_id": [5, 1, 2, 3, 200],
            "ra": [10.0, 11.0, 12.0, 13.0, 14.0],
        }
    )

    outputs = build_catalog(predictions, catalog, minimum, maximum)

    flagged = outputs["sgr_predictions_with_quality_flags"]
    assert flagged["number_of_range_flags"].tolist() == [0, 1, 2, 0, 0]
    assert flagged["TEFF_outside_training_range"].tolist() == [
        False, True, False, False, False
    ]
    assert outputs["sgr_predictions_in_training_domain"]["source_id"].tolist() == [
        1, 4, 5
    ]

    matched = outputs["sgr_predictions_with_catalog"]
    # Catalogue order is kept; catalogue row 200 has no prediction.
    assert matched["dr3_source_id"].tolist() == [5, 1, 2, 3]
    assert (matched["dr3_source_id"] == matched["source_id"]).all()
    assert outputs["sgr_predictions_unmatched_to_catalog"]["source_id"].tolist() == [4]
    assert outputs["sgr_science_catalog_in_training_domain"][
        "source_id"
    ].tolist() == [5, 1]

    summary = outputs["sgr_prediction_quality_summary"].set_index("target")
    assert summary.loc["TEFF", "outside_training_range"] == 1
    assert summary.loc["AL_FE", "outside_training_range"] == 1
    assert summary.loc["TEFF", "outside_percentage"] == pytest.approx(20.0)


def test_sgr_catalog_rejects_duplicate_matches():
    predictions = make_predictions([[0.5] * 5])
    catalog = pd.DataFrame({"dr2_source_id": [1, 2], "dr3_source_id": [1, 1]})
    with pytest.raises(ValueError, match="duplicate"):
        build_catalog(predictions, catalog, np.zeros(5), np.ones(5))
