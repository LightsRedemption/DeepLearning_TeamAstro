import numpy as np
import pandas as pd
import pytest

from src.bootstrap_comparison import (
    TARGETS,
    compare_models,
    load_predictions,
    paired_bootstrap,
)


def write_predictions(directory, split, ids, truth, prediction):
    frame = pd.DataFrame({"source_id": ids})
    for k, target in enumerate(TARGETS):
        frame[f"true_{target}"] = truth[:, k]
        frame[f"pred_{target}"] = prediction[:, k]
    path = directory / split
    path.mkdir(parents=True)
    frame.to_csv(path / "predictions.csv", index=False)


def test_identical_models_have_zero_difference():
    rng = np.random.default_rng(0)
    values = rng.normal(size=200)

    difference, low, high = paired_bootstrap(values, values, 200, rng)

    assert difference == 0.0
    assert low == 0.0
    assert high == 0.0


def test_clearly_better_model_interval_excludes_zero():
    rng = np.random.default_rng(1)
    truth = rng.normal(size=(500, 5))
    good = truth + rng.normal(scale=0.1, size=truth.shape)
    bad = truth + rng.normal(scale=1.0, size=truth.shape)

    rows = compare_models(
        truth,
        {"good": good, "bad": bad},
        target_scale=np.ones(5),
        comparisons=[("good", "bad")],
        n_boot=500,
        seed=42,
    )
    mse_row = next(r for r in rows if r["metric"] == "standardized_mse")

    assert mse_row["a_minus_b"] < 0
    assert mse_row["ci95_high"] < 0
    assert mse_row["interval_excludes_zero"]
    assert len(rows) == 1 + len(TARGETS)


def test_predictions_are_aligned_by_source_id(tmp_path):
    ids = np.array([30, 10, 20])
    truth = np.arange(15, dtype=float).reshape(3, 5)

    write_predictions(tmp_path / "a", "test", ids, truth, truth)
    shuffled = np.array([2, 0, 1])
    write_predictions(
        tmp_path / "b", "test", ids[shuffled], truth[shuffled], truth[shuffled] + 1
    )

    aligned_truth, predictions = load_predictions(
        {"a": tmp_path / "a", "b": tmp_path / "b"}, "test"
    )

    np.testing.assert_allclose(predictions["b"] - predictions["a"], 1.0)
    np.testing.assert_allclose(aligned_truth, truth[np.argsort(ids)])


def test_mismatched_sources_are_rejected(tmp_path):
    truth = np.zeros((3, 5))
    write_predictions(tmp_path / "a", "test", np.array([1, 2, 3]), truth, truth)
    write_predictions(tmp_path / "b", "test", np.array([1, 2, 4]), truth, truth)

    with pytest.raises(ValueError, match="same source_id"):
        load_predictions({"a": tmp_path / "a", "b": tmp_path / "b"}, "test")
