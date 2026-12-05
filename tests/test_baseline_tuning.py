import argparse
import inspect

import joblib
import pytest

import numpy as np

from src.train_model import parse_max_features, train_extra_trees
from src.tune_baselines import (
    standardized_mse,
    tune_extra_trees,
    tune_ridge,
)


def make_regression_fixture():
    rng = np.random.default_rng(42)

    X_train = rng.normal(size=(60, 108))
    coefficients = rng.normal(size=(108, 5))
    y_train = X_train @ coefficients

    X_validation = rng.normal(size=(20, 108))
    y_validation = X_validation @ coefficients

    return X_train, y_train, X_validation, y_validation


def test_standardized_mse():
    truth = np.array([[0.0, 1.0], [2.0, 3.0]])
    prediction = np.array([[0.0, 2.0], [1.0, 3.0]])

    assert standardized_mse(truth, prediction) == 0.5


def test_ridge_evaluates_every_candidate():
    arrays = make_regression_fixture()
    candidates = (0.01, 1.0, 100.0)

    results, selected = tune_ridge(
        *arrays,
        alphas=candidates,
    )

    assert len(results) == len(candidates)
    assert results["selected"].sum() == 1
    assert selected in candidates

    selected_objective = results.loc[
        results["selected"],
        "standardized_validation_mse",
    ].iloc[0]

    assert selected_objective == results[
        "standardized_validation_mse"
    ].min()


def test_extra_trees_evaluates_every_candidate():
    arrays = make_regression_fixture()

    results, selected = tune_extra_trees(
        *arrays,
        estimators=(5, 10),
        max_features_values=("sqrt", 1.0),
        min_samples_leaf_values=(1, 2),
        seed=42,
        jobs=1,
    )

    assert len(results) == 8
    assert results["selected"].sum() == 1
    assert selected["n_estimators"] in {5, 10}
    assert selected["max_features"] in {"sqrt", 1.0}
    assert selected["min_samples_leaf"] in {1, 2}

    selected_objective = results.loc[
        results["selected"],
        "standardized_validation_mse",
    ].iloc[0]

    assert selected_objective == results[
        "standardized_validation_mse"
    ].min()


def test_selection_functions_do_not_accept_test_data():
    ridge_parameters = inspect.signature(
        tune_ridge
    ).parameters

    tree_parameters = inspect.signature(
        tune_extra_trees
    ).parameters

    assert "X_test" not in ridge_parameters
    assert "y_test" not in ridge_parameters
    assert "X_test" not in tree_parameters
    assert "y_test" not in tree_parameters


def test_extra_trees_max_features_parser():
    assert parse_max_features("sqrt") == "sqrt"
    assert parse_max_features("0.5") == 0.5
    assert parse_max_features("1.0") == 1.0


@pytest.mark.parametrize("value", ["invalid", "0", "-0.5", "1.5"])
def test_invalid_extra_trees_max_features_rejected(value):
    with pytest.raises(argparse.ArgumentTypeError):
        parse_max_features(value)



def rescale_first_target(y, factor=1024.0):
    """Change the units of the first target (a power of two is exact)."""

    rescaled = np.array(y, copy=True)
    rescaled[:, 0] *= factor
    return rescaled


def test_extra_trees_tuning_does_not_depend_on_target_units():
    X_train, y_train, X_validation, y_validation = (
        make_regression_fixture()
    )
    settings = dict(
        estimators=(10,),
        max_features_values=(1.0,),
        min_samples_leaf_values=(1,),
        seed=42,
        jobs=1,
    )

    original, _ = tune_extra_trees(
        X_train, y_train, X_validation, y_validation, **settings
    )
    rescaled, _ = tune_extra_trees(
        X_train,
        rescale_first_target(y_train),
        X_validation,
        rescale_first_target(y_validation),
        **settings,
    )

    np.testing.assert_allclose(
        original["standardized_validation_mse"],
        rescaled["standardized_validation_mse"],
    )


def make_training_data(y_train, y_validation):
    rng = np.random.default_rng(7)
    X_train = rng.normal(size=(len(y_train), 108))
    X_validation = rng.normal(size=(len(y_validation), 108))
    return {
        "X_train": X_train,
        "y_train": y_train,
        "X_validation": X_validation,
        "y_validation": y_validation,
        "X_test": X_validation,
        "y_test": y_validation,
        "validation_source_ids": np.arange(len(y_validation)),
        "test_source_ids": np.arange(len(y_validation)),
    }


def test_trained_extra_trees_uses_standardized_targets(tmp_path):
    rng = np.random.default_rng(3)
    y_train = rng.normal(size=(80, 5)).astype(np.float32)
    y_validation = rng.normal(size=(20, 5)).astype(np.float32)
    args = argparse.Namespace(
        extra_trees_estimators=10,
        extra_trees_max_features=1.0,
        extra_trees_min_samples_leaf=1,
        extra_trees_jobs=1,
        seed=42,
    )

    original_dir = tmp_path / "original"
    rescaled_dir = tmp_path / "rescaled"
    original_dir.mkdir()
    rescaled_dir.mkdir()

    data = make_training_data(y_train, y_validation)
    train_extra_trees(args, data, original_dir)
    rescaled_data = make_training_data(
        rescale_first_target(y_train),
        rescale_first_target(y_validation),
    )
    train_extra_trees(args, rescaled_data, rescaled_dir)

    original = np.load(original_dir / "validation_predictions.npy")
    rescaled = np.load(rescaled_dir / "validation_predictions.npy")

    assert (original_dir / "target_scaler.joblib").exists()
    scaler = joblib.load(original_dir / "target_scaler.joblib")
    np.testing.assert_allclose(scaler.mean_, y_train.mean(axis=0), rtol=1e-5)

    # Same trees, so the rescaled target is predicted in its own units
    # and every other target is predicted identically.
    np.testing.assert_allclose(rescaled[:, 0], original[:, 0] * 1024.0, rtol=1e-5)
    np.testing.assert_allclose(rescaled[:, 1:], original[:, 1:], rtol=1e-5)
