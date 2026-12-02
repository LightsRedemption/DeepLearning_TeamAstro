import argparse
import inspect

import pytest

import numpy as np

from src.train_model import parse_max_features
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

