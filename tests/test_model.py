"""Tests unitaires de model_pipeline."""
import numpy as np

from model_pipeline import prepare_data


def test_prepare_data_shapes():
    X_train, X_test, y_train, y_test, _ = prepare_data()
    assert len(X_train) > 0
    assert len(X_test) > 0
    assert len(X_train) == len(y_train)
    assert len(X_test) == len(y_test)


def test_prepare_data_has_no_missing_values():
    X_train, X_test, _, _, _ = prepare_data()
    assert not np.isnan(X_train).any()
    assert not np.isnan(X_test).any()
