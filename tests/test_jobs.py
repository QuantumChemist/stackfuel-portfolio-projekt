"""Tests for the jobs module."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

from lstm.jobs import (
    evaluate_prediction,
    inverse_scale_target,
    load_data,
    plot_parity_graph,
    plot_predicted_vs_expected,
    scale_data,
    split_sequence,
    train_val_test_split,
)


@pytest.fixture
def test_data():
    import pandas as pd
    return pd.DataFrame({"y_true": [1, 2, 3], "y_pred": [1.1, 1.9, 3.2]})


def test_split_sequence():
    sequence = np.array([1, 2, 3, 4, 5, 6])
    X_expected = np.array([[[1.], [2.], [3.], [4.]]], dtype=np.float32)
    y_expected = np.array([[5., 6.]], dtype=np.float32)

    X, y = split_sequence(sequence, n_steps_in=4, n_steps_out=2)

    np.testing.assert_allclose(X, X_expected)
    np.testing.assert_allclose(y, y_expected)

def test_load_data():   
    data = load_data("tests/test_data.csv", feature_cols=["solar_(MWh)","wind_(MWh)"], target_col="load_(MWh)")
    assert data is not None
    assert not data.empty   

def test_train_val_test_split():
    data = load_data("tests/test_data.csv", feature_cols=["solar_(MWh)","wind_(MWh)"], target_col="load_(MWh)")
    train, val, test = train_val_test_split(data, train_size=0.6, val_size=0.2, test_size=0.2)
    assert len(train) > 0
    assert len(val) > 0
    assert len(test) > 0
    assert len(train) + len(val) + len(test) == len(data)

def test_scale_data():
    data = load_data("tests/test_data.csv", feature_cols=["solar_(MWh)","wind_(MWh)"], target_col="load_(MWh)")
    train, val, test = train_val_test_split(data, train_size=0.6, val_size=0.2, test_size=0.2)
    train_scaled, val_scaled, test_scaled, scaler = scale_data(train, val, test, target_col="load_(MWh)")
    assert train_scaled is not None
    assert val_scaled is not None
    assert test_scaled is not None
    assert scaler is not None

    # train sollte je Spalte ~0 Mittelwert haben
    np.testing.assert_allclose(train_scaled.mean(axis=0), 0.0, atol=1e-7)

    # train sollte je Spalte ~1 Std haben
    np.testing.assert_allclose(train_scaled.std(axis=0), 1.0, atol=1e-7)

def test_inverse_scale_target():
    data = load_data("tests/test_data.csv", feature_cols=["solar_(MWh)","wind_(MWh)"], target_col="load_(MWh)"    )
    train, val, test = train_val_test_split(data, train_size=0.6, val_size=0.2, test_size=0.2)
    train_scaled, _, _, scaler = scale_data(train, val, test, target_col="load_(MWh)")
    target = train_scaled[:, 0]
    original_target = inverse_scale_target(target, scaler, 0)
    assert original_target is not None
    np.testing.assert_allclose(original_target,train["load_(MWh)"].to_numpy(),atol=1e-7)

def test_evaluate_prediction():
    y_true = np.array([1, 2, 3, 4, 5], dtype=np.float32)
    y_pred = np.array([1.1, 1.9, 3.2, 3.8, 5.1], dtype=np.float32)

    result = evaluate_prediction(y_true, y_pred)

    assert result is not None
    assert "mae_mwh" in result
    assert "rmse_mwh" in result
    assert "mape_pct" in result

def test_plot_parity_graph(test_data, monkeypatch):
    y_true = test_data["y_true"].to_numpy()
    y_pred = test_data["y_pred"].to_numpy()
    monkeypatch.setattr("matplotlib.pyplot.show", lambda *args, **kwargs: None)
    plot_parity_graph(y_true, y_pred)  
    plt.close()  # aktuelles Figure schließen


def test_plot_predicted_vs_expected(monkeypatch):
    y_test = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32)
    y_pred = np.array([[1.1, 1.9], [2.8, 4.2]], dtype=np.float32)
    monkeypatch.setattr("matplotlib.pyplot.show", lambda *args, **kwargs: None)
    n_steps_in = 3
    test_index = pd.date_range("2024-01-01", periods=n_steps_in + len(y_test), freq="h")
    plot_predicted_vs_expected(y_test, y_pred, test_index=test_index, start_idx=0, n_steps_in=n_steps_in)
    plt.close()  # aktuelles Figure schließen

def test_plot_predicted_vs_expected_with_timezone(monkeypatch):
    y_test = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32)
    y_pred = np.array([[1.1, 1.9], [2.8, 4.2]], dtype=np.float32)
    monkeypatch.setattr("matplotlib.pyplot.show", lambda *args, **kwargs: None)
    n_steps_in = 3
    test_index = pd.date_range("2024-01-01", periods=n_steps_in + len(y_test), freq="h", tz="UTC")
    plot_predicted_vs_expected(y_test, y_pred, test_index=test_index, start_idx=0, n_steps_in=n_steps_in)
    plt.close()  # aktuelles Figure schließen