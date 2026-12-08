"""Tests for the jobs module."""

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
    sequence = [1, 2, 3, 4, 5, 6]
    n_steps = 3
    expected_output = [
        ([1, 2, 3], 4),
        ([2, 3, 4], 5),
        ([3, 4, 5], 6)
    ]
    assert split_sequence(sequence, n_steps) == expected_output

def test_load_data():   
    data = load_data("tests/test_data.csv")
    assert data is not None
    assert not data.empty   

def test_train_val_test_split():
    data = load_data("tests/test_data.csv")
    train, val, test = train_val_test_split(data, train_size=0.6, val_size=0.2, test_size=0.2)
    assert len(train) > 0
    assert len(val) > 0
    assert len(test) > 0
    assert len(train) + len(val) + len(test) == len(data)

def test_scale_data():
    data = load_data("tests/test_data.csv")
    scaled_data, scaler = scale_data(data)
    assert scaled_data is not None
    assert not scaled_data.empty
    assert scaler is not None

def test_inverse_scale_target():
    data = load_data("tests/test_data.csv")
    scaled_data, scaler = scale_data(data)
    target = scaled_data.iloc[0, 0]
    original_target = inverse_scale_target(target, scaler, 0)
    assert original_target is not None
    assert original_target == data.iloc[0, 0]   

def test_evaluate_prediction():
    y_true = [1, 2, 3, 4, 5]
    y_pred = [1.1, 1.9, 3.2, 3.8, 5.1]
    result = evaluate_prediction(y_true, y_pred)
    assert result is not None
    assert "mse" in result
    assert "mae" in result

def test_plot_parity_graph():
    import pandas as pd
    data = pd.DataFrame({"y_true": [1, 2, 3], "y_pred": [1.1, 1.9, 3.2]})
    fig = plot_parity_graph(data, "y_true", "y_pred")
    assert fig is not None

def test_plot_predicted_vs_expected():
    import pandas as pd
    data = pd.DataFrame({"y_true": [1, 2, 3], "y_pred": [1.1, 1.9, 3.2]})
    fig = plot_predicted_vs_expected(data, "y_true", "y_pred")
    assert fig is not None