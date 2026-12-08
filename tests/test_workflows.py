"""Tests for the workflows module."""

import pytest

from lstm.workflows import (
    BaseLstmForecastingWorkflow,
    MultivariateLstmForecastingWorkflow,
    UnivariateLstmForecastingWorkflow,
)


@pytest.fixture
def workflow_params():
    return {
        "target_col": "y",
        "feature_cols": ["y", "x1", "x2"],
        "n_steps_in": 168,
        "n_steps_out": 24,
        "unit": 50,
        "activation": "relu",
        "optimizer": "adam",
        "loss": "mse",
        "epochs": 10,
        "verbose": 0,
        "shuffle": True,
        "early_stopping_monitor": "val_loss",
        "early_stopping_mode": "min",
        "early_stopping_patience": 5,
        "early_stopping_min_delta": 0.001,
        "early_stopping_restore_best_weights": True,
        "early_stopping_verbose": 1,
        "model_path": "models",
        "results_path": "results",
        "experiment_name": "test_experiment"
    }

def test_univariate_workflow(workflow_params):
    workflow = UnivariateLstmForecastingWorkflow(**workflow_params)
    assert workflow.experiment_name == "test_experiment"
    assert workflow.n_steps_in == 168
    assert workflow.n_steps_out == 24

def test_multivariate_workflow(workflow_params):
    workflow = MultivariateLstmForecastingWorkflow(**workflow_params)
    assert workflow.experiment_name == "test_experiment"
    assert workflow.n_steps_in == 168
    assert workflow.n_steps_out == 24 

def test_base_workflow(workflow_params):
    workflow = BaseLstmForecastingWorkflow(**workflow_params)
    assert workflow.experiment_name == "test_experiment"
    assert workflow.n_steps_in == 168
    assert workflow.n_steps_out == 24