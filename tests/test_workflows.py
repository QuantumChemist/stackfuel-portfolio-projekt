"""Tests for the workflows module."""

import numpy as np
import pytest

from lstm.workflows import (
    BaseLstmForecastingWorkflow,
    MultivariateLstmForecastingWorkflow,
    UnivariateLstmForecastingWorkflow,
)


@pytest.fixture
def workflow_params():
    return {
        "data_file_path": "tests/test_data.csv",
        "model_directory_path": "tests/test_models",
        "results_directory_path": "tests/test_results",
        "experiment_name": "test_experiment",
        "n_steps_in": 76, # mit 60:20:20 komme ich bei 500 Gesamtdaten auf 300:100:100, daher 76 + 24
        "n_steps_out": 24,
    }

def test_univariate_workflow(workflow_params):
    workflow = UnivariateLstmForecastingWorkflow(**workflow_params)
    assert workflow.experiment_name == "test_experiment"
    assert workflow.n_steps_in == 76
    assert workflow.n_steps_out == 24

def test_univariate_workflow_run(workflow_params):
    workflow = UnivariateLstmForecastingWorkflow(**workflow_params)
    workflow.run(target_col="load_(MWh)")
    assert workflow.run(target_col="load_(MWh)") is not None

def test_univariate_workflow_run_from_model(workflow_params):
    workflow = UnivariateLstmForecastingWorkflow(**workflow_params)
    x_test, y_test, y_pred_1, _, model, feature_scaler, test_index = workflow.run(target_col="load_(MWh)")
    _, _, y_pred_2, _, _, _, _ = workflow.run_from_model(x_test=x_test, y_test=y_test, feature_scaler=feature_scaler, test_index=test_index)
    assert model is not None
    assert feature_scaler is not None
    np.testing.assert_allclose(y_pred_1, y_pred_2, rtol=1e-5)

def test_univariate_aborts_with_feature_cols(workflow_params):
    workflow = UnivariateLstmForecastingWorkflow(**workflow_params)
    with pytest.raises(ValueError):
        workflow.run(target_col="load_(MWh)", feature_cols=["load_(MWh)", "solar_(MWh)"])

def test_univariate_workflow_evaluate(workflow_params):
    workflow = UnivariateLstmForecastingWorkflow(**workflow_params)
    _x_test, y_test, y_pred, y_naive, *_ = workflow.run(target_col="load_(MWh)")
    result = workflow.evaluate(y_test, y_pred, y_naive)
    assert result is not None  

def test_univariate_workflow_plot(workflow_params):
    workflow = UnivariateLstmForecastingWorkflow(**workflow_params)
    _x_test, y_test, y_pred, _, _, _, test_index = workflow.run(target_col="load_(MWh)")
    workflow.plot(y_test, y_pred, test_index)
    assert True  # If no exception is raised, the plot function works as expected

def test_multivariate_workflow(workflow_params):
    workflow = MultivariateLstmForecastingWorkflow(**workflow_params)
    assert workflow.experiment_name == "test_experiment"
    assert workflow.n_steps_in == 76
    assert workflow.n_steps_out == 24 

def test_multivariate_workflow_run(workflow_params):
    workflow = MultivariateLstmForecastingWorkflow(**(workflow_params | {"experiment_name": "test_multi_experiment"}))
    workflow.run(target_col="load_(MWh)", feature_cols=["load_(MWh)", "solar_(MWh)", "wind_(MWh)"])
    assert workflow.run(target_col="load_(MWh)", feature_cols=["load_(MWh)", "solar_(MWh)", "wind_(MWh)"]) is not None

def test_multivariate_aborts_without_feature_cols(workflow_params):
    workflow = MultivariateLstmForecastingWorkflow(**workflow_params)
    with pytest.raises(ValueError):
        workflow.run(target_col="load_(MWh)")

def test_multivariate_workflow_evaluate(workflow_params):
    workflow = MultivariateLstmForecastingWorkflow(**(workflow_params | {"experiment_name": "test_multi_experiment"}))
    _x_test, y_test, y_pred, y_naive, *_ = workflow.run(target_col="load_(MWh)", feature_cols=["load_(MWh)", "solar_(MWh)", "wind_(MWh)"])
    result = workflow.evaluate(y_test, y_pred, y_naive)
    assert result is not None  

def test_multivariate_workflow_plot(workflow_params):
    workflow = MultivariateLstmForecastingWorkflow(**(workflow_params | {"experiment_name": "test_multi_experiment"}))
    _x_test, y_test, y_pred, _, _, _, test_index = workflow.run(target_col="load_(MWh)", feature_cols=["load_(MWh)", "solar_(MWh)", "wind_(MWh)"])
    workflow.plot(y_test, y_pred, test_index)
    assert True  # If no exception is raised, the plot function works as expected

def test_multivariate_prepare_feature_cols_merges_required_and_provided(workflow_params):
    workflow = MultivariateLstmForecastingWorkflow(**(workflow_params | {"required_feature_cols": ["load_(MWh)"]}))
    feature_cols = workflow._prepare_feature_cols(target_col="load_(MWh)", feature_cols=["solar_(MWh)"])
    assert set(feature_cols) == {"load_(MWh)", "solar_(MWh)"}

def test_multivariate_workflow_frankfurt(workflow_params):
    params = {key: value for key, value in workflow_params.items() if key != "experiment_name"}
    workflow = MultivariateLstmForecastingWorkflow.frankfurt(**(params))
    assert workflow.required_feature_cols == ["load_(MWh)", "solar_(MWh)", "wind_(MWh)", "temp_fam_2m_(°C)", "solar_fam_(rad)", "wind_fam_(km/h)"]
    _x_test, y_test, y_pred, y_naive, *_ = workflow.run(target_col="load_(MWh)")
    result = workflow.evaluate(y_test, y_pred, y_naive)
    assert result is not None

def test_multivariate_workflow_four_cities(workflow_params):
    params = {key: value for key, value in workflow_params.items() if key != "experiment_name"}
    workflow = MultivariateLstmForecastingWorkflow.four_cities(**(params))
    assert workflow.required_feature_cols == ["load_(MWh)", "solar_(MWh)", "wind_(MWh)", "temp_4cities_2m_(°C)", "solar_4cities_(rad)", "wind_4cities_(km/h)"]
    _x_test, y_test, y_pred, y_naive, *_ = workflow.run(target_col="load_(MWh)")
    result = workflow.evaluate(y_test, y_pred, y_naive)
    assert result is not None

def test_base_workflow_prepare_feature_cols_type_error(workflow_params):
    with pytest.raises(TypeError):
        BaseLstmForecastingWorkflow(**workflow_params)