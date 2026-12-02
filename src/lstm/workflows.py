"""LSTM workflows for energy forecasting."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from keras.layers import LSTM, Dense
from keras.models import Sequential
from numpy import hstack

from lstm.jobs import (
    evaluate_naive_baseline,
    evaluate_prediction,
    load_data,
    plot_parity_graph,
    plot_predicted_vs_expected,
    scale_data,
    split_sequence,
    train_val_test_split,
)

# Schema:
# 1. load_data
# 2. train_val_test_split
# 3. scale_data
# 4. split_sequence
# 5. define model
# 6. fit model
# 7. make prediction
# 8. evaluate prediction

@dataclass
class BaseLstmForecastingWorkflow:
    data_path: Path
    model_path: Path
    results_path: Path
    target_column: str = 'load_mwh'
    unit: int = 100
    activation: str = 'relu'
    return_sequences: bool = True
    optimizer: str = 'adam'
    loss: str = 'mse'
    epochs: int = 50
    verbose: int = 0
    experiment_name: str = "univariant"

    def run(self, n_steps_in=24, n_steps_out=24, n_features=1): # x: features, y: target
        """Run the LSTM forecasting workflow.

        Args:
            n_steps_in (int): Number of input time steps.
            n_steps_out (int): Number of output time steps.
            n_features (int): Number of features in the input data.
        """
        # define input sequence
        df = load_data(self.data_path)
        train, val, test = train_val_test_split(df)
        train_scaled, val_scaled, test_scaled, feature_scaler, target_scaler = scale_data(train, val, test, target_column=self.target_column)
        # split into samples
        x_train, y_train = split_sequence(train_scaled, n_steps_in=n_steps_in, n_steps_out=n_steps_out)
        x_val, y_val = split_sequence(val_scaled, n_steps_in=n_steps_in, n_steps_out=n_steps_out)
        x_test, y_test = split_sequence(test_scaled, n_steps_in=n_steps_in, n_steps_out=n_steps_out)
        # reshape from [samples, timesteps] into [samples, timesteps, features]
        x_train = x_train.reshape((x_train.shape[0], x_train.shape[1], n_features))
        x_val = x_val.reshape((x_val.shape[0], x_val.shape[1], n_features))
        x_test = x_test.reshape((x_test.shape[0], x_test.shape[1], n_features))
        # define model
        model = Sequential()
        model.add(LSTM(self.unit, activation=self.activation, return_sequences=self.return_sequences, input_shape=(n_steps_in, n_features)))
        model.add(LSTM(self.unit, activation=self.activation))
        model.add(Dense(n_steps_out))
        model.compile(optimizer=self.optimizer, loss=self.loss)
        # fit model
        model.fit(x_train, y_train, epochs=self.epochs, verbose=self.verbose, validation_data=(x_val, y_val))
        # prediction
        x_test = x_test[0].reshape((1, n_steps_in, n_features))
        y_pred = model.predict(x_test, verbose=self.verbose)
        return y_pred, feature_scaler, target_scaler

    def evaluate(self, y_pred, y_true):
        """Evaluate the model's prediction against the true values.

        Args:
            y_pred (array-like): Predicted values.
            y_true (array-like): True values.
            target_scaler (sklearn.preprocessing scaler, optional): Scaler used for the target variable. Defaults to None.

        Returns:
            dict: Evaluation metrics.
        """
        result = f'Naive Baseline: {evaluate_naive_baseline(y_pred, y_true)} \n Current Model: S{evaluate_prediction(y_pred, y_true)}'
        with open(self.results_path + "results.txt", "w") as f:
            f.write(result)

        return result

    def plot(self, y_true, y_pred):
        """Plot the predicted values against the true values.

        Args:
            y_pred (array-like): Predicted values.
            y_true (array-like): True values.
        """
        plot_parity_graph(y_true, y_pred, plot_path=f"{self.results_path}/{self.experiment_name}_parity_plot.png")
        plot_predicted_vs_expected(y_true, y_pred, plot_path=f"{self.results_path}/{self.experiment_name}_predicted_vs_expected.png")

@dataclass
class UnivariantLstmForecastingWorkflow(BaseLstmForecastingWorkflow):
    # Inherits data_path, model_path, and results_path from BaseLstmForecastingWorkflow



@dataclass
class MultivariantLstmForecastingWorkflow(BaseLstmForecastingWorkflow):
    # Inherits data_path, model_path, and results_path from BaseLstmForecastingWorkflow








# define input sequence
in_seq1 = array([10, 20, 30, 40, 50, 60, 70, 80, 90])
in_seq2 = array([15, 25, 35, 45, 55, 65, 75, 85, 95])
out_seq = array([in_seq1[i]+in_seq2[i] for i in range(len(in_seq1))])
# convert to [rows, columns] structure
in_seq1 = in_seq1.reshape((len(in_seq1), 1))
in_seq2 = in_seq2.reshape((len(in_seq2), 1))
out_seq = out_seq.reshape((len(out_seq), 1))
# horizontally stack columns
dataset = hstack((in_seq1, in_seq2, out_seq))
# choose a number of time steps
n_steps_in, n_steps_out = 3, 2
# covert into input/output
X, y = split_sequence(dataset, n_steps_in, n_steps_out)
print(X.shape, y.shape)
# summarize the data
for i in range(len(X)):
	print(X[i], y[i])