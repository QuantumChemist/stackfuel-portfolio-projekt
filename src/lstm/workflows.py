"""LSTM workflows for energy forecasting."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import tensorflow as tf
from keras.layers import LSTM, Dense
from keras.models import Sequential

from lstm.jobs import (
    evaluate_naive_baseline,
    evaluate_prediction,
    inverse_scale_target,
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
    unit: int = 100
    activation: str = 'tanh'  # 'relu'
    optimizer: str = 'adam'
    loss: str = 'mse'
    epochs: int = 50
    verbose: int = 0
    experiment_name: str = "univariant"
    n_steps_in: int = 168
    n_steps_out: int = 24
    seed: int = 42

    def run(self, feature_cols: list, target_col: str = 'load_mwh', index_col: str = 'timestamp'): # x: features, y: target
        """Run the LSTM forecasting workflow.

        Args:
            feature_cols (list): List of feature column names in the input data.
            target_col (str): Name of the target column. Defaults to 'load_mwh'.
            index_col (str): Name of the index column. Defaults to 'timestamp'.
        """
        # Set seed for reproducibility
        tf.random.set_seed(self.seed)
        np.random.seed(self.seed)
        
        # Create output directories
        self.model_path.mkdir(parents=True, exist_ok=True)
        self.results_path.mkdir(parents=True, exist_ok=True)
        
        # define input sequence
        df = load_data(self.data_path, feature_cols=feature_cols, target_col=target_col, index_col=index_col)
        train, val, test = train_val_test_split(df)
        train_scaled, val_scaled, test_scaled, feature_scaler = scale_data(train, val, test, target_col=target_col)
        # split into samples
        x_train, y_train = split_sequence(train_scaled, n_steps_in=self.n_steps_in, n_steps_out=self.n_steps_out)
        x_val, y_val = split_sequence(val_scaled, n_steps_in=self.n_steps_in, n_steps_out=self.n_steps_out)
        x_test, y_test = split_sequence(test_scaled, n_steps_in=self.n_steps_in, n_steps_out=self.n_steps_out)
        # define model > mehrere Layer
        model = Sequential()
        model.add(LSTM(units=self.unit, activation=self.activation, return_sequences=True, input_shape=(self.n_steps_in, x_train.shape[2]))) # return_sequences muss True sein für die erste LSTM-Schicht, sonst bekommt zweiter LSTM-Schicht 2D-Input und das Modell bricht
        model.add(LSTM(units=self.unit, activation=self.activation))
        model.add(Dense(self.n_steps_out)) # output layer
        model.compile(optimizer=self.optimizer, loss=self.loss)
        # fit and save model
        model.fit(x_train, y_train, epochs=self.epochs, verbose=self.verbose, validation_data=(x_val, y_val))
        model.save(self.model_path / f"{self.experiment_name}_model.keras")
        # prediction
        y_pred = model.predict(x_test, verbose=self.verbose) 
        # inver scale einfach alles lol
        x_test[:, :, 0] = inverse_scale_target(x_test[:, :, 0], feature_scaler) # Netzlastkanal in MWh für die Baseline, aus den 168 h in x_test sagt das LSTM/Baseline-Modell die 24h vor = y_pred_test, die wir mit den 24h in y_test vergleichen können
        y_test = inverse_scale_target(y_test, feature_scaler)
        y_pred = inverse_scale_target(y_pred, feature_scaler)
        return x_test, y_test, y_pred, model, feature_scaler

    def evaluate(self, x_test, y_test, y_pred):
        """Evaluate the model's prediction against the true values.

        Args:
            x_test (array-like): Test input features.
            y_test (array-like): Test target values.
            y_pred (array-like): Predicted values.

        Returns:
            dict: Evaluation metrics.
        """
        result = f'Naive Baseline: {evaluate_naive_baseline(x_test, y_test)} \n Current Model: {evaluate_prediction(y_test, y_pred)}'
        with open(self.results_path / f"{self.experiment_name}_results.txt", "w") as f:
            f.write(result)

        return result

    def plot(self, y_test, y_pred):
        """Plot the predicted values against the true values.

        Args:
            y_test (array-like): Test target values.
            y_pred (array-like): Predicted values.
        """
        plot_parity_graph(y_test, y_pred, plot_path=f"{self.results_path}/{self.experiment_name}_parity_plot.png")
        plot_predicted_vs_expected(y_test, y_pred, plot_path=f"{self.results_path}/{self.experiment_name}_predicted_vs_expected.png")

@dataclass
class UnivariantLstmForecastingWorkflow(BaseLstmForecastingWorkflow):
    # Inherits data_path, model_path, and results_path from BaseLstmForecastingWorkflow
    pass 



@dataclass
class MultivariantLstmForecastingWorkflow(BaseLstmForecastingWorkflow):
    # Inherits data_path, model_path, and results_path from BaseLstmForecastingWorkflow
    pass

