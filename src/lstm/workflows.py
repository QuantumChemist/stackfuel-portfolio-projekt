"""LSTM workflows for energy forecasting."""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf
from keras.callbacks import EarlyStopping
from keras.layers import LSTM, Dense, Input
from keras.models import Sequential, load_model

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
class BaseLstmForecastingWorkflow(ABC):
    """Base class for LSTM forecasting workflows."""

    data_file_path: Path | str
    model_directory_path: Path | str
    results_directory_path: Path | str
    experiment_name: str = "base"
    unit: int = 100
    activation: str = "tanh"  # 'relu'
    optimizer: str = "adam"
    loss: str = "mse"
    epochs: int = 50
    verbose: int = 1
    n_steps_in: int = 168
    n_steps_out: int = 24
    shuffle: bool = False
    seed: int = 42
    early_stopping_monitor: str = "val_loss"
    early_stopping_mode: str = "min"
    early_stopping_patience: int = 5
    early_stopping_min_delta: float = 5e-4
    early_stopping_restore_best_weights: bool = True
    early_stopping_verbose: int = 1

    def __post_init__(self):
        self.data_file_path = Path(self.data_file_path)
        self.model_directory_path = Path(self.model_directory_path)
        self.results_directory_path = Path(self.results_directory_path)

    @abstractmethod
    def _prepare_feature_cols(  # was gegen die Template-Methode spricht: https://puredanger.github.io/tech.puredanger.com/2007/07/03/pattern-hate-template/ (in meinem Fall mit flachen Hierachien nicht so relevant)
        self, target_col: str, feature_cols: list[str] | None = None
    ) -> list[str]:
        """Resolve and validate feature columns in subclasses."""
        raise NotImplementedError("Subclasses must implement this method.")

    def run(
        self,
        target_col: str = "load_(MWh)",
        feature_cols: list[str] | None = None,
        index_col: str = "timestamp",
        experiment_suffix: str = "",
    ) -> tuple[
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        Sequential,
        object,
        pd.Index,
    ]:  # x: features, y: target
        """Run the LSTM forecasting workflow.

        Args:
            feature_cols (list[str]): List of feature column names in the input data.
            target_col (str): Name of the target column. Defaults to 'load_(MWh)'.
            index_col (str): Name of the index column. Defaults to 'timestamp'.
        """
        feature_cols = self._prepare_feature_cols(target_col, feature_cols)

        # Set seed for reproducibility
        tf.random.set_seed(self.seed)
        np.random.seed(self.seed)

        # Create output directories
        self.model_directory_path.mkdir(parents=True, exist_ok=True)
        self.results_directory_path.mkdir(parents=True, exist_ok=True)

        # define input sequence
        df = load_data(
            self.data_file_path,
            feature_cols=feature_cols,
            target_col=target_col,
            index_col=index_col,
        )
        train, val, test = train_val_test_split(df)
        train_scaled, val_scaled, test_scaled, feature_scaler = scale_data(
            train, val, test, target_col=target_col
        )
        # split into samples
        x_train, y_train = split_sequence(
            train_scaled, n_steps_in=self.n_steps_in, n_steps_out=self.n_steps_out
        )
        x_val, y_val = split_sequence(
            val_scaled, n_steps_in=self.n_steps_in, n_steps_out=self.n_steps_out
        )
        x_test, y_test = split_sequence(
            test_scaled, n_steps_in=self.n_steps_in, n_steps_out=self.n_steps_out
        )
        # save start date of the test set
        test_index = test.index
        # define model > mehrere Layer
        model = Sequential()
        model.add(
            Input(shape=(self.n_steps_in, x_train.shape[2]))
        )  # Keras 3 Input syntax
        model.add(
            LSTM(
                units=self.unit,
                activation=self.activation,
                return_sequences=True,
            )
        )  # return_sequences muss True sein für die erste LSTM-Schicht, sonst bekommt zweiter LSTM-Schicht 2D-Input und das Model bricht
        model.add(LSTM(units=self.unit, activation=self.activation))
        model.add(Dense(self.n_steps_out))  # output layer
        model.compile(optimizer=self.optimizer, loss=self.loss)
        # define early stopping callback
        early_stopping = EarlyStopping(
            monitor=self.early_stopping_monitor,
            mode=self.early_stopping_mode,
            patience=self.early_stopping_patience,
            min_delta=self.early_stopping_min_delta,
            restore_best_weights=self.early_stopping_restore_best_weights,
            verbose=self.early_stopping_verbose,
        )
        # fit and save model
        model.fit(
            x_train,
            y_train,
            epochs=self.epochs,
            verbose=self.verbose,
            validation_data=(x_val, y_val),
            callbacks=[early_stopping],
            shuffle=self.shuffle,
        )
        model.save(
            self.model_directory_path
            / f"{self.experiment_name}{experiment_suffix}_model.keras"
        )
        # prediction
        y_pred = model.predict(
            x_test, verbose=self.verbose
        )  # das LSTM nutzt die 168 h in x_test um die nächsten 24 h in y_pred vorherzusagen
        # naive baseline prediction
        y_naive = x_test[
            :, -self.n_steps_out :, 0
        ]  # Naive baseline: use the last n_steps_out values from the input sequence as the prediction
        # inverse scale einfach alles lol
        y_test = inverse_scale_target(y_test, feature_scaler)
        y_pred = inverse_scale_target(y_pred, feature_scaler)
        y_naive = inverse_scale_target(y_naive, feature_scaler)
        return x_test, y_test, y_pred, y_naive, model, feature_scaler, test_index

    def run_from_model(
        self, x_test, y_test, feature_scaler, test_index, experiment_suffix=""
    ) -> tuple[
        np.ndarray, np.ndarray, np.ndarray, np.ndarray, Sequential, object, pd.Index
    ]:
        """Run the model from a saved state and make predictions.

        Args:
            x_test (np.ndarray): Scaled test input data.
            y_test (np.ndarray): Test target data, already in original units (as returned by run).
            experiment_suffix: Suffix for the experiment, used to load the correct model.
            feature_scaler: Scaler used for feature normalization.

        Returns:
            tuple: (x_test, y_test, y_pred, y_naive, model, feature_scaler, test_index)
        """

        model = load_model(
            self.model_directory_path
            / f"{self.experiment_name}{experiment_suffix}_model.keras"
        )
        y_pred = model.predict(x_test, verbose=self.verbose)
        y_pred = inverse_scale_target(y_pred, feature_scaler)
        y_naive = x_test[:, -self.n_steps_out :, 0]
        y_naive = inverse_scale_target(y_naive, feature_scaler)
        return x_test, y_test, y_pred, y_naive, model, feature_scaler, test_index

    def split_data(
        self, feature_cols, target_col, index_col
    ):  # convenient wenn man mit vorhandenem Model arbeitet und seine Daten noch splitten muss
        """Split the data into training, validation, and test sets, and scale it."""
        # define input sequence
        df = load_data(
            self.data_file_path,
            feature_cols=feature_cols,
            target_col=target_col,
            index_col=index_col,
        )
        train, val, test = train_val_test_split(df)
        train_scaled, val_scaled, test_scaled, feature_scaler = scale_data(
            train, val, test, target_col=target_col
        )
        # split into samples
        x_train, y_train = split_sequence(
            train_scaled, n_steps_in=self.n_steps_in, n_steps_out=self.n_steps_out
        )
        x_val, y_val = split_sequence(
            val_scaled, n_steps_in=self.n_steps_in, n_steps_out=self.n_steps_out
        )
        x_test, y_test = split_sequence(
            test_scaled, n_steps_in=self.n_steps_in, n_steps_out=self.n_steps_out
        )
        # save start date of the test set
        test_index = test.index

        return (
            x_train,
            y_train,
            x_val,
            y_val,
            x_test,
            y_test,
            feature_scaler,
            test_index,
        )

    def evaluate(self, y_test, y_pred, y_naive, experiment_suffix=""):
        """Evaluate the model's prediction against the true values.

        Args:
            y_test (array-like): Test target values.
            y_pred (array-like): Predicted values.
            y_naive (array-like): Naive baseline predictions.

        Returns:
            dict: Evaluation metrics.
        """
        result = f"Naive Baseline: {evaluate_prediction(y_test, y_naive)} \nCurrent Model: {evaluate_prediction(y_test, y_pred)}"
        with open(
            self.results_directory_path
            / f"{self.experiment_name}{experiment_suffix}_results.txt",
            "w",
        ) as f:
            f.write(result)

        return result

    def plot(self, y_test, y_pred, test_index, experiment_suffix=""):
        """Plot the predicted values against the true values.

        Args:
            y_test (array-like): Test target values.
            y_pred (array-like): Predicted values.
            test_index (pd.Index): Index of the start date test data.
        """
        plot_parity_graph(
            y_test,
            y_pred,
            plot_path=f"{self.results_directory_path}/{self.experiment_name}{experiment_suffix}_parity_plot.png",
        )
        plot_predicted_vs_expected(
            y_test,
            y_pred,
            test_index=test_index,
            n_steps_in=self.n_steps_in,
            plot_path=f"{self.results_directory_path}/{self.experiment_name}{experiment_suffix}_predicted_vs_expected.png",
        )


@dataclass
class UnivariateLstmForecastingWorkflow(BaseLstmForecastingWorkflow):
    """Univariate LSTM forecasting workflow."""

    experiment_name: str = "univariate"

    def _prepare_feature_cols(
        self, target_col: str, feature_cols: list[str] | None = None
    ) -> list[str]:
        """Prepare feature columns for univariate workflow.

        Args:
            target_col (str): Name of the target column.
            feature_cols (list[str] | None): None. Only listed because the method signature requires it.

        Returns:
            list[str]: List containing only the target column.
        """
        if target_col is None:
            raise ValueError("target_col must be provided.")
        if feature_cols is not None:
            raise ValueError(f"Univariate workflow only accepts ['{target_col}'].")
        return [target_col]


@dataclass
class MultivariateLstmForecastingWorkflow(BaseLstmForecastingWorkflow):
    """Multivariate LSTM forecasting workflow."""

    required_feature_cols: list[str] = field(default_factory=list)

    def _prepare_feature_cols(
        self, target_col: str, feature_cols: list[str] | None = None
    ) -> list[str]:
        """Prepare feature columns for multivariate workflow.

        Args:
            target_col (str): Name of the target column.
            feature_cols (list[str] | None): List of feature columns.

        Returns:
            list[str]: List of feature columns including the target column.
        """
        feature_cols_merged = list(self.required_feature_cols)
        feature_cols_merged += [
            col for col in (feature_cols or []) if col not in feature_cols_merged
        ]

        if not feature_cols_merged or len(feature_cols_merged) < 2:
            raise ValueError(
                "Multivariate workflow requires at least 2 feature columns."
            )
        if target_col not in feature_cols_merged:
            raise ValueError(
                f"Target column '{target_col}' must be included in feature columns."
            )
        return feature_cols_merged

    @classmethod
    def no_weather(cls, **kwargs):
        """Create a multivariate workflow instance without weather features."""
        kwargs.setdefault("experiment_name", "multivariate_no_weather")
        kwargs.setdefault(
            "required_feature_cols", ["load_(MWh)", "solar_(MWh)", "wind_(MWh)"]
        )
        return cls(**kwargs)

    @classmethod
    def frankfurt(cls, **kwargs):
        """Create a multivariate workflow instance for Frankfurt am Main."""
        kwargs.setdefault("experiment_name", "multivariate_frankfurt_am_main")
        kwargs.setdefault(
            "required_feature_cols",
            [
                "load_(MWh)",
                "solar_(MWh)",
                "wind_(MWh)",
                "temp_fam_2m_(°C)",
                "solar_fam_(rad)",
                "wind_fam_(km/h)",
            ],
        )
        return cls(**kwargs)

    @classmethod
    def four_cities(cls, **kwargs):
        """Create a multivariate workflow instance for four cities' mean."""
        kwargs.setdefault("experiment_name", "multivariate_four_cities")
        kwargs.setdefault(
            "required_feature_cols",
            [
                "load_(MWh)",
                "solar_(MWh)",
                "wind_(MWh)",
                "temp_4cities_2m_(°C)",
                "solar_4cities_(rad)",
                "wind_4cities_(km/h)",
            ],
        )
        return cls(**kwargs)
