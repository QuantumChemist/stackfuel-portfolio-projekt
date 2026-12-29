"""LSTM jobs for energy forecasting."""

from pathlib import Path

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, root_mean_squared_error
from sklearn.preprocessing import StandardScaler


def split_sequence(
    sequence: np.ndarray, n_steps_in: int, n_steps_out: int, target_col_idx: int = 0
) -> tuple[np.ndarray, np.ndarray]:
    """Split a 1D or 2D sequence array into sliding input windows and targets.

    Args:
            sequence (np.ndarray): Input sequence array.
            n_steps_in (int): Number of time steps for input windows.
            n_steps_out (int): Number of time steps for output targets.
            target_col_idx (int, optional): Index of the target column in the sequence. Defaults to 0.

    Returns:
            tuple[np.ndarray, np.ndarray]: Tuple containing input windows (X) and targets (y).

    Code ispired from: # https://machinelearningmastery.com/how-to-develop-lstm-models-for-time-series-forecasting/
    """
    if len(sequence) < n_steps_in + n_steps_out:
        raise ValueError(
            f"Sequence {len(sequence)} is too short for the given input {n_steps_in} and output steps {n_steps_out}."
        )
    if sequence.ndim == 1:
        sequence = sequence.reshape((len(sequence), 1))

    X, y = [], []
    for i in range(len(sequence)):
        # find the end of this pattern
        end_ix = i + n_steps_in
        out_end_ix = end_ix + n_steps_out
        # check if we are beyond the sequence
        if out_end_ix > len(sequence):
            break
        # gather input and output parts of the pattern
        seq_x, seq_y = (
            sequence[i:end_ix, :],
            sequence[end_ix:out_end_ix, target_col_idx],
        )
        X.append(seq_x)
        y.append(seq_y)
    return np.array(X, dtype=np.float32), np.array(y, dtype=np.float32)


def load_data(
    file_path: (
        Path | str
    ),  # Annahme: Saubere Daten in CSV-Format (ich weiß das kann auch zu Fehlern führen)
    feature_cols: list[str] | None = None,
    target_col: str = "load_(MWh)",
    index_col: str = "timestamp",
) -> pd.DataFrame:
    """Load time series data from a CSV file.

    Args:
            file_path (Path | str): Path to the feature CSV file.
            feature_cols (list[str] | None, optional): List of feature column names to load. Defaults to None.
            target_col (str, optional): Name of the target column. Defaults to "load_(MWh)".
            index_col (str, optional): Name of the index column. Defaults to "timestamp".

    Returns:
            Chronologically sorted pd.DataFrame with target_col at index 0.
    """
    df = pd.read_csv(file_path, index_col=index_col, parse_dates=True)
    if target_col not in df.columns:
        raise ValueError(f"Target column '{target_col}' not found in dataset.")

    if feature_cols is None:
        ordered_cols = [target_col] + [c for c in df.columns if c != target_col]
    else:
        ordered_cols = [target_col] + [c for c in feature_cols if c != target_col]

    # one last NaN check für alle Fälle
    if df[ordered_cols].isna().any().any():
        raise ValueError("Data contains NaN values.")

    return df[ordered_cols].sort_index()


def train_val_test_split(
    df: pd.DataFrame,
    train_size: float = 0.6,  # 60/20/20 spplit für saisonale Daten dann 3/1/1 Jahre
    val_size: float = 0.2,
    test_size: float = 0.2,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split a DataFrame into train, validation, and test sets chronologically.

    Args:
            df (pd.DataFrame): Input DataFrame.
            train_size (float, optional): Proportion of data for the training set. Defaults to 0.6.
            val_size (float, optional): Proportion of data for the validation set. Defaults to 0.2.
            test_size (float, optional): Proportion of data for the test set. Defaults to 0.2.

    Returns:
            tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]: Train, validation, and test DataFrames.
    """
    if not np.isclose(train_size + val_size + test_size, 1.0):
        raise ValueError("train_size, val_size, and test_size must sum to 1.")
    n = len(df)
    train_end = int(n * train_size)
    val_end = train_end + int(n * val_size)
    train_df = df.iloc[:train_end]
    val_df = df.iloc[train_end:val_end]
    test_df = df.iloc[val_end:]
    return train_df, val_df, test_df


def scale_data(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    target_col: str = "load_(MWh)",
) -> tuple[np.ndarray, np.ndarray, np.ndarray, StandardScaler]:
    """Scale train, validation, and test sets using StandardScaler.

    Args:
            train_df (pd.DataFrame): Training DataFrame.
            val_df (pd.DataFrame): Validation DataFrame.
            test_df (pd.DataFrame): Test DataFrame.
            target_col (str, optional): Name of the target column. Defaults to "load_(MWh)".

    Returns:
            Scaled train, validation, and test arrays, plus feature_scaler.
    """

    if train_df.columns[0] != target_col:
        raise ValueError(
            f"The first column of train_df must be the target column '{target_col}'."
        )
    if val_df.columns[0] != target_col:
        raise ValueError(
            f"The first column of val_df must be the target column '{target_col}'."
        )
    if test_df.columns[0] != target_col:
        raise ValueError(
            f"The first column of test_df must be the target column '{target_col}'."
        )

    feature_scaler = StandardScaler()
    train_scaled = feature_scaler.fit_transform(
        train_df
    )  # target wird hier ausdrücklichS mitskaliert!!!
    val_scaled = feature_scaler.transform(val_df)
    test_scaled = feature_scaler.transform(test_df)

    return train_scaled, val_scaled, test_scaled, feature_scaler


def inverse_scale_target(
    y_scaled: np.ndarray, feature_scaler: StandardScaler, target_col_idx: int = 0
) -> np.ndarray:
    """Inverse transform the scaled target column using the feature scaler.

    Works on arrays of any shape, e.g. (N, 24) predictions or (N, 168) input windows.

    Args:
        y_scaled (np.ndarray): Scaled target values.
        feature_scaler (StandardScaler): Fitted feature scaler.
        target_col_idx (int, optional): Index of the target column in the original data. Defaults to 0.

    Returns:
        np.ndarray: Inverse transformed target values with the same shape as the input.
    """
    return (
        y_scaled * feature_scaler.scale_[target_col_idx]
        + feature_scaler.mean_[target_col_idx]
    )  # das inverse weil StandardScaler beim Skalieren Folgendes rechnet: z = (x - mean) / scale, siehe https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.StandardScaler.html


def evaluate_prediction(y_test: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Evaluate predictions using MAE, RMSE, and MAPE in original MWh units."""

    mae = float(mean_absolute_error(y_test, y_pred))
    rmse = float(root_mean_squared_error(y_test, y_pred))
    eps = 1e-10  # small constant to avoid division by zero in MAPE calculation
    mape = float(
        np.mean(np.abs(y_test - y_pred) / np.maximum(np.abs(y_test), eps)) * 100
    )  # Nulldivision vermeiden wie in scikit-learn
    wape = float(
        np.sum(np.abs(y_test - y_pred)) / np.sum(np.abs(y_test)) * 100
    )  # Weighted Absolute Percentage Error (WAPE) in percent

    return {
        "mae_mwh": round(mae, 1),
        "rmse_mwh": round(rmse, 1),
        "mape_pct": round(mape, 2),
        "wape_pct": round(wape, 2),
    }


def plot_parity_graph(
    y_test: np.ndarray,
    y_pred: np.ndarray,
    title: str = "Parity Plot: Tatsächliche vs. Prognostizierte Netzlast",
    x_label: str = "Tatsächliche Netzlast [MWh]",
    y_label: str = "Prognostizierte Netzlast [MWh]",
    plot_path: Path | str | None = None,
) -> None:
    """Plot a parity scatter plot of true vs predicted load values in MWh."""

    plt.figure(figsize=(6, 6))
    plt.scatter(y_test, y_pred, alpha=0.25, s=10)
    min_val, max_val = float(y_test.min()), float(y_test.max())
    plt.plot([min_val, max_val], [min_val, max_val], "r--", linewidth=1.5)
    plt.xlabel(x_label)
    plt.ylabel(y_label)
    plt.title(title)
    plt.tight_layout()
    if plot_path:
        plt.savefig(plot_path)
    plt.show()  # optional machen


def plot_predicted_vs_expected(
    y_test: np.ndarray,
    y_pred: np.ndarray,
    test_index: pd.Index,
    start_idx: int | None = None,
    n_steps_in: int = 168,  # default value for input window size
    title: str = "24h-Prognose vs. Tatsächliche Netzlast",
    y_label: str = "Netzlast [MWh]",
    plot_path: Path | str | None = None,
) -> None:
    """Plot non-overlapping day-ahead forecast windows against actual values."""
    n_steps_out = y_test.shape[1]
    if start_idx is None:
        start_idx = len(y_test) - 1

    end_idx = min(start_idx + n_steps_out, len(y_test))
    indices = range(start_idx, end_idx, n_steps_out)

    true_series = np.concatenate([y_test[i] for i in indices])
    pred_series = np.concatenate([y_pred[i] for i in indices])

    # Echte Zeitstempel der Zielwerte
    first = n_steps_in + start_idx
    times = test_index[first : first + len(true_series)]
    if times.tz is None:
        x_label = "Zeit"
    else:
        x_label = "Zeit (Europe/Berlin)"
        times = times.tz_convert("Europe/Berlin")  # lokale Zeit statt UTC

    fig, ax = plt.subplots(figsize=(12, 4))
    ax.plot(times, true_series, label="Tatsächlich (SMARD)", linewidth=2)
    ax.plot(times, pred_series, label="Prognose (LSTM)", linestyle="--", linewidth=2)
    ax.set_xlabel(x_label)
    ax.set_ylabel(y_label)
    ax.xaxis.set_major_locator(mdates.HourLocator(interval=3, tz=times.tz))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%d.%m.\n%H:%M", tz=times.tz))
    ax.set_xlim(times[0], times[-1])
    ax.set_title(f"{title}: {times[0]:%d.%m.%Y %H:%M} – {times[-1]:%d.%m.%Y %H:%M}")
    ax.legend()
    fig.tight_layout()
    if plot_path:
        fig.savefig(plot_path)
    plt.show()
