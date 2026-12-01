"""LSTM jobs for energy forecasting."""

from pathlib import Path

import numpy as np
import pandas as pd


def split_sequence(sequence: np.ndarray, 
                   n_steps_in: int, n_steps_out: int, 
				   target_col_idx: int = 0) -> tuple[np.ndarray, np.ndarray]:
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
		raise ValueError("Sequence is too short for the given input and output steps.")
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
		seq_x, seq_y = sequence[i:end_ix, :], sequence[end_ix:out_end_ix, target_col_idx]
		X.append(seq_x)
		y.append(seq_y)
	return np.array(X, dtype=np.float32), np.array(y, dtype=np.float32)

def load_data(file_path: str) -> np.ndarray:
	"""Load time series data from a CSV file.

	Args:
		file_path (str): Path to the CSV file.

	Returns:
		np.ndarray: Loaded data as a NumPy array.
	"""
	return np.loadtxt(file_path, delimiter=',', skiprows=1)

