"""LSTM jobs for energy forecasting."""

# https://machinelearningmastery.com/how-to-develop-lstm-models-for-time-series-forecasting/
import numpy as np


def split_sequence(sequence, n_steps_in, n_steps_out, target_col_idx: int = 0):
	X, y = [], []
	if sequence.ndim == 1:
		sequence = sequence.reshape((len(sequence), 1))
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
	return np.array(X), np.array(y)

