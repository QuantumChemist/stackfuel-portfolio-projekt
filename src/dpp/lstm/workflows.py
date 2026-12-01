"""LSTM workflows for energy forecasting."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd


@dataclass
class UnivariantLstmForecastingWorkflow:
    data_path: Path
    model_path: Path
    results_path: Path


@dataclass
class MultivariantLstmForecastingWorkflow:
    data_path: Path
    model_path: Path
    results_path: Path