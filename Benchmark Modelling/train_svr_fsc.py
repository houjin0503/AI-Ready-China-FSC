# -*- coding: utf-8 -*-
"""
Purpose:
    - Train SVR model for FSC estimation using pixel-level samples.
    - Training/Validation sets are randomly downsampled by 0.1% (1‰).
    - Test set always uses full samples.
    - Includes metrics (RMSE, MAE, Pearson R), Excel output, and model saving.
    - Designed for raster patches with 20 feature bands.
"""

import os
import re
import time
import joblib
import warnings
from typing import Tuple

import numpy as np
import pandas as pd
import rasterio
from tqdm import tqdm
from sklearn.svm import SVR
from sklearn.metrics import mean_absolute_error
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from scipy.stats import pearsonr

warnings.filterwarnings("ignore")


# ========================= Configuration ========================= #

CONFIG = {
    "ROOT_DIR": r"G:\2021_snow_season",
    "TRAIN_TXT": "Training.txt",
    "VAL_TXT": "Validation.txt",
    "TEST_TXT": "Testing.txt",

    "FNAME_REGEX": r"^(\d{8})_([a-z]\d+[a-z]\d+)_(\d+)\.tif$",

    # SVR settings
    "KERNEL": "rbf",
    "C": 10.0,
    "EPSILON": 0.1,
    "GAMMA": "scale",
    "MAX_SAMPLES": 1_000_000,
    "RANDOM_STATE": 42,

    # Output
    "OUT_DIR": r"G:\2021_snow_season\02_model_outputs",
    "MODEL_FILE": r"model\svr_best_model.joblib",
    "RESULTS_XLSX": r"results\svr_fsc_results.xlsx",

    # Sampling ratio for training & validation
    "SAMPLE_FRACTION": 0.001
}

os.makedirs(CONFIG["OUT_DIR"], exist_ok=True)

MODEL_PATH = os.path.join(CONFIG["OUT_DIR"], CONFIG["MODEL_FILE"])
RESULT_XLSX_PATH = os.path.join(CONFIG["OUT_DIR"], CONFIG["RESULTS_XLSX"])

FNAME_RE = re.compile(CONFIG["FNAME_REGEX"], re.IGNORECASE)


# ========================= Utility Functions ========================= #

def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Tuple[float, float, float]:
    """
    Compute RMSE, MAE, and Pearson R coefficient.
    """
    y_true = y_true.reshape(-1)
    y_pred = y_pred.reshape(-1)

    rmse = np.sqrt(np.mean((y_pred - y_true) ** 2))
    mae = mean_absolute_error(y_true, y_pred)

    try:
        r, _ = pearsonr(y_true, y_pred)
    except Exception:
        r = float("nan")

    return rmse, mae, r


def sample_subset(X: np.ndarray, y: np.ndarray,
                  fraction: float = 0.001,
                  random_state: int = 42) -> Tuple[np.ndarray, np.ndarray]:
    """
    Randomly sample a fraction of dataset. At least 1 sample is kept.
    """
    n = X.shape[0]
    sample_count = max(1, int(n * fraction))

    rng = np.random.default_rng(random_state)
    idx = rng.choice(n, sample_count, replace=False)

    return X[idx], y[idx]


# ========================= Data Loading ========================= #

def load_split(root_dir: str, subfolder: str, list_file: str) -> Tuple[np.ndarray, np.ndarray]:
    """
    Load feature/label pairs for a dataset split.

    Returns:
        X: [num_pixels, 20]
        y: [num_pixels]
    """
    txt_path1 = os.path.join(root_dir, list_file)
    txt_path2 = os.path.join(root_dir, subfolder, list_file)
    txt_path = txt_path1 if os.path.isfile(txt_path1) else txt_path2

    if not os.path.isfile(txt_path):
        raise FileNotFoundError(f"List file not found: {txt_path}")

    features = []
    labels = []

    fsc_dir_split = os.path.join(root_dir, subfolder, "FSC")
    fsc_dir_root = os.path.join(root_dir, "FSC")

    with open(txt_path, "r", encoding="utf-8") as f:
        items = [x.strip() for x in f if x.strip()]

    for filename in tqdm(items, desc=f"Loading {subfolder}", unit="file"):
        match = FNAME_RE.match(os.path.basename(filename))
        if not match:
            continue

        date, rowcol, label_id = match.groups()
        fsc_name = f"{date}_{rowcol}_{label_id}_FSC.tif"

        # Attribute file path resolution
        if os.path.isabs(filename):
            attr_path = filename
        else:
            p1 = os.path.join(root_dir, subfolder, filename)
            p2 = os.path.join(root_dir, filename)
            attr_path = p1 if os.path.isfile(p1) else (p2 if os.path.isfile(p2) else None)

        if attr_path is None or not os.path.isfile(attr_path):
            continue

        # FSC label file finding
        f1 = os.path.join(fsc_dir_split, fsc_name)
        f2 = os.path.join(fsc_dir_root, fsc_name)
        fsc_path = f1 if os.path.isfile(f1) else (f2 if os.path.isfile(f2) else None)
        if fsc_path is None:
            continue

        try:
            with rasterio.open(attr_path) as src_attr:
                arr_attr = src_attr.read().astype(np.float32)

            with rasterio.open(fsc_path) as src_fsc:
                arr_fsc = src_fsc.read(1).astype(np.float32) * 0.01

        except Exception:
            continue

        if arr_attr.shape[0] != 20 or arr_attr.shape[1:] != arr_fsc.shape:
            continue

        features.append(arr_attr.reshape(20, -1).T)
        labels.append(arr_fsc.reshape(-1))

    if len(features) == 0:
        return np.zeros((0, 20), dtype=np.float32), np.zeros((0,), dtype=np.float32)

    X = np.concatenate(features, axis=0)
    y = np.concatenate(labels, axis=0)

    return X, y


# ========================= Main Process ========================= #

def main():
    t_start = time.time()
    print("=== SVR FSC Estimation (Sampled Training) ===")

    root_dir = CONFIG["ROOT_DIR"]
    frac = CONFIG["SAMPLE_FRACTION"]

    # Load datasets
    X_train_raw, y_train_raw = load_split(root_dir, "Training", CONFIG["TRAIN_TXT"])
    X_val_raw, y_val_raw = load
