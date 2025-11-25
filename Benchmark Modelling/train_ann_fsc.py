# -*- coding: utf-8 -*-
"""
Function:
    - Train a simple ANN model for FSC prediction.
    - Randomly sample 0.1% of training and validation samples.
    - Use the full test set for evaluation.
    - Batch inference to avoid GPU OOM.
    - Compute RMSE / MAE / Pearson R.
    - Save best model and Excel results.
"""

import os
import re
import time
import math
import warnings
from typing import Tuple

import numpy as np
import pandas as pd
import rasterio
from tqdm import tqdm

import torch
import torch.nn as nn
import torch.optim as optim
from scipy.stats import pearsonr
from sklearn.metrics import mean_absolute_error

warnings.filterwarnings("ignore")

# ================================================================
# Configuration
# ================================================================
CONFIG = {
    "ROOT_DIR": r"G:\2021_snow_season",
    "TRAIN_TXT": "Training.txt",
    "VAL_TXT": "Validation.txt",
    "TEST_TXT": "Testing.txt",
    "FNAME_REGEX": r"^(\d{8})_([a-z]\d+[a-z]\d+)_(\d+)\.tif$",

    # ANN parameters
    "INPUT_DIM": 20,
    "HIDDEN_DIMS": [128, 64, 32],
    "OUTPUT_DIM": 1,
    "BATCH_SIZE": 1024,
    "LR": 1e-3,
    "EPOCHS": 200,
    "PATIENCE": 20,
    "DEVICE": "cuda" if torch.cuda.is_available() else "cpu",

    # Output dirs
    "OUT_DIR": r"G:\2021_snow_season\02_model_results",
    "BEST_MODEL_FILENAME": r"models\ann_best_model.pt",
    "RESULTS_EXCEL": r"results\ann_fsc_metrics.xlsx",

    # Sampling fraction
    "SAMPLE_FRACTION": 0.001,
    "RANDOM_STATE": 42,

    # Batch size for evaluation
    "TEST_BATCH_SIZE": 1024
}

os.makedirs(CONFIG["OUT_DIR"], exist_ok=True)
BEST_MODEL_PATH = os.path.join(CONFIG["OUT_DIR"], CONFIG["BEST_MODEL_FILENAME"])
RESULTS_EXCEL_PATH = os.path.join(CONFIG["OUT_DIR"], CONFIG["RESULTS_EXCEL"])
FNAME_PATTERN = re.compile(CONFIG["FNAME_REGEX"], re.IGNORECASE)


# ================================================================
# Utility Functions
# ================================================================
def compute_metrics(y_true, y_pred):
    """Return RMSE, MAE, Pearson R."""
    y_true = y_true.reshape(-1)
    y_pred = y_pred.reshape(-1)

    rmse = np.sqrt(np.mean((y_pred - y_true) ** 2))
    mae = mean_absolute_error(y_true, y_pred)

    # Pearson correlation coefficient
    try:
        R, _ = pearsonr(y_true, y_pred)
    except Exception:
        R = np.nan

    return rmse, mae, R


def sample_subset(X, y, fraction=0.001, random_state=42):
    """Randomly sample a subset of samples."""
    n = X.shape[0]
    n_sample = max(1, int(n * fraction))
    rng = np.random.default_rng(random_state)
    idx = rng.choice(n, n_sample, replace=False)
    return X[idx], y[idx]


def batch_predict(model, X, device, batch_size=1024):
    """Perform batched inference to avoid OOM."""
    model.eval()
    preds = []
    with torch.no_grad():
        for i in range(0, len(X), batch_size):
            batch = torch.tensor(X[i:i + batch_size], dtype=torch.float32, device=device)
            out = model(batch).cpu().numpy()
            preds.append(out)
    return np.concatenate(preds, axis=0).flatten()


# ================================================================
# Data Loading
# ================================================================
def load_split_to_xy(root_dir: str, split_folder: str, list_txt: str) -> Tuple[np.ndarray, np.ndarray]:
    """
    Load attribute images and corresponding FSC images into X, y arrays.
    """
    txt_path = (
        os.path.join(root_dir, list_txt)
        if os.path.isfile(os.path.join(root_dir, list_txt))
        else os.path.join(root_dir, split_folder, list_txt)
    )
    if not os.path.isfile(txt_path):
        raise FileNotFoundError(f"Missing list file: {txt_path}")

    X_list, y_list = [], []
    fsc_dir_split = os.path.join(root_dir, split_folder, "FSC")
    fsc_dir_root = os.path.join(root_dir, "FSC")

    with open(txt_path, "r", encoding="utf-8") as f:
        lines = [ln.strip() for ln in f if ln.strip()]

    for img_name in tqdm(lines, desc=f"Loading {split_folder}", unit="file"):
        m = FNAME_PATTERN.match(os.path.basename(img_name))
        if not m:
            continue

        date, rowcol, label = m.group(1), m.group(2), m.group(3)

        # Determine attribute file path
        if os.path.isabs(img_name):
            attr_path = img_name
        else:
            p1 = os.path.join(root_dir, split_folder, img_name)
            p2 = os.path.join(root_dir, img_name)
            attr_path = p1 if os.path.isfile(p1) else (p2 if os.path.isfile(p2) else None)
        if attr_path is None:
            continue

        # FSC image path
        fsc_name = f"{date}_{rowcol}_{label}_FSC.tif"
        f1 = os.path.join(fsc_dir_split, fsc_name)
        f2 = os.path.join(fsc_dir_root, fsc_name)
        fsc_path = f1 if os.path.isfile(f1) else (f2 if os.path.isfile(f2) else None)
        if fsc_path is None:
            continue

        # Read data
        try:
            with rasterio.open(attr_path) as src:
                attr_arr = src.read().astype(np.float32)

            with rasterio.open(fsc_path) as src_fsc:
                fsc_arr = src_fsc.read(1).astype(np.float32) * 0.01
        except:
            continue

        # Validate shapes
        if attr_arr.shape[0] != 20 or attr_arr.shape[1:] != fsc_arr.shape:
            continue

        X_list.append(attr_arr.reshape(20, -1).T)
        y_list.append(fsc_arr.reshape(-1))

    if len(X_list) == 0:
        return np.zeros((0, 20), dtype=np.float32), np.zeros((0,), dtype=np.float32)

    X = np.concatenate(X_list, axis=0)
    y = np.concatenate(y_list, axis=0)
    return X, y


# ================================================================
# ANN Model Definition
# ================================================================
class ANNRegressor(nn.Module):
    """Simple feed-forward ANN regressor."""
    def __init__(self, input_dim, hidden_dims, output_dim):
        super().__init__()
        layers = []
        dims = [input_dim] + hidden_dims

        for in_dim, out_dim in zip(dims[:-1], dims[1:]):
            layers.append(nn.Linear(in_dim, out_dim))
            layers.append(nn.ReLU())

        layers.append(nn.Linear(dims[-1], output_dim))
        self.network = nn.Sequential(*layers)

    def forward(self, x):
        return self.network(x)


# ================================================================
# Main Workflow
# ================================================================
def main():
    start_time = time.time()
    print("=== ANN for FSC (sampled, optimized, cleaned) ===")

    root = CONFIG["ROOT_DIR"]
    frac = CONFIG["SAMPLE_FRACTION"]
    device = CONFIG["DEVICE"]

    # ---------------- Load Data ----------------
    print("\n[1] Loading datasets...")
    X_train_raw, y_train_raw = load_split_to_xy(root, "Training", CONFIG["TRAIN_TXT"])
    X_val_raw, y_val_raw = load_split_to_xy(root, "Validation", CONFIG["VAL_TXT"])
    X_test, y_test = load_split_to_xy(root, "Testing", CONFIG["TEST_TXT"])

    print(f"Raw samples: Train={len(y_train_raw)}, Val={len(y_val_raw)}, Test={len(y_test)}")

    # Sampling
    X_train, y_train = sample_subset(X_train_raw, y_train_raw, frac, CONFIG["RANDOM_STATE"])
    X_val, y_val = sample_subset(X_val_raw, y_val_raw, frac, CONFIG["RANDOM_STATE"])
    print(f"Sampled: Train={len(y_train)}, Val={len(y_val)}")

    # Convert to Tensor
    X_train_t = torch.tensor(X_train, dtype=torch.float32, device=device)
    y_train_t = torch.tensor(y_train.reshape(-1, 1), dtype=torch.float32, device=device)
    X_val_t = torch.tensor(X_val, dtype=torch.float32, device=device)
    y_val_t = torch.tensor(y_val.reshape(-1, 1), dtype=torch.float32, device=device)

    # ---------------- Model Setup ----------------
    model = ANNRegressor(CONFIG["INPUT_DIM"], CONFIG["HIDDEN_DIMS"], CONFIG["OUTPUT_DIM"]).to(device)
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=CONFIG["LR"])

    best_val_rmse = float("inf")
    patience_counter = 0

    # ---------------- Training ----------------
    print("\n[2] Training ANN model...")
    for epoch in range(1, CONFIG["EPOCHS"] + 1):
        model.train()
        epoch_start = time.time()

        perm = torch.randperm(len(X_train_t))
        total_loss = 0.0

        for i in range(0, len(perm), CONFIG["BATCH_SIZE"]):
            idx = perm[i:i + CONFIG["BATCH_SIZE"]]
            batch_x, batch_y = X_train_t[idx], y_train_t[idx]

            optimizer.zero_grad()
            pred = model(batch_x)
            loss = criterion(pred, batch_y)
            loss.backward()
            optimizer.step()

            total_loss += loss.item() * len(batch_x)

        # Validation
        model.eval()
        with torch.no_grad():
            val_pred = model(X_val_t).cpu().numpy().flatten()
            val_rmse, val_mae, val_R = compute_metrics(y_val, val_pred)

        print(f"Epoch {epoch:03d} | RMSE={val_rmse:.4f}, MAE={val_mae:.4f}, R={val_R:.4f}, time={time.time()-epoch_start:.1f}s")

        # Save best model
        if val_rmse < best_val_rmse:
            best_val_rmse = val_rmse
            patience_counter = 0
            os.makedirs(os.path.dirname(BEST_MODEL_PATH), exist_ok=True)
            torch.save(model.state_dict(), BEST_MODEL_PATH)
        else:
            patience_counter += 1
            if patience_counter >= CONFIG["PATIENCE"]:
                print("Early stopping triggered.")
                break

    # ---------------- Evaluation ----------------
    print("\n[3] Evaluating best model on full datasets...")
    model.load_state_dict(torch.load(BEST_MODEL_PATH, map_location=device))

    results = {}
    for name, (X, y) in zip(
            ["Train", "Val", "Test"],
            [(X_train_raw, y_train_raw), (X_val_raw, y_val_raw), (X_test, y_test)]
    ):
        y_pred = batch_predict(model, X, device, CONFIG["TEST_BATCH_SIZE"])
        rmse, mae, R = compute_metrics(y, y_pred)
        results[name] = {"RMSE": rmse, "MAE": mae, "R": R}
        print(f"{name} -> RMSE={rmse:.4f}, MAE={mae:.4f}, R={R:.4f}")

    # Save Excel
    df = pd.DataFrame(results).T.round(4)
    os.makedirs(os.path.dirname(RESULTS_EXCEL_PATH), exist_ok=True)
    df.to_excel(RESULTS_EXCEL_PATH)

    print(f"\nResults saved to: {RESULTS_EXCEL_PATH}")
    print(f"Total time: {(time.time() - start_time) / 60:.2f} minutes")


if __name__ == "__main__":
    main()
