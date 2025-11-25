#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
FSC prediction using a 3-layer convolutional neural network (CNN).

Features:
    - Input: 20-band normalized feature patches (128×128)
    - Output: 1-band FSC label (128×128)
    - Early stopping with patience
    - Epoch time logging
    - Evaluation on train/val/test with RMSE, MAE, Pearson R

"""

import os
import re
import time
import torch
import torch.nn as nn
import numpy as np
import pandas as pd
import rasterio
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import mean_absolute_error
from scipy.stats import pearsonr

# ============================================================
# Configuration
# ============================================================

CONFIG = {
    "ROOT_DIR": r"G:\2021_snow_season",
    "BATCH_SIZE": 32,
    "EPOCHS": 200,
    "LEARNING_RATE": 1e-3,
    "PATIENCE": 20,
    "NUM_WORKERS": 2,
    "DEVICE": "cuda" if torch.cuda.is_available() else "cpu",
    "MODEL_SAVE_PATH": r"G:\2021_snow_season\02_model_results\models\cnn_best_model.pth"
}


# ============================================================
# Dataset
# ============================================================

class FSCDataset(Dataset):
    """Paired dataset of multi-band feature tiles and FSC labels."""

    def __init__(self, root_dir, txt_file):
        self.root_dir = root_dir
        self.txt_file = txt_file
        self.feature_dir = os.path.join(root_dir, os.path.splitext(os.path.basename(txt_file))[0])
        self.fsc_dir = os.path.join(root_dir, "FSC")

        # Load file list
        with open(txt_file, "r", encoding="utf-8") as f:
            self.file_list = [line.strip() for line in f if line.strip()]

    def __len__(self):
        return len(self.file_list)

    def __getitem__(self, idx):
        filename = self.file_list[idx]

        match = re.match(r"^(\d{8})_([a-z]\d+[a-z]\d+)_(\d+)\.tif$", filename)
        if match is None:
            raise ValueError(f"Invalid filename pattern: {filename}")

        date, rowcol, label = match.groups()

        feature_path = os.path.join(self.feature_dir, filename)
        fsc_path = os.path.join(self.fsc_dir, f"{date}_{rowcol}_{label}_FSC.tif")

        # Read 20-band feature image
        with rasterio.open(feature_path) as src:
            img = src.read().astype(np.float32)

        # Read FSC label (scaled to 0–1)
        with rasterio.open(fsc_path) as src:
            fsc = src.read(1).astype(np.float32) * 0.01

        img_tensor = torch.tensor(img, dtype=torch.float32)
        fsc_tensor = torch.tensor(fsc, dtype=torch.float32).unsqueeze(0)

        return img_tensor, fsc_tensor


# ============================================================
# Model Definition
# ============================================================

class FSC_CNN(nn.Module):
    """3-layer fully convolutional regression network."""

    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(20, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),

            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),

            nn.Conv2d(64, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True)
        )
        self.regressor = nn.Conv2d(32, 1, kernel_size=1)

    def forward(self, x):
        x = self.encoder(x)
        x = self.regressor(x)
        return x


# ============================================================
# Metrics
# ============================================================

def compute_metrics(y_true, y_pred):
    """Compute RMSE, MAE, and Pearson correlation coefficient (R)."""
    y_true = y_true.reshape(-1)
    y_pred = y_pred.reshape(-1)

    rmse = np.sqrt(np.mean((y_pred - y_true) ** 2))
    mae = mean_absolute_error(y_true, y_pred)

    try:
        r, _ = pearsonr(y_true, y_pred)
    except Exception:
        r = np.nan

    return rmse, mae, r


# ============================================================
# Training & Validation
# ============================================================

def train_and_validate():
    start_time = time.time()
    print(f"\nProgram started: {time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(start_time))}")

    device = CONFIG["DEVICE"]

    # Load datasets
    train_ds = FSCDataset(CONFIG["ROOT_DIR"], os.path.join(CONFIG["ROOT_DIR"], "Training.txt"))
    val_ds = FSCDataset(CONFIG["ROOT_DIR"], os.path.join(CONFIG["ROOT_DIR"], "Validation.txt"))
    test_ds = FSCDataset(CONFIG["ROOT_DIR"], os.path.join(CONFIG["ROOT_DIR"], "Testing.txt"))

    train_loader = DataLoader(train_ds, batch_size=CONFIG["BATCH_SIZE"], shuffle=True, num_workers=CONFIG["NUM_WORKERS"])
    val_loader = DataLoader(val_ds, batch_size=CONFIG["BATCH_SIZE"], shuffle=False, num_workers=CONFIG["NUM_WORKERS"])
    test_loader = DataLoader(test_ds, batch_size=CONFIG["BATCH_SIZE"], shuffle=False, num_workers=CONFIG["NUM_WORKERS"])

    # Model, optimizer, loss
    model = FSC_CNN().to(device)
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=CONFIG["LEARNING_RATE"])

    best_val_rmse = float("inf")
    patience_counter = 0

    print(f"\nStart training for {CONFIG['EPOCHS']} epochs...\n")

    # ====================================================
    # Epoch Loop
    # ====================================================
    for epoch in range(1, CONFIG["EPOCHS"] + 1):
        epoch_start = time.time()

        # ------------------- Training -------------------
        model.train()
        train_loss_sum = 0.0

        for imgs, labels in train_loader:
            imgs, labels = imgs.to(device), labels.to(device)
            optimizer.zero_grad()

            preds = model(imgs)
            loss = criterion(preds, labels)
            loss.backward()
            optimizer.step()

            train_loss_sum += loss.item()

        train_loss = train_loss_sum / len(train_loader)

        # ------------------- Validation -------------------
        model.eval()
        val_pred_list, val_true_list = [], []

        with torch.no_grad():
            for imgs, labels in val_loader:
                imgs, labels = imgs.to(device), labels.to(device)
                preds = model(imgs)
                val_true_list.append(labels.cpu().numpy())
                val_pred_list.append(preds.cpu().numpy())

        val_true = np.concatenate(val_true_list, axis=0)
        val_pred = np.concatenate(val_pred_list, axis=0)

        rmse, mae, r = compute_metrics(val_true, val_pred)

        epoch_time = time.time() - epoch_start
        print(
            f"Epoch {epoch:03d} | TrainLoss={train_loss:.4f} | "
            f"Val RMSE={rmse:.3f}, MAE={mae:.3f}, R={r:.3f} | "
            f"Time={epoch_time:.1f}s"
        )

        # ------------------- Early Stopping -------------------
        if rmse < best_val_rmse:
            best_val_rmse = rmse
            torch.save(model.state_dict(), CONFIG["MODEL_SAVE_PATH"])
            print(f"  Best model updated (Val RMSE={rmse:.3f})")
            patience_counter = 0
        else:
            patience_counter += 1
            print(f"  No improvement ({patience_counter}/{CONFIG['PATIENCE']})")

        if patience_counter >= CONFIG["PATIENCE"]:
            print("\nEarly stopping triggered.")
            break

    # ============================================================
    # Evaluation on Train / Val / Test
    # ============================================================

    print("\nEvaluating best model on full datasets...")
    model.load_state_dict(torch.load(CONFIG["MODEL_SAVE_PATH"], map_location=device))
    model.eval()

    results = {}
    loaders = {"Train": train_loader, "Val": val_loader, "Test": test_loader}

    for name, loader in loaders.items():
        true_all, pred_all = [], []

        with torch.no_grad():
            for imgs, labels in loader:
                imgs, labels = imgs.to(device), labels.to(device)
                preds = model(imgs)
                true_all.append(labels.cpu().numpy())
                pred_all.append(preds.cpu().numpy())

        y_true = np.concatenate(true_all, axis=0)
        y_pred = np.concatenate(pred_all, axis=0)

        rmse, mae, r = compute_metrics(y_true, y_pred)
        results[name] = {"RMSE": rmse, "MAE": mae, "R": r}

        print(f"{name} -> RMSE: {rmse:.3f}, MAE: {mae:.3f}, R: {r:.3f}")

    # Save results
    result_df = pd.DataFrame(results).T
    out_path = os.path.join(CONFIG["ROOT_DIR"], r"02_model_results\results\cnn_fsc_results.xlsx")
    result_df.to_excel(out_path, float_format="%.3f")
    print(f"\nResults saved to: {out_path}")

    end_time = time.time()
    print(f"\nProgram ended: {time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(end_time))}")
    print(f"Total time: {(end_time - start_time) / 60:.2f} minutes")


# ============================================================
# Main Entry
# ============================================================

if __name__ == "__main__":
    train_and_validate()
