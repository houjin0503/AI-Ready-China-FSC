#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
UNet-based FSC prediction model.
Input  : 20-band normalized attribute image (128×128)
Output : 1-band FSC map (128×128)

Key features:
    - Training with validation monitoring
    - Early Stopping
    - Save best model (state_dict)
    - Evaluation on train/val/test datasets
    - Metrics: RMSE, MAE, Pearson Correlation (R)

"""

import os
import re
import time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import rasterio
from sklearn.metrics import mean_absolute_error
from scipy.stats import pearsonr


# =============================================================
# Configuration
# =============================================================
CONFIG = {
    "ROOT_DIR": r"G:\2021_snow_season",
    "BATCH_SIZE": 32,
    "EPOCHS": 200,
    "LEARNING_RATE": 1e-3,
    "PATIENCE": 20,
    "DEVICE": "cuda" if torch.cuda.is_available() else "cpu",
    "NUM_WORKERS": 2,
    "MODEL_SAVE_PATH": r"G:\2021_snow_season\02_model_results\models\unet_best_model.pth",
    "RESULT_EXCEL": r"G:\2021_snow_season\02_model_results\results\unet_fsc_results.xlsx"
}

os.makedirs(os.path.dirname(CONFIG["MODEL_SAVE_PATH"]), exist_ok=True)
os.makedirs(os.path.dirname(CONFIG["RESULT_EXCEL"]), exist_ok=True)


# =============================================================
# Dataset
# =============================================================
class FSCDataset(Dataset):
    """
    FSC dataset with paired attribute image (20-band) and FSC label.
    """

    def __init__(self, root_dir, txt_file):
        self.root_dir = root_dir
        self.txt_file = txt_file

        folder_name = os.path.splitext(os.path.basename(txt_file))[0]
        self.img_dir = os.path.join(root_dir, folder_name)
        self.fsc_dir = os.path.join(root_dir, "FSC")

        with open(txt_file, "r", encoding="utf-8") as f:
            self.img_list = [line.strip() for line in f if line.strip()]

    def __len__(self):
        return len(self.img_list)

    def _parse_filename(self, name):
        """
        Parse filename using regex.
        Expected format: YYYYMMDD_rowcol_label.tif
        """
        match = re.match(r"^(\d{8})_([a-z]\d+[a-z]\d+)_(\d+)\.tif$", name)
        return match.groups() if match else (None, None, None)

    def __getitem__(self, idx):
        img_name = self.img_list[idx]
        date, rowcol, label = self._parse_filename(img_name)

        img_path = os.path.join(self.img_dir, img_name)

        if date and rowcol and label:
            fsc_name = f"{date}_{rowcol}_{label}_FSC.tif"
        else:
            base = os.path.splitext(img_name)[0]
            fsc_name = f"{base}_FSC.tif"

        fsc_path = os.path.join(self.fsc_dir, fsc_name)

        # Read attribute image (20 bands)
        with rasterio.open(img_path) as src:
            img = src.read().astype(np.float32)

        # Read FSC label (scaled to 0–1)
        with rasterio.open(fsc_path) as src:
            label_data = src.read(1).astype(np.float32) * 0.01

        img_tensor = torch.tensor(img, dtype=torch.float32)
        label_tensor = torch.tensor(label_data, dtype=torch.float32).unsqueeze(0)

        return img_tensor, label_tensor


# =============================================================
# UNet Model
# =============================================================
class DoubleConv(nn.Module):
    """Conv → BN → ReLU → Conv → BN → ReLU"""

    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),

            nn.Conv2d(out_channels, out_channels, 3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.net(x)


class UNet(nn.Module):
    """Standard UNet contraction–expansion architecture."""

    def __init__(self, in_channels=20, out_channels=1):
        super().__init__()

        self.down1 = DoubleConv(in_channels, 32)
        self.down2 = DoubleConv(32, 64)
        self.down3 = DoubleConv(64, 128)
        self.bottleneck = DoubleConv(128, 256)

        self.up3 = nn.ConvTranspose2d(256, 128, 2, stride=2)
        self.conv3 = DoubleConv(256, 128)

        self.up2 = nn.ConvTranspose2d(128, 64, 2, stride=2)
        self.conv2 = DoubleConv(128, 64)

        self.up1 = nn.ConvTranspose2d(64, 32, 2, stride=2)
        self.conv1 = DoubleConv(64, 32)

        self.final = nn.Conv2d(32, out_channels, 1)
        self.pool = nn.MaxPool2d(2)

    def forward(self, x):
        c1 = self.down1(x)
        p1 = self.pool(c1)

        c2 = self.down2(p1)
        p2 = self.pool(c2)

        c3 = self.down3(p2)
        p3 = self.pool(c3)

        bn = self.bottleneck(p3)

        u3 = self.up3(bn)
        u3 = torch.cat([u3, c3], dim=1)
        c5 = self.conv3(u3)

        u2 = self.up2(c5)
        u2 = torch.cat([u2, c2], dim=1)
        c6 = self.conv2(u2)

        u1 = self.up1(c6)
        u1 = torch.cat([u1, c1], dim=1)
        c7 = self.conv1(u1)

        return self.final(c7)


# =============================================================
# Metrics
# =============================================================
def compute_metrics(y_true, y_pred):
    y_true = y_true.reshape(-1)
    y_pred = y_pred.reshape(-1)

    rmse = np.sqrt(np.mean((y_pred - y_true) ** 2))
    mae = mean_absolute_error(y_true, y_pred)

    try:
        r, _ = pearsonr(y_true, y_pred)
    except Exception:
        r = np.nan

    return rmse, mae, r


# =============================================================
# Training & Validation
# =============================================================
def train_and_validate():
    device = CONFIG["DEVICE"]
    print(f"\nProgram started at: {time.strftime('%Y-%m-%d %H:%M:%S')} (Device: {device})\n")

    # Load datasets
    train_ds = FSCDataset(CONFIG["ROOT_DIR"], os.path.join(CONFIG["ROOT_DIR"], "Training.txt"))
    val_ds = FSCDataset(CONFIG["ROOT_DIR"], os.path.join(CONFIG["ROOT_DIR"], "Validation.txt"))
    test_ds = FSCDataset(CONFIG["ROOT_DIR"], os.path.join(CONFIG["ROOT_DIR"], "Testing.txt"))

    train_loader = DataLoader(train_ds, batch_size=CONFIG["BATCH_SIZE"], shuffle=True,
                              num_workers=CONFIG["NUM_WORKERS"])
    val_loader = DataLoader(val_ds, batch_size=CONFIG["BATCH_SIZE"], shuffle=False,
                            num_workers=CONFIG["NUM_WORKERS"])
    test_loader = DataLoader(test_ds, batch_size=CONFIG["BATCH_SIZE"], shuffle=False,
                             num_workers=CONFIG["NUM_WORKERS"])

    # Model
    model = UNet(in_channels=20, out_channels=1).to(device)
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=CONFIG["LEARNING_RATE"])

    best_val_rmse = float("inf")
    patience_counter = 0

    # -------------------- Training Loop --------------------
    for epoch in range(1, CONFIG["EPOCHS"] + 1):
        epoch_start = time.time()

        model.train()
        train_loss = 0.0

        for imgs, labels in train_loader:
            imgs, labels = imgs.to(device), labels.to(device)

            optimizer.zero_grad()
            preds = model(imgs)
            loss = criterion(preds, labels)
            loss.backward()
            optimizer.step()

            train_loss += loss.item()

        avg_train_loss = train_loss / max(1, len(train_loader))

        # ---------------- Validation ----------------
        model.eval()
        true_list, pred_list = [], []

        with torch.no_grad():
            for imgs, labels in val_loader:
                imgs, labels = imgs.to(device), labels.to(device)
                preds = model(imgs)

                true_list.append(labels.cpu().numpy())
                pred_list.append(preds.cpu().numpy())

        if true_list:
            y_true = np.concatenate(true_list, axis=0)
            y_pred = np.concatenate(pred_list, axis=0)
            rmse, mae, r = compute_metrics(y_true, y_pred)
        else:
            rmse = mae = r = np.nan

        print(
            f"Epoch {epoch:03d} | TrainLoss={avg_train_loss:.6f} "
            f"| RMSE={rmse:.3f} | MAE={mae:.3f} | R={r:.3f} "
            f"| Time={time.time() - epoch_start:.1f}s"
        )

        # Save best model
        if not np.isnan(rmse) and rmse < best_val_rmse:
            best_val_rmse = rmse
            torch.save(model.state_dict(), CONFIG["MODEL_SAVE_PATH"])
            print(f"  -> Best model updated (RMSE={rmse:.4f})")
            patience_counter = 0
        else:
            patience_counter += 1
            print(f"  -> No improvement ({patience_counter}/{CONFIG['PATIENCE']})")

        # Early stopping
        if patience_counter >= CONFIG["PATIENCE"]:
            print("\nEarly stopping activated.")
            break

    # =============================================================
    # Evaluation on train/val/test
    # =============================================================
    print("\nLoading best model...")
    model.load_state_dict(torch.load(CONFIG["MODEL_SAVE_PATH"], map_location=device))

    model.eval()
    results = {}

    for name, loader in zip(["Train", "Val", "Test"],
                            [train_loader, val_loader, test_loader]):

        true_all, pred_all = [], []

        with torch.no_grad():
            for imgs, labels in loader:
                imgs, labels = imgs.to(device), labels.to(device)
                preds = model(imgs)

                true_all.append(labels.cpu().numpy())
                pred_all.append(preds.cpu().numpy())

        if true_all:
            y_true = np.concatenate(true_all, axis=0)
            y_pred = np.concatenate(pred_all, axis=0)
            rmse, mae, r = compute_metrics(y_true, y_pred)
        else:
            rmse = mae = r = np.nan

        results[name] = {"RMSE": rmse, "MAE": mae, "R": r}
        print(f"{name} set -> RMSE={rmse:.3f}, MAE={mae:.3f}, R={r:.3f}")

    df = pd.DataFrame(results).T
    df.to_excel(CONFIG["RESULT_EXCEL"], float_format="%.4f")

    print(f"\nResults saved to: {CONFIG['RESULT_EXCEL']}")
    print(f"Finished at {time.strftime('%Y-%m-%d %H:%M:%S')}")


# =============================================================
# Entry
# =============================================================
if __name__ == "__main__":
    train_and_validate()
