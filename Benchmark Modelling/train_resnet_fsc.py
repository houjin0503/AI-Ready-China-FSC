#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Includes dataset loader, model definition, training/validation/testing pipeline,
and performance evaluation with RMSE/MAE/Pearson-R.
All comments and strings are written in English only.
"""

import os
import re
import time
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import pandas as pd
import rasterio
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import mean_absolute_error


# ============================================================
# Configuration
# ============================================================

CONFIG = {
    "ROOT_DIR": r"G:\2021SnowSeason",
    "BATCH_SIZE": 16,
    "EPOCHS": 200,
    "LEARNING_RATE": 1e-3,
    "PATIENCE": 20,
    "DEVICE": "cuda" if torch.cuda.is_available() else "cpu",
    "NUM_WORKERS": 2,
    "MODEL_SAVE_PATH": r"G:\2021SnowSeason\model\resnet18_best_model.pth",
    "RESULT_EXCEL": r"G:\2021SnowSeason\results\resnet18_fsc_results.xlsx"
}

os.makedirs(os.path.dirname(CONFIG["MODEL_SAVE_PATH"]), exist_ok=True)
os.makedirs(os.path.dirname(CONFIG["RESULT_EXCEL"]), exist_ok=True)


# ============================================================
# Dataset
# ============================================================

class FSCDataset(Dataset):
    """
    FSC dataset loader.
    Reads multi-band attribute images and corresponding FSC label images.

    Naming Rule:
        YYYYMMDD_rowcol_label.tif
        FSC file: YYYYMMDD_rowcol_label_FSC.tif
    """

    def __init__(self, root_dir, txt_file):
        self.root_dir = root_dir
        self.txt_file = txt_file

        sub_dir = os.path.splitext(os.path.basename(txt_file))[0]
        self.img_dir = os.path.join(root_dir, sub_dir)
        self.fsc_dir = os.path.join(root_dir, "FSC")

        with open(txt_file, "r", encoding="utf-8") as f:
            self.img_list = [line.strip() for line in f if line.strip()]

    def __len__(self):
        return len(self.img_list)

    def __getitem__(self, idx):
        img_name = self.img_list[idx]

        # parse name
        match = re.match(r"^(\d{8})_([a-z]\d+[a-z]\d+)_(\d+)\.tif$", img_name)
        if match:
            date, rowcol, label = match.groups()
            fsc_name = f"{date}_{rowcol}_{label}_FSC.tif"
        else:
            base = os.path.splitext(img_name)[0]
            fsc_name = f"{base}_FSC.tif"

        img_path = os.path.join(self.img_dir, img_name)
        fsc_path = os.path.join(self.fsc_dir, fsc_name)

        # read attribute image
        with rasterio.open(img_path) as src:
            img = src.read().astype(np.float32)

        # read FSC image
        with rasterio.open(fsc_path) as src:
            label_data = src.read(1).astype(np.float32) * 0.01

        return (
            torch.tensor(img, dtype=torch.float32),
            torch.tensor(label_data, dtype=torch.float32).unsqueeze(0)
        )


# ============================================================
# ResNet18 Basic Residual Block
# ============================================================

class BasicBlock(nn.Module):
    """ResNet basic residual block."""

    expansion = 1

    def __init__(self, in_ch, out_ch, stride=1):
        super().__init__()

        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_ch)

        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_ch)

        self.downsample = None
        if stride != 1 or in_ch != out_ch:
            self.downsample = nn.Sequential(
                nn.Conv2d(in_ch, out_ch, 1, stride=stride, bias=False),
                nn.BatchNorm2d(out_ch)
            )

    def forward(self, x):
        identity = x

        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))

        if self.downsample is not None:
            identity = self.downsample(x)

        out += identity
        return F.relu(out)


# ============================================================
# ResNet Encoder + Lightweight Decoder
# ============================================================

class ResNetFSC(nn.Module):
    """ResNet encoder + deconvolution decoder for FSC prediction."""

    def __init__(self, in_channels=20, out_channels=1):
        super().__init__()

        # Encoder
        self.conv1 = nn.Conv2d(in_channels, 64, 7, stride=2, padding=3, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(3, stride=2, padding=1)

        self.layer1 = self._make_layer(64, 64, 2, stride=1)
        self.layer2 = self._make_layer(64, 128, 2, stride=2)
        self.layer3 = self._make_layer(128, 256, 2, stride=2)
        self.layer4 = self._make_layer(256, 512, 2, stride=2)

        # Decoder
        self.up1 = self._up_block(512, 256)
        self.up2 = self._up_block(256, 128)
        self.up3 = self._up_block(128, 64)
        self.up4 = self._up_block(64, 32)

        self.final_conv = nn.Conv2d(32, out_channels, 1)

    def _make_layer(self, in_ch, out_ch, blocks, stride):
        layers = [BasicBlock(in_ch, out_ch, stride)]
        for _ in range(1, blocks):
            layers.append(BasicBlock(out_ch, out_ch))
        return nn.Sequential(*layers)

    def _up_block(self, in_ch, out_ch):
        return nn.Sequential(
            nn.ConvTranspose2d(in_ch, out_ch, 2, stride=2),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        # Encoder
        x0 = self.relu(self.bn1(self.conv1(x)))
        x1 = self.maxpool(x0)
        x2 = self.layer1(x1)
        x3 = self.layer2(x2)
        x4 = self.layer3(x3)
        x5 = self.layer4(x4)

        # Decoder (skip connections)
        d1 = self.up1(x5)
        d2 = self.up2(d1 + x4)
        d3 = self.up3(d2 + x3)
        d4 = self.up4(d3 + x2)

        out = self.final_conv(d4)

        # upscale to 128×128
        out = F.interpolate(out, size=(128, 128), mode="bilinear", align_corners=False)
        return torch.sigmoid(out)


# ============================================================
# Metrics
# ============================================================

def compute_metrics(y_true, y_pred):
    """Compute RMSE, MAE and Pearson correlation."""
    y_true = y_true.reshape(-1)
    y_pred = y_pred.reshape(-1)

    rmse = np.sqrt(np.mean((y_pred - y_true) ** 2))
    mae = mean_absolute_error(y_true, y_pred)

    try:
        corr = np.corrcoef(y_true, y_pred)[0, 1]
    except Exception:
        corr = float("nan")

    return rmse, mae, corr


# ============================================================
# Training and Evaluation Pipeline
# ============================================================

def evaluate_model(model, loader, device):
    """Evaluate model over a dataloader."""
    y_true_all, y_pred_all = [], []

    model.eval()
    with torch.no_grad():
        for imgs, labels in loader:
            imgs = imgs.to(device)
            labels = labels.to(device)

            preds = model(imgs)

            y_true_all.append(labels.cpu().numpy())
            y_pred_all.append(preds.cpu().numpy())

    y_true = np.concatenate(y_true_all, axis=0)
    y_pred = np.concatenate(y_pred_all, axis=0)

    return compute_metrics(y_true, y_pred)


def train_and_validate():
    """Main training/validation/testing workflow."""

    start_time = time.time()
    device = CONFIG["DEVICE"]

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
    model = ResNetFSC().to(device)
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=CONFIG["LEARNING_RATE"])

    best_val_rmse = float("inf")
    no_improve = 0

    print("\nTraining started...\n")

    # --------------------------- Training Loop ---------------------------
    for epoch in range(1, CONFIG["EPOCHS"] + 1):
        t0 = time.time()
        model.train()
        total_loss = 0

        for imgs, labels in train_loader:
            imgs = imgs.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()
            preds = model(imgs)
            loss = criterion(preds, labels)
            loss.backward()
            optimizer.step()

            total_loss += loss.item()

        avg_loss = total_loss / len(train_loader)

        # Validation
        rmse, mae, corr = evaluate_model(model, val_loader, device)

        print(
            f"Epoch {epoch:03d} | "
            f"TrainLoss={avg_loss:.6f} | "
            f"RMSE={rmse:.2f}, MAE={mae:.2f}, R={corr:.2f} | "
            f"Time={time.time() - t0:.1f}s"
        )

        # Early stopping check
        if rmse < best_val_rmse:
            best_val_rmse = rmse
            no_improve = 0
            torch.save(model.state_dict(), CONFIG["MODEL_SAVE_PATH"])
            print(f"  ✔ Model improved (RMSE={rmse:.4f})")
        else:
            no_improve += 1
            print(f"  ✘ No improvement ({no_improve}/{CONFIG['PATIENCE']})")

        if no_improve >= CONFIG["PATIENCE"]:
            print("\nEarly stopping triggered.")
            break

    # --------------------------- Testing ---------------------------
    print("\nTesting best model...")
    model.load_state_dict(torch.load(CONFIG["MODEL_SAVE_PATH"], map_location=device, weights_only=True))

    results = {}
    for name, loader in zip(
        ["Train", "Val", "Test"],
        [train_loader, val_loader, test_loader]
    ):
        rmse, mae, corr = evaluate_model(model, loader, device)
        results[name] = {"RMSE": rmse, "MAE": mae, "R": corr}
        print(f"{name}: RMSE={rmse:.2f}, MAE={mae:.2f}, R={corr:.2f}")

    pd.DataFrame(results).T.to_excel(CONFIG["RESULT_EXCEL"], float_format="%.2f")
    print(f"\nResults saved to {CONFIG['RESULT_EXCEL']}")
    print(f"Total time: {(time.time() - start_time) / 60:.2f} min")


# ============================================================
# Main
# ============================================================

if __name__ == "__main__":
    train_and_validate()
