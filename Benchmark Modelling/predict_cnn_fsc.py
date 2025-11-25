#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
predict_cnn_fsc.py

Description:
    Use a trained CNN model to predict FSC values from 20-band attribute images
    (GeoTIFF format, 128×128 spatial size).

    Input:
        - Multi-band attribute GeoTIFF (20 bands)

    Output:
        - Single-band GeoTIFF containing predicted FSC values (0–100 range)
        - Output filename format: *_FSC_cnn.tif
"""

import os
import re
import torch
import torch.nn as nn
import numpy as np
import rasterio
from tqdm import tqdm


# ============================================================
# Configuration
# ============================================================
CONFIG = {
    "INPUT_DIR": r"G:\2021Season\slice",
    "OUTPUT_DIR": r"G:\2021Season\model_results\prediction\cnn",
    "MODEL_PATH": r"G:\2021Season\model_results\cnn_best_model.pth",
    "DEVICE": "cuda" if torch.cuda.is_available() else "cpu"
}


# ============================================================
# CNN Model Definition (must match the trained version exactly)
# ============================================================
class FSC_CNN(nn.Module):
    """Convolutional neural network architecture used for FSC prediction."""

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
            nn.ReLU(inplace=True),
        )

        self.regressor = nn.Conv2d(32, 1, kernel_size=1)

    def forward(self, x):
        x = self.encoder(x)
        x = self.regressor(x)
        return x


# ============================================================
# FSC Prediction Function
# ============================================================
def predict_fsc():
    """
    Perform FSC prediction on all GeoTIFF files inside the input directory.

    The predicted FSC values are clipped to [0, 1], then scaled to 0–100.
    Output GeoTIFF retains spatial reference from the input.
    """
    device = CONFIG["DEVICE"]
    input_dir = CONFIG["INPUT_DIR"]
    output_dir = CONFIG["OUTPUT_DIR"]
    model_path = CONFIG["MODEL_PATH"]

    os.makedirs(output_dir, exist_ok=True)

    # ---------------- Load Model ----------------
    print(f"Loading trained CNN model: {model_path}")
    model = FSC_CNN().to(device)

    try:
        state_dict = torch.load(model_path, map_location=device, weights_only=True)
        model.load_state_dict(state_dict)
    except Exception as e:
        print(f"[ERROR] Failed to load model: {e}")
        return

    model.eval()
    print("Model loaded successfully.\n")

    # ---------------- Collect Input Files ----------------
    tif_files = [
        f for f in os.listdir(input_dir)
        if f.lower().endswith(".tif")
    ]

    if not tif_files:
        print("No .tif files found in the input directory.")
        return

    # ---------------- Process Each File ----------------
    for fname in tqdm(tif_files, desc="Predicting FSC", ncols=100):
        input_path = os.path.join(input_dir, fname)
        output_name = re.sub(r"\.tif$", "_FSC_cnn.tif", fname)
        output_path = os.path.join(output_dir, output_name)

        # ---- Read the input GeoTIFF ----
        try:
            with rasterio.open(input_path) as src:
                img = src.read().astype(np.float32)  # (20, H, W)
                profile = src.profile
        except Exception as e:
            print(f"[ERROR] Failed to read {fname}: {e}")
            continue

        # ---- Model inference ----
        img_tensor = torch.tensor(img, dtype=torch.float32).unsqueeze(0).to(device)

        with torch.no_grad():
            pred = model(img_tensor)
            pred = pred.squeeze(0).squeeze(0).cpu().numpy()  # (H, W)

        # ---- Clip and scale to 0–100 ----
        pred = np.clip(pred, 0.0, 1.0) * 100.0

        # ---- Save output GeoTIFF ----
        profile.update({
            "count": 1,
            "dtype": "float32"
        })

        try:
            with rasterio.open(output_path, "w", **profile) as dst:
                dst.write(pred.astype(np.float32), 1)
        except Exception as e:
            print(f"[ERROR] Failed to write output for {fname}: {e}")

    print(f"\nAll FSC predictions completed.\nResults saved to: {output_dir}")


# ============================================================
# Main Entry
# ============================================================
if __name__ == "__main__":
    predict_fsc()
