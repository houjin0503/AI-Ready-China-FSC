#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Inputs:
    - Multi-band attribute slices (20 bands, 128×128).

Outputs:
    - FSC prediction GeoTIFF (1 band, 128×128, scaled 0–100)
    - Output filename: <original_name>_FSC_resnet.tif
"""

import os
import re
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import rasterio
from tqdm import tqdm

# ============================================================
# Configuration
# ============================================================

CONFIG = {
    "MODEL_PATH": r"G:\2021_snow_season\model\resnet_best_model.pth",
    "INPUT_DIR":  r"G:\2021_snow_season\slice",
    "OUTPUT_DIR": r"G:\2021_snow_season\prediction\resnet",
    "DEVICE": "cuda" if torch.cuda.is_available() else "cpu",
    "BAND_COUNT": 20
}

os.makedirs(CONFIG["OUTPUT_DIR"], exist_ok=True)


# ============================================================
# Basic Residual Block (ResNet18 style)
# ============================================================

class BasicBlock(nn.Module):
    """Residual block with two 3×3 convolutions."""
    expansion = 1

    def __init__(self, in_ch, out_ch, stride=1):
        super().__init__()

        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, stride, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_ch)

        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, 1, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_ch)

        # Optional projection for dimension matching
        self.shortcut = nn.Sequential()
        if stride != 1 or in_ch != out_ch:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_ch, out_ch, 1, stride, bias=False),
                nn.BatchNorm2d(out_ch)
            )

    def forward(self, x):
        identity = self.shortcut(x)

        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out += identity
        return F.relu(out)


# ============================================================
# ResNet18-based Encoder + Symmetric Decoder
# ============================================================

class ResNetFSC(nn.Module):
    """ResNet encoder + transposed-convolution decoder for FSC prediction."""

    def __init__(self, in_ch=20, out_ch=1):
        super().__init__()

        # ----- Encoder -----
        self.conv1 = nn.Conv2d(in_ch, 64, 7, 2, 3, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.relu = nn.ReLU(inplace=True)

        self.maxpool = nn.MaxPool2d(3, 2, 1)

        self.layer1 = BasicBlock(64, 64)
        self.layer2 = BasicBlock(64, 128, stride=2)
        self.layer3 = BasicBlock(128, 256, stride=2)
        self.layer4 = BasicBlock(256, 512, stride=2)

        # ----- Decoder -----
        self.up1 = self._upsample(512, 256)
        self.up2 = self._upsample(256, 128)
        self.up3 = self._upsample(128, 64)
        self.up4 = self._upsample(64, 32)

        self.final = nn.Conv2d(32, out_ch, 1)

    @staticmethod
    def _upsample(in_ch, out_ch):
        """ConvTranspose2d + BN + ReLU block."""
        return nn.Sequential(
            nn.ConvTranspose2d(in_ch, out_ch, kernel_size=2, stride=2),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        # ----- Encoder path -----
        x0 = self.relu(self.bn1(self.conv1(x)))
        x1 = self.maxpool(x0)
        x2 = self.layer1(x1)
        x3 = self.layer2(x2)
        x4 = self.layer3(x3)
        x5 = self.layer4(x4)

        # ----- Decoder path (skip connections) -----
        d1 = self.up1(x5)
        d2 = self.up2(d1 + x4)
        d3 = self.up3(d2 + x3)
        d4 = self.up4(d3 + x2)

        out = self.final(d4)

        # Final resize to 128×128
        out = F.interpolate(out, size=(128, 128), mode="bilinear", align_corners=False)
        return torch.sigmoid(out)


# ============================================================
# FSC Prediction Pipeline
# ============================================================

def predict_fsc():
    """Run FSC prediction on all TIF slices in input directory."""

    device = CONFIG["DEVICE"]

    # Load model
    model = ResNetFSC(in_ch=CONFIG["BAND_COUNT"], out_ch=1).to(device)
    model.load_state_dict(torch.load(CONFIG["MODEL_PATH"], map_location=device))
    model.eval()

    # Collect tif files
    tif_files = [
        f for f in os.listdir(CONFIG["INPUT_DIR"])
        if f.lower().endswith(".tif")
    ]
    if not tif_files:
        print("No TIF files found in input directory.")
        return

    for fname in tqdm(tif_files, desc="Prediction", ncols=80):
        in_path = os.path.join(CONFIG["INPUT_DIR"], fname)
        out_name = re.sub(r"\.tif$", "_FSC_resnet.tif", fname)
        out_path = os.path.join(CONFIG["OUTPUT_DIR"], out_name)

        try:
            # Read input image
            with rasterio.open(in_path) as src:
                img = src.read().astype(np.float32)
                profile = src.profile
                profile.update(count=1, dtype="float32")

            # Validate band count
            if img.shape[0] != CONFIG["BAND_COUNT"]:
                print(f"[WARN] Skip (band mismatch): {fname}")
                continue

            # Model forward
            img_tensor = torch.tensor(img, dtype=torch.float32).unsqueeze(0).to(device)
            with torch.no_grad():
                pred = model(img_tensor).cpu().numpy()[0, 0, :, :]

            # Scale to 0–100
            pred_fsc = (np.clip(pred, 0, 1) * 100).astype(np.float32)

            # Save GeoTIFF
            with rasterio.open(out_path, "w", **profile) as dst:
                dst.write(pred_fsc, 1)

        except Exception as e:
            print(f"[ERROR] Failed processing {fname}: {e}")

    print("\nPrediction completed. Output directory:")
    print(CONFIG["OUTPUT_DIR"])


# ============================================================
# Main Entry
# ============================================================

if __name__ == "__main__":
    predict_fsc()
