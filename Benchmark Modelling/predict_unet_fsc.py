#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
predict_fsc_unet.py

Function:
    - Use a trained UNet model to perform FSC prediction.
    - Input: 20-band attribute GeoTIFF patches (128×128)
    - Output: Predicted FSC GeoTIFF (1 band, 128×128, value range 0–100)
    - Output naming: <original_name>_FSC_unet.tif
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
    "INPUT_DIR": r"G:\2021_snow_season\slice",
    "MODEL_PATH": r"G:\2021_snow_season\model_results\model\unet_best_model.pth",
    "OUTPUT_DIR": r"G:\2021_snow_season\model_results\prediction\unet",
    "DEVICE": "cuda" if torch.cuda.is_available() else "cpu",
    "BAND_COUNT": 20,
}

os.makedirs(CONFIG["OUTPUT_DIR"], exist_ok=True)


# ============================================================
# UNet Model Definition
# ============================================================

class DoubleConv(nn.Module):
    """Two consecutive Conv-BN-ReLU blocks."""

    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        return self.net(x)


class UNet(nn.Module):
    """UNet architecture consistent with the training configuration."""

    def __init__(self, in_channels=20, out_channels=1):
        super().__init__()

        # Encoder
        self.down1 = DoubleConv(in_channels, 32)
        self.down2 = DoubleConv(32, 64)
        self.down3 = DoubleConv(64, 128)
        self.pool = nn.MaxPool2d(kernel_size=2)
        self.bottleneck = DoubleConv(128, 256)

        # Decoder
        self.up3 = nn.ConvTranspose2d(256, 128, kernel_size=2, stride=2)
        self.conv3 = DoubleConv(256, 128)
        self.up2 = nn.ConvTranspose2d(128, 64, kernel_size=2, stride=2)
        self.conv2 = DoubleConv(128, 64)
        self.up1 = nn.ConvTranspose2d(64, 32, kernel_size=2, stride=2)
        self.conv1 = DoubleConv(64, 32)

        # Output layer
        self.final = nn.Conv2d(32, out_channels, kernel_size=1)

    def forward(self, x):
        c1 = self.down1(x)
        p1 = self.pool(c1)

        c2 = self.down2(p1)
        p2 = self.pool(c2)

        c3 = self.down3(p2)
        p3 = self.pool(c3)

        bottleneck = self.bottleneck(p3)

        u3 = self.up3(bottleneck)
        u3 = torch.cat([u3, c3], dim=1)
        c5 = self.conv3(u3)

        u2 = self.up2(c5)
        u2 = torch.cat([u2, c2], dim=1)
        c6 = self.conv2(u2)

        u1 = self.up1(c6)
        u1 = torch.cat([u1, c1], dim=1)
        c7 = self.conv1(u1)

        return self.final(c7)


# ============================================================
# Model Loading
# ============================================================

def load_model(model_path, device):
    """Load trained UNet model weights."""
    model = UNet(in_channels=CONFIG["BAND_COUNT"], out_channels=1).to(device)

    try:
        model.load_state_dict(torch.load(model_path, map_location=device, weights_only=True))
        print(f"[OK] Model loaded successfully: {model_path}")
    except Exception as e:
        print(f"[ERROR] Failed to load model: {e}")
        raise e

    model.eval()
    return model


# ============================================================
# Prediction for a Single Image
# ============================================================

def predict_single_image(model, img_path, output_dir, device):
    """Run FSC prediction for a single multi-band GeoTIFF."""

    with rasterio.open(img_path) as src:
        img = src.read().astype(np.float32)
        profile = src.profile.copy()

    if img.shape[0] != CONFIG["BAND_COUNT"]:
        raise ValueError(f"Invalid band count: {img.shape[0]}, expected {CONFIG['BAND_COUNT']}.")

    img_tensor = torch.tensor(img, dtype=torch.float32).unsqueeze(0).to(device)

    with torch.no_grad():
        pred = model(img_tensor)

    pred_np = pred.squeeze().cpu().numpy()

    # Scale from [0,1] → [0,100]
    pred_np = np.clip(pred_np * 100.0, 0, 100).astype(np.float32)

    profile.update({"count": 1, "dtype": "float32"})

    out_name = re.sub(r'\.tif$', '_FSC_unet.tif', os.path.basename(img_path))
    out_path = os.path.join(output_dir, out_name)

    with rasterio.open(out_path, "w", **profile) as dst:
        dst.write(pred_np, 1)

    return out_path


# ============================================================
# Main Prediction Loop
# ============================================================

def main():
    model = load_model(CONFIG["MODEL_PATH"], CONFIG["DEVICE"])

    tif_list = [f for f in os.listdir(CONFIG["INPUT_DIR"]) if f.lower().endswith(".tif")]
    print(f"\nDetected {len(tif_list)} images for prediction.\n")

    for img_name in tqdm(tif_list, desc="Predicting", unit="file"):
        img_path = os.path.join(CONFIG["INPUT_DIR"], img_name)

        try:
            out_path = predict_single_image(model, img_path, CONFIG["OUTPUT_DIR"], CONFIG["DEVICE"])
            tqdm.write(f"[OK] Output saved: {out_path}")
        except Exception as e:
            tqdm.write(f"[ERROR] Failed on {img_name}: {e}")

    print(f"\nAll predictions completed.\nResults saved to: {CONFIG['OUTPUT_DIR']}")


if __name__ == "__main__":
    main()
