# -*- coding: utf-8 -*-
"""
predict_ann_fsc.py

Description:
    Use a trained ANN model to predict FSC from 20-band attribute image slices.
    Input:  Multi-band GeoTIFF (20 bands, 128×128)
    Output: Predicted FSC GeoTIFF (single band, value range 0–100)
"""

import os
import re
import torch
import torch.nn as nn
import numpy as np
import rasterio
from tqdm import tqdm


# ===============================================================
# Configuration
# ===============================================================
CONFIG = {
    "INPUT_DIR": r"G:\2021Season\slice",
    "OUTPUT_DIR": r"G:\2021Season\model_results\prediction\ann",
    "MODEL_PATH": r"G:\2021Season\model_results\ann_best_model.pt",
    "INPUT_DIM": 20,
    "HIDDEN_DIMS": [128, 64, 32],
    "OUTPUT_DIM": 1,
    "DEVICE": "cuda" if torch.cuda.is_available() else "cpu",
    "BATCH_SIZE": 2048
}

os.makedirs(CONFIG["OUTPUT_DIR"], exist_ok=True)


# ===============================================================
# ANN Model Definition (should match the training version)
# ===============================================================
class ANNRegressor(nn.Module):
    """Simple fully-connected regression model."""

    def __init__(self, input_dim, hidden_dims, output_dim):
        super().__init__()
        layers = []
        dims = [input_dim] + hidden_dims

        for in_dim, out_dim in zip(dims[:-1], dims[1:]):
            layers.append(nn.Linear(in_dim, out_dim))
            layers.append(nn.ReLU())

        layers.append(nn.Linear(dims[-1], output_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


# ===============================================================
# FSC Prediction for a Single TIF
# ===============================================================
def predict_fsc_for_tif(model, input_path, output_path, device, batch_size=2048):
    """
    Run FSC prediction for a single 20-band image slice.

    Args:
        model (torch.nn.Module): Trained ANN model
        input_path (str): Path to input GeoTIFF
        output_path (str): Path to output GeoTIFF
        device (str): 'cuda' or 'cpu'
        batch_size (int): Batch size for inference

    Notes:
        Output FSC values are scaled to 0–100.
    """
    try:
        with rasterio.open(input_path) as src:
            profile = src.profile
            arr = src.read().astype(np.float32)  # (20, H, W)
    except Exception as e:
        print(f"[ERROR] Failed to read: {os.path.basename(input_path)} -> {e}")
        return

    if arr.shape[0] != 20:
        print(f"[WARN] {os.path.basename(input_path)} has invalid band count ({arr.shape[0]}). Skipped.")
        return

    # Flatten to (pixels, bands)
    X = arr.reshape(20, -1).T

    preds = []
    model.eval()

    with torch.no_grad():
        for i in range(0, len(X), batch_size):
            batch = torch.tensor(X[i:i + batch_size], dtype=torch.float32, device=device)
            y = model(batch).cpu().numpy().flatten()
            preds.append(y)

    preds = np.concatenate(preds, axis=0)
    preds = np.clip(preds * 100.0, 0.0, 100.0).reshape(arr.shape[1:])  # (H, W)

    # Save output GeoTIFF
    profile.update({"count": 1, "dtype": "float32"})

    try:
        with rasterio.open(output_path, "w", **profile) as dst:
            dst.write(preds.astype(np.float32), 1)
    except Exception as e:
        print(f"[ERROR] Failed to write output: {output_path} -> {e}")


# ===============================================================
# Main Processing Pipeline
# ===============================================================
def main():
    print("=== ANN FSC Prediction Started ===")
    device = CONFIG["DEVICE"]

    # Load model
    model = ANNRegressor(
        CONFIG["INPUT_DIM"],
        CONFIG["HIDDEN_DIMS"],
        CONFIG["OUTPUT_DIM"]
    ).to(device)

    try:
        model.load_state_dict(
            torch.load(CONFIG["MODEL_PATH"], map_location=device, weights_only=True)
        )
    except Exception as e:
        print(f"[ERROR] Failed to load model: {CONFIG['MODEL_PATH']} -> {e}")
        return

    print(f"Model loaded successfully: {CONFIG['MODEL_PATH']}")

    input_dir = CONFIG["INPUT_DIR"]
    output_dir = CONFIG["OUTPUT_DIR"]

    tif_files = [
        f for f in os.listdir(input_dir)
        if f.lower().endswith(".tif")
    ]

    if not tif_files:
        print("No .tif files found in input directory.")
        return

    print(f"Detected {len(tif_files)} GeoTIFF files. Starting prediction...\n")

    for fname in tqdm(tif_files, desc="Predicting FSC", unit="file"):
        input_path = os.path.join(input_dir, fname)
        output_name = re.sub(r"\.tif$", "_FSC_ann.tif", fname)
        output_path = os.path.join(output_dir, output_name)

        try:
            predict_fsc_for_tif(
                model,
                input_path,
                output_path,
                device,
                CONFIG["BATCH_SIZE"]
            )
        except Exception as e:
            print(f"[ERROR] Prediction failed for {fname}: {e}")

    print(f"\n=== Prediction Complete ===")
    print(f"Results saved in: {output_dir}")


if __name__ == "__main__":
    main()
