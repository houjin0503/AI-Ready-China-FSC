#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
This script performs radiometric calibration of Landsat 5 surface reflectance (SR)
bands (B2, B4, B5) using Landsat 7 SR bands as reference. The calibration uses
linear regression between overlapping pixels to adjust L5 values.

Requirements:
    - numpy
    - rasterio
    - scikit-learn
    - tqdm
"""

import os
import glob
import numpy as np
import rasterio
from tqdm import tqdm
from sklearn.linear_model import LinearRegression

# ============================================================
# Configuration
# ============================================================

# Folder containing Landsat 5 SR images
l5_folder = r"E:\Landsat5"

# Folder containing Landsat 7 SR images (reference)
l7_folder = r"E:\Landsat7"

# Output folder for calibrated Landsat 5 images
output_folder = r"E:\Landsat5_calibrated"
os.makedirs(output_folder, exist_ok=True)

# Bands to process
bands = ["B2", "B4", "B5"]

# ============================================================
# Functions
# ============================================================

def load_band(file_path):
    """Load raster band as numpy array"""
    with rasterio.open(file_path) as src:
        data = src.read(1).astype(np.float32)
        profile = src.profile
    return data, profile

def save_band(file_path, data, profile):
    """Save numpy array as GeoTIFF"""
    profile.update(dtype=rasterio.float32)
    with rasterio.open(file_path, "w", **profile) as dst:
        dst.write(data.astype(np.float32), 1)

def calibrate_l5_to_l7(l5_data, l7_data):
    """
    Perform linear regression calibration from L5 to L7
    L7 = a * L5 + b
    """
    # Flatten arrays and remove invalid values
    mask = (~np.isnan(l5_data)) & (~np.isnan(l7_data)) & (l5_data > 0) & (l7_data > 0)
    if np.sum(mask) < 100:  # Not enough data for regression
        return l5_data

    X = l5_data[mask].reshape(-1, 1)
    y = l7_data[mask].reshape(-1)
    model = LinearRegression().fit(X, y)
    calibrated = model.predict(l5_data.reshape(-1, 1)).reshape(l5_data.shape)
    return calibrated

# ============================================================
# Main Script
# ============================================================

def main():
    # Find all L5 images for processing
    for band in bands:
        l5_files = sorted(glob.glob(os.path.join(l5_folder, f"*_{band}.tif")))
        for l5_file in tqdm(l5_files, desc=f"Calibrating {band}"):
            # Assume matching L7 file has the same name pattern
            filename = os.path.basename(l5_file)
            l7_file = os.path.join(l7_folder, filename.replace("L5", "L7"))
            if not os.path.exists(l7_file):
                print(f"Warning: corresponding L7 file not found for {filename}")
                continue

            # Load L5 and L7 bands
            l5_data, profile = load_band(l5_file)
            l7_data, _ = load_band(l7_file)

            # Calibrate
            calibrated_data = calibrate_l5_to_l7(l5_data, l7_data)

            # Save calibrated L5 image
            output_path = os.path.join(output_folder, filename)
            save_band(output_path, calibrated_data, profile)

    print("Calibration completed for all bands.")

if __name__ == "__main__":
    main()
