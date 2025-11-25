# -*- coding: utf-8 -*-
"""
predict_svr_fsc.py

Purpose:
    - Predict FSC for input attribute slices using a pre-trained SVR model.
    - Input: 20-band attribute GeoTIFF (128 × 128).
    - Output: Predicted FSC GeoTIFF (128 × 128, value range 0–100).
    - Output naming rule: Original filename + "_FSC_svr.tif".

Notes:
    - Input must contain exactly 20 bands.
    - The SVR model should accept pixel-wise 20-dimensional feature vectors.
"""

import os
import re
import joblib
import numpy as np
import rasterio
from tqdm import tqdm


# ============================== #
#          Configuration         #
# ============================== #

CONFIG = {
    "MODEL_PATH": r"G:\2021_snow_season\02_model_output\models\svr_best_model.joblib",
    "INPUT_DIR": r"G:\2021_snow_season\slice",
    "OUTPUT_DIR": r"G:\2021_snow_season\02_model_output\prediction\svr",
    "FILE_PATTERN": r".*\.tif$",       # Match input files
    "NUM_BANDS": 20,                   # Required input band count
    "OUTPUT_RANGE": (0, 100)           # Valid FSC range
}

os.makedirs(CONFIG["OUTPUT_DIR"], exist_ok=True)

FILE_REGEX = re.compile(CONFIG["FILE_PATTERN"], re.IGNORECASE)


# ============================== #
#        Utility Functions       #
# ============================== #

def load_svr_model(model_path):
    """Load a pre-trained SVR model from disk."""
    print(f"Loading SVR model: {model_path}")
    model = joblib.load(model_path)
    print("Model loaded successfully.")
    return model


def list_tif_files(directory):
    """Return a list of valid GeoTIFF files in the directory."""
    return [f for f in os.listdir(directory) if FILE_REGEX.match(f)]


def reshape_input_bands(arr, num_bands):
    """
    Reshape raster bands into (N_pixels, num_bands) array.

    Input:
        arr: Array of shape (bands, H, W)
    Output:
        X: Array of shape (H*W, bands)
    """
    return arr.reshape(num_bands, -1).T


def save_fsc_output(out_path, profile, fsc_array):
    """Save predicted FSC output as GeoTIFF."""
    profile.update({
        "count": 1,
        "dtype": "float32"
    })
    with rasterio.open(out_path, "w", **profile) as dst:
        dst.write(fsc_array.astype(np.float32), 1)


# ============================== #
#             Main               #
# ============================== #

def main():
    print("=== FSC prediction using SVR model ===")

    model_path = CONFIG["MODEL_PATH"]
    input_dir = CONFIG["INPUT_DIR"]
    output_dir = CONFIG["OUTPUT_DIR"]
    num_bands = CONFIG["NUM_BANDS"]

    # Load model
    model = load_svr_model(model_path)

    # Scan input directory
    tif_files = list_tif_files(input_dir)
    if not tif_files:
        print("No valid .tif files found.")
        return

    print(f"Detected {len(tif_files)} input raster files.")

    # Process files
    for fname in tqdm(tif_files, desc="Predicting", unit="file"):
        in_path = os.path.join(input_dir, fname)
        out_name = re.sub(r'\.tif$', '_FSC_svr.tif', fname)
        out_path = os.path.join(output_dir, out_name)

        try:
            # Read raster
            with rasterio.open(in_path) as src:
                arr = src.read().astype(np.float32)
                profile = src.profile.copy()

            # Validate band count
            if arr.shape[0] != num_bands:
                print(f"[Warning] Skipped (invalid band count): {fname}")
                continue

            # Prepare input shape
            X = reshape_input_bands(arr, num_bands)

            # Predict per-pixel FSC
            y_pred = model.predict(X)

            # Restore image shape
            h, w = arr.shape[1], arr.shape[2]
            fsc_img = y_pred.reshape(h, w)

            # Clip to valid range [0, 100]
            fsc_img = np.clip(
                fsc_img * 100,
                CONFIG["OUTPUT_RANGE"][0],
                CONFIG["OUTPUT_RANGE"][1]
            )

            # Save output raster
            os.makedirs(os.path.dirname(out_path), exist_ok=True)
            save_fsc_output(out_path, profile, fsc_img)

        except Exception as e:
            print(f"[Error] Failed to predict '{fname}': {e}")
            continue

    print("\nAll predictions completed successfully.")
    print(f"Output directory: {output_dir}")


if __name__ == "__main__":
    main()
