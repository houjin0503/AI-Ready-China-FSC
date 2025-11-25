# -*- coding: utf-8 -*-
"""
predict_rf_fsc.py

Description:
    using a trained Random Forest regression model.
    - Input:  GeoTIFF files with 20-band attribute data (128×128)
    - Output: Single-band FSC predictions (0–100), GeoTIFF format
"""

import os
import re
import time
import joblib
import warnings
import numpy as np
import rasterio
from tqdm import tqdm

warnings.filterwarnings("ignore")

# ============================================================
# Configuration
# ============================================================
CONFIG = {
    "MODEL_PATH": r"G:\2021Season\model_results\models\rf_best_model_R.joblib",
    "INPUT_DIR": r"G:\2021Season\slice",
    "OUTPUT_DIR": r"G:\2021Season\model_results\prediction\rf",
    "BAND_COUNT": 20,
    "PRED_SUFFIX": "_FSC_rf.tif"
}

TIF_PATTERN = re.compile(r"\.tif$", re.IGNORECASE)
os.makedirs(CONFIG["OUTPUT_DIR"], exist_ok=True)


# ============================================================
# Prediction Function
# ============================================================
def predict_fsc():
    """
    Perform FSC prediction for all TIFF images in the input directory.

    Steps:
        1. Load trained Random Forest model.
        2. Read input GeoTIFF (20 bands).
        3. Reshape to (pixels, bands).
        4. Predict FSC values.
        5. Scale to [0, 100].
        6. Save output GeoTIFF with original spatial reference.
    """
    print("=== Random Forest FSC Prediction ===")
    print(f"Loading model: {CONFIG['MODEL_PATH']}")

    model = joblib.load(CONFIG["MODEL_PATH"])
    input_dir = CONFIG["INPUT_DIR"]
    output_dir = CONFIG["OUTPUT_DIR"]

    tif_files = [f for f in os.listdir(input_dir) if TIF_PATTERN.search(f)]
    if not tif_files:
        print("[ERROR] No .tif files found in the input directory.")
        return

    for fname in tqdm(tif_files, desc="Predicting", unit="file"):
        input_path = os.path.join(input_dir, fname)
        output_name = re.sub(r"\.tif$", CONFIG["PRED_SUFFIX"], fname)
        output_path = os.path.join(output_dir, output_name)

        try:
            # -------- Read input GeoTIFF --------
            with rasterio.open(input_path) as src:
                arr = src.read().astype(np.float32)
                profile = src.profile

            if arr.shape[0] != CONFIG["BAND_COUNT"]:
                print(f"[WARN] Band count mismatch ({arr.shape[0]}), skipped: {fname}")
                continue

            height, width = arr.shape[1], arr.shape[2]
            X = arr.reshape(CONFIG["BAND_COUNT"], -1).T  # (H*W, bands)

            # -------- RF prediction --------
            y_pred = model.predict(X)
            y_pred = np.clip(y_pred * 100.0, 0, 100)  # scale to 0–100

            fsc_pred = y_pred.reshape(height, width).astype(np.float32)

            # -------- Save output GeoTIFF --------
            profile.update({
                "count": 1,
                "dtype": "float32"
            })

            with rasterio.open(output_path, "w", **profile) as dst:
                dst.write(fsc_pred, 1)

        except Exception as exc:
            print(f"[ERROR] Failed to process {fname}: {exc}")
            continue

    print("\nFSC prediction completed successfully.")
    print(f"Output directory: {output_dir}")


# ============================================================
# Main Entry Point
# ============================================================
if __name__ == "__main__":
    start_time = time.time()
    print(f"Start Time: {time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(start_time))}")

    predict_fsc()

    end_time = time.time()
    print(f"End Time: {time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(end_time))}")
    print(f"Total Duration: {(end_time - start_time) / 60:.2f} minutes")
