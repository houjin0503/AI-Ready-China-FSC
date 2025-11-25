# -*- coding: utf-8 -*-
"""
Raster Slice Quality Check
-------------------------
This script scans multi-band raster slices (128x128 pixels, 20 bands),
checks if pixel values are within valid ranges for each variable, and
records files with >5% missing in any critical band to an Excel file.

Bands order:
0: Lon, 1: Lat, 2: Elev, 3: Aspect, 4: Slope, 5: Relief, 6: Roughness,
7: LC, 8: LST, 9: FTC, 10: DOY, 11: NDVI, 12: NDSI, 13: Red, 14: NIR,
15: Blue, 16: Green, 17: SWIR1, 18: SWIR2, 19: SWIR3

Critical bands: NDVI(11), NDSI(12), LST(8), Green(16), NIR(14), SWIR2(18), LC(7)
"""

import os
import glob
import time
import numpy as np
import rasterio
import pandas as pd
from tqdm import tqdm

# ====================== Configuration ======================
SLICE_DIR = r"G:\samples\fusion_slice"
OUTPUT_EXCEL = r"G:\samples\fusion_slice_quality_check.xlsx"
SLICE_SIZE = 128
TOTAL_PIXELS = SLICE_SIZE * SLICE_SIZE
MISSING_THRESHOLD = int(TOTAL_PIXELS * 0.05)  # 5% threshold

# Define valid ranges for all 20 bands (index-based)
BAND_RANGES = {
    0: (-180, 180),    # Lon
    1: (-90, 90),      # Lat
    2: (-500, 9000),   # Elev
    3: (0, 360),       # Aspect
    4: (0, 60),        # Slope (degree)
    5: (0, 10000),     # Relief
    6: (0, 10000),     # Roughness
    7: (1, 17),        # LC
    8: (180, 340),     # LST (K)
    9: (0, 100),       # FTC
    10: (1, 366),      # DOY
    11: (-1, 1),       # NDVI
    12: (-1, 1),       # NDSI
    13: (0, 1),        # Red
    14: (0, 1),        # NIR
    15: (0, 1),        # Blue
    16: (0, 1),        # Green
    17: (0, 1),        # SWIR1
    18: (0, 1),        # SWIR2
    19: (0, 1),        # SWIR3
}

# Indices of critical bands for threshold check
CRITICAL_BANDS = [2, 7, 8, 11, 12, 14, 16, 18]  # Elev, LC, LST, NDVI, NDSI, NIR, Green, SWIR2


# ====================== Functions ======================
def check_raster_slice(file_path):
    """
    Check a single 20-band raster slice for missing pixels.
    Returns a dict of missing counts per critical band.
    """
    try:
        with rasterio.open(file_path) as src:
            data = src.read()  # shape: (bands, 128, 128)
    except Exception as e:
        print(f"Failed to read {file_path}: {e}")
        return None

    missing_counts = {}
    for band_idx, (min_val, max_val) in BAND_RANGES.items():
        band_data = data[band_idx]
        invalid_mask = (band_data < min_val) | (band_data > max_val)
        if band_idx in CRITICAL_BANDS:
            missing_counts[band_idx] = np.sum(invalid_mask)

    # Check if any critical band exceeds threshold
    exceeds_threshold = any(count > MISSING_THRESHOLD for count in missing_counts.values())
    if exceeds_threshold:
        return {
            "File_Path": file_path,
            **{f"Band_{idx}_Missing": missing_counts.get(idx, 0) for idx in CRITICAL_BANDS}
        }
    return None


# ====================== Main Script ======================
def main():
    start_time = time.time()
    print("Starting 20-band raster slice quality check...")

    # Recursively list all .tif files
    raster_files = glob.glob(os.path.join(SLICE_DIR, "**", "*.tif"), recursive=True)
    if not raster_files:
        print("❌ No .tif files found.")
        return

    bad_files = []
    for file_path in tqdm(raster_files, desc="Processing slices"):
        result = check_raster_slice(file_path)
        if result:
            bad_files.append(result)

    # Save results to Excel
    if bad_files:
        df = pd.DataFrame(bad_files)
        df.to_excel(OUTPUT_EXCEL, index=False)
        print(f"{len(bad_files)} slices exceed missing threshold. Results saved to {OUTPUT_EXCEL}")
    else:
        print("All slices pass quality check. No output generated.")

    end_time = time.time()
    print(f"Total time: {end_time - start_time:.2f} seconds")


if __name__ == "__main__":
    main()
