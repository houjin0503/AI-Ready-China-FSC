#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
        - Band 4  : Aspect angle → segment-based normalization
        - Band 11 : Julian day → normalized using an Excel lookup table
"""

import os
import time
import numpy as np
import pandas as pd
import rasterio
from tqdm import tqdm


# ======================================================
#               1. User Parameters
# ======================================================

INPUT_FOLDER = r"G:\2021_snow_season\Testing"

JULIAN_EXCEL = r"G:\2021_snow_season\doy.xlsx"
JULIAN_SHEET = "nonleap_year"

BAND_STATS_EXCEL = r"G:\2021_snow_season\Training_band_stats.xlsx"

RASTER_EXT = ".tif"


# ======================================================
#               2. Helper Functions
# ======================================================

def load_band_statistics(xlsx_path):
    """
    Load global min/max statistics for each band from an Excel file.

    Returns
    -------
    dict
        { band_index(int): (min_value(float), max_value(float)), ... }
    """
    df = pd.read_excel(xlsx_path, usecols=['band', 'global_min', 'global_max'])

    stats = {
        int(row['band']): (float(row['global_min']), float(row['global_max']))
        for _, row in df.iterrows()
    }
    return stats


def load_julian_mapping(xlsx_path, sheet_name):
    """
    Load the Julian-day → normalized-value mapping table.

    Returns
    -------
    dict
        { doy(int): normalization(float) }
    """
    df = pd.read_excel(
        xlsx_path,
        sheet_name=sheet_name,
        usecols=['doy', 'normalization']
    )
    return {int(row['doy']): float(row['normalization']) for _, row in df.iterrows()}


def normalize_single_raster(raster_path, band_stats, julian_map):
    """
    Normalize one multi-band raster dataset (20 bands) and overwrite the file.

    Normalization rules:
        - Band 4 : Aspect angle normalization
        - Band 11: Using Julian-day lookup table
        - Others : Standard min-max normalization

    Parameters
    ----------
    raster_path : str
        Input raster path
    band_stats : dict
        Global min/max statistics
    julian_map : dict
        Julian-day normalization mapping
    """
    with rasterio.open(raster_path, 'r') as src:
        metadata = src.meta.copy()
        data = src.read()
        descriptions = src.descriptions

    normalized = np.empty_like(data, dtype=np.float32)
    band_count = data.shape[0]

    for i in range(band_count):
        band_idx = i + 1
        band_array = data[i].astype(np.float32)

        # --- Band 4: aspect normalization ---
        if band_idx == 4:
            norm_arr = np.where(
                (band_array >= 0) & (band_array < 180),
                (180 - band_array) / 180.0,
                np.where(
                    (band_array >= 180) & (band_array < 360),
                    (band_array - 180) / 180.0,
                    np.nan
                )
            )

        # --- Band 11: normalize using Julian mapping ---
        elif band_idx == 11:
            norm_arr = np.full_like(band_array, np.nan, dtype=np.float32)
            for jd, mapped_val in julian_map.items():
                norm_arr[band_array == jd] = mapped_val

        # --- Other bands: min-max normalization ---
        else:
            if band_idx not in band_stats:
                raise KeyError(f"Band {band_idx} not found in statistics table")

            min_val, max_val = band_stats[band_idx]
            band_array = np.clip(band_array, min_val, max_val)

            denom = max_val - min_val if max_val != min_val else 1.0
            norm_arr = (band_array - min_val) / denom

        # Replace NaN with 0
        norm_arr = np.nan_to_num(norm_arr, nan=0.0)
        normalized[i] = norm_arr

    # --- Write back to disk ---
    with rasterio.open(raster_path, 'r+') as dst:
        dst.write(normalized)
        for idx, desc in enumerate(descriptions, start=1):
            if desc:
                dst.set_band_description(idx, desc)


# ======================================================
#               3. Main Script
# ======================================================

def main():
    start_time = time.time()
    print("===== Start Raster Normalization =====")

    # Load normalization info
    band_stats = load_band_statistics(BAND_STATS_EXCEL)
    julian_map = load_julian_mapping(JULIAN_EXCEL, JULIAN_SHEET)

    # Collect raster files
    raster_list = [
        os.path.join(INPUT_FOLDER, f)
        for f in os.listdir(INPUT_FOLDER)
        if f.lower().endswith(RASTER_EXT)
    ]

    print(f"Detected {len(raster_list)} raster files.\n")

    # Process each raster
    for raster_path in tqdm(raster_list, desc="Normalizing", ncols=100):
        try:
            normalize_single_raster(raster_path, band_stats, julian_map)
        except Exception as exc:
            print(f"[Warning] Failed to process file {os.path.basename(raster_path)}: {exc}")

    elapsed = (time.time() - start_time) / 60.0
    print("\n===== Normalization Completed =====")
    print(f"Total time: {elapsed:.2f} minutes\n")


# ======================================================
#               4. Entry Point
# ======================================================

if __name__ == "__main__":
    main()
