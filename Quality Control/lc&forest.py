# -*- coding: utf-8 -*-
"""
Forest and Water Detection from Remote Sensing Slices

This script evaluates remote sensing slices to determine:
1. Water conditions (e1_water) based on FSC, LST, NDSI, and land cover.
2. Dense forest conditions (e2_forest) based on FSC, NDVI, NDSI, and forest coverage (FTC).
"""

import os
import time
import numpy as np
import pandas as pd
import rasterio
from tqdm import tqdm
from multiprocessing import Pool

# ===================== Configuration =====================
SLICE_DIR = r"G:\samples\fusion_slice"   # Slice TIFF folder
FSC_DIR = r"G:\samples\fsc"       # FSC TIFF folder
INPUT_EXCEL = r"G:\samples\quality_control\03-quality_control-d.xlsx"
OUTPUT_EXCEL = r"G:\samples\quality_control\04-quality_control-e.xlsx"

# Band indices (1-based)
FSC_BAND = 1
LC_BAND = 8
LST_BAND = 9
NDVI_BAND = 12
NDSI_BAND = 13
FTC_BAND = 10

# Thresholds
FSC_WATER_THRESHOLD = 10
LST_THRESHOLD = 271
NDSI_WATER_THRESHOLD = 0.4
INVALID_RATIO_THRESHOLD = 0.1
WATER_CLASS = 17
WATER_RATIO_THRESHOLD = 0.6

FSC_FOREST_THRESHOLD = 80
NDVI_FOREST_THRESHOLD = 0.6
NDSI_FOREST_THRESHOLD = 0.5
FTC_MEAN_THRESHOLD = 60
FOREST_RATIO_THRESHOLD = 0.1

NUM_WORKERS = 2  # Number of parallel processes
# =========================================================

def read_raster_band(filepath, band_index):
    """Read a raster band and replace nodata with NaN"""
    with rasterio.open(filepath) as src:
        data = src.read(band_index).astype(float)
        if src.nodata is not None:
            data[data == src.nodata] = np.nan
    return data

def process_row(args):
    """
    Process a single slice for water and forest detection.
    Returns (index, e1_water_flag, water_ratio, e2_forest_flag, ftc_mean)
    """
    idx, row = args

    if row["r>=0.5"] != 1:
        return idx, 1, np.nan, 1, np.nan

    date, fid, label = str(row["date"]), str(row["fid"]), str(row["label"])
    slice_path = os.path.join(SLICE_DIR, f"{date}_{fid}_{label}_slice.tif")
    fsc_path = os.path.join(FSC_DIR, f"{date}_{fid}_{label}_fsc.tif")

    if not (os.path.exists(slice_path) and os.path.exists(fsc_path)):
        return idx, 1, np.nan, 1, np.nan

    try:
        # Read raster bands
        fsc = read_raster_band(fsc_path, FSC_BAND)
        lst = read_raster_band(slice_path, LST_BAND)
        ndsi = read_raster_band(slice_path, NDSI_BAND)
        lc = read_raster_band(slice_path, LC_BAND)
        ndvi = read_raster_band(slice_path, NDVI_BAND)
        ftc = read_raster_band(slice_path, FTC_BAND)

        # Valid mask
        valid_mask = ~np.isnan(fsc) & ~np.isnan(lst) & ~np.isnan(ndsi) & ~np.isnan(lc) & ~np.isnan(ndvi) & ~np.isnan(ftc)
        if np.sum(valid_mask) == 0:
            return idx, 1, np.nan, 1, np.nan

        fsc_valid = fsc[valid_mask]
        lst_valid = lst[valid_mask]
        ndsi_valid = ndsi[valid_mask]
        lc_valid = lc[valid_mask]
        ndvi_valid = ndvi[valid_mask]
        ftc_valid = ftc[valid_mask]

        # ---------------- Water detection (e1_water) ----------------
        water_ratio = np.sum(lc_valid == WATER_CLASS) / len(lc_valid)
        is_water = water_ratio > WATER_RATIO_THRESHOLD

        if not is_water:
            e1_flag = 1
        else:
            mask_fsc = fsc_valid > FSC_WATER_THRESHOLD
            if np.sum(mask_fsc) == 0:
                e1_flag = 1
            else:
                lst_sel = lst_valid[mask_fsc]
                ndsi_sel = ndsi_valid[mask_fsc]
                invalid_mask = (lst_sel > LST_THRESHOLD) | (ndsi_sel < NDSI_WATER_THRESHOLD)
                invalid_ratio = np.sum(invalid_mask) / len(fsc_valid)
                e1_flag = 0 if invalid_ratio > INVALID_RATIO_THRESHOLD else 1

        # ---------------- Forest detection (e2_forest) ----------------
        ftc_mean = float(np.mean(ftc_valid))
        if ftc_mean <= FTC_MEAN_THRESHOLD:
            e2_flag = 1
        else:
            forest_mask = (fsc_valid >= FSC_FOREST_THRESHOLD) & \
                          (ndvi_valid >= NDVI_FOREST_THRESHOLD) & \
                          (ndsi_valid >= NDSI_FOREST_THRESHOLD)
            ratio = np.sum(forest_mask) / len(fsc_valid)
            e2_flag = 0 if ratio > FOREST_RATIO_THRESHOLD else 1

        return idx, e1_flag, water_ratio, e2_flag, round(ftc_mean, 2)

    except Exception:
        return idx, 1, np.nan, 1, np.nan

def main():
    start_time = time.time()
    print("Water and forest analysis started...")

    df = pd.read_excel(INPUT_EXCEL)
    df["water_ratio"] = np.nan
    df["e1_water"] = np.nan
    df["FTC_mean"] = np.nan
    df["e2_forest"] = np.nan

    args_list = [(idx, row) for idx, row in df.iterrows()]

    with Pool(processes=NUM_WORKERS) as pool:
        results = list(tqdm(pool.imap(process_row, args_list), total=len(args_list), desc="Processing"))

    for idx, e1_flag, water_ratio, e2_flag, ftc_mean in results:
        df.at[idx, "e1_water"] = e1_flag
        df.at[idx, "water_ratio"] = water_ratio
        df.at[idx, "e2_forest"] = e2_flag
        df.at[idx, "FTC_mean"] = ftc_mean

    df.to_excel(OUTPUT_EXCEL, index=False)
    print(f"Analysis completed. Results saved to: {OUTPUT_EXCEL}")
    print(f"Total time: {time.time() - start_time:.2f} seconds")

if __name__ == "__main__":
    main()
