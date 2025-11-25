# -*- coding: utf-8 -*-
"""
Slope Aspect and Slope Steepness FSC Analysis

This script performs the following tasks for remote sensing slice data:
1. Computes the FSC difference between north-facing and south-facing slopes
   under similar DEM (±100 m) and slope (±5°) conditions, generating `d1_aspect_ratio` and `d1_aspect_flag`.
2. Compares FSC between steep slopes (>40°) and gentle slopes (<10°) under similar DEM,
   generating `d2_slope_flag`.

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
INPUT_EXCEL = r"G:\samples\quality_control\02-quality_control-c.xlsx"
OUTPUT_EXCEL = r"G:\samples\quality_control\03-quality_control-d.xlsx"

DEM_BAND = 3      # DEM band index (1-based)
ASPECT_BAND = 4   # Aspect band index
SLOPE_BAND = 5    # Slope band index
FSC_BAND = 1      # FSC band index

DEM_TOLERANCE = 100       # DEM tolerance (meters)
SLOPE_TOLERANCE = 5       # Slope tolerance (degrees)
ASPECT_RATIO_THRESHOLD = 0.5
STEEP_SLOPE_THRESHOLD = 40
GENTLE_SLOPE_THRESHOLD = 10
STEEP_RATIO_THRESHOLD = 0.2
NUM_WORKERS = 2           # Number of processes for multiprocessing
# =========================================================

def read_raster_band(filepath, band_index):
    """Read a raster band and replace nodata with NaN"""
    with rasterio.open(filepath) as src:
        data = src.read(band_index).astype(float)
        if src.nodata is not None:
            data[data == src.nodata] = np.nan
    return data

def classify_aspect(aspect_array):
    """Classify aspect: north=1, south=2, others=0"""
    north_mask = ((aspect_array >= 315) & (aspect_array <= 360)) | ((aspect_array >= 0) & (aspect_array <= 45))
    south_mask = (aspect_array >= 135) & (aspect_array <= 225)
    result = np.zeros_like(aspect_array, dtype=np.int8)
    result[north_mask] = 1
    result[south_mask] = 2
    return result

def compute_aspect_flag(dem, slope, aspect, fsc):
    """Compute north/south FSC ratio and d1_aspect_flag"""
    aspect_class = classify_aspect(aspect)
    valid_mask = ~np.isnan(dem) & ~np.isnan(slope) & ~np.isnan(fsc)
    dem, slope, aspect_class, fsc = dem[valid_mask], slope[valid_mask], aspect_class[valid_mask], fsc[valid_mask]
    if len(dem) == 0:
        return np.nan, 1

    dem_mid = np.nanmedian(dem)
    slope_mid = np.nanmedian(slope)
    cond = (np.abs(dem - dem_mid) <= DEM_TOLERANCE) & (np.abs(slope - slope_mid) <= SLOPE_TOLERANCE)

    north_mask = (aspect_class == 1) & cond
    south_mask = (aspect_class == 2) & cond

    if np.sum(north_mask) == 0 or np.sum(south_mask) == 0:
        return np.nan, 1

    north_mean = np.nanmean(fsc[north_mask])
    south_mean = np.nanmean(fsc[south_mask])

    if np.isnan(north_mean) or np.isnan(south_mean) or south_mean == 0:
        return np.nan, 1

    ratio = north_mean / south_mean
    flag = 0 if ratio < ASPECT_RATIO_THRESHOLD else 1
    return ratio, flag

def compute_slope_flag(dem, slope, fsc):
    """Compute d2_slope_flag based on steep/gentle slope FSC comparison"""
    valid_mask = ~np.isnan(dem) & ~np.isnan(slope) & ~np.isnan(fsc)
    dem_valid, slope_valid, fsc_valid = dem[valid_mask], slope[valid_mask], fsc[valid_mask]
    if len(dem_valid) == 0:
        return 1

    dem_mean = np.mean(dem_valid)
    dem_mask = (dem_valid >= (dem_mean - DEM_TOLERANCE)) & (dem_valid <= (dem_mean + DEM_TOLERANCE))
    slope_sub = slope_valid[dem_mask]
    fsc_sub = fsc_valid[dem_mask]

    steep_mask = slope_sub > STEEP_SLOPE_THRESHOLD
    gentle_mask = slope_sub < GENTLE_SLOPE_THRESHOLD
    if np.sum(steep_mask) == 0 or np.sum(gentle_mask) == 0:
        return 1

    steep_mean = np.nanmean(fsc_sub[steep_mask])
    gentle_mean = np.nanmean(fsc_sub[gentle_mask])
    steep_ratio = np.sum(steep_mask) / len(slope_valid)

    return 0 if (steep_mean >= gentle_mean) and (steep_ratio > STEEP_RATIO_THRESHOLD) else 1

def process_row(args):
    """Process a single row: compute d1_aspect and d2_slope flags"""
    idx, row = args
    if row["r>=0.5"] != 1:
        return idx, np.nan, 1

    date, fid, label = str(row["date"]), str(row["fid"]), str(row["label"])
    slice_path = os.path.join(SLICE_DIR, f"{date}_{fid}_{label}_slice.tif")
    fsc_path = os.path.join(FSC_DIR, f"{date}_{fid}_{label}_fsc.tif")

    if not (os.path.exists(slice_path) and os.path.exists(fsc_path)):
        return idx, np.nan, 1

    try:
        dem = read_raster_band(slice_path, DEM_BAND)
        slope = read_raster_band(slice_path, SLOPE_BAND)
        aspect = read_raster_band(slice_path, ASPECT_BAND)
        fsc = read_raster_band(fsc_path, FSC_BAND)

        ratio, aspect_flag = compute_aspect_flag(dem, slope, aspect, fsc)
        slope_flag = compute_slope_flag(dem, slope, fsc)
        return idx, ratio, aspect_flag, slope_flag
    except Exception:
        return idx, np.nan, 1, 1

def main():
    start_time = time.time()
    print("Analysis started...")

    df = pd.read_excel(INPUT_EXCEL)
    df["d1_aspect_ratio"] = np.nan
    df["d1_aspect_flag"] = np.nan
    df["d2_slope_flag"] = np.nan

    args_list = [(idx, row) for idx, row in df.iterrows()]

    with Pool(processes=NUM_WORKERS) as pool:
        results = list(tqdm(pool.imap(process_row, args_list), total=len(args_list), desc="Processing"))

    for idx, ratio, aspect_flag, slope_flag in results:
        df.at[idx, "d1_aspect_ratio"] = round(ratio, 3) if not np.isnan(ratio) else np.nan
        df.at[idx, "d1_aspect_flag"] = aspect_flag
        df.at[idx, "d2_slope_flag"] = slope_flag

    df.to_excel(OUTPUT_EXCEL, index=False)
    print(f"Analysis completed. Results saved to: {OUTPUT_EXCEL}")
    print(f"Total time: {time.time() - start_time:.2f} seconds")

if __name__ == "__main__":
    main()
