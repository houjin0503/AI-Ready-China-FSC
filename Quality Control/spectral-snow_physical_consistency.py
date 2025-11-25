# -*- coding: utf-8 -*-
"""
This script performs sequential quality checks on remote sensing slices based on 
Excel records and multi-band TIFF images. It integrates three checks:

1. NDSI Mean Check (b1-NDSI)
2. Snow Band Signature Check (b2-snow signature)
3. Non-snow Signature Check (b3-non-snow signature)

Requirements:
    - rasterio
    - pandas
    - numpy
    - tqdm
"""

import os
import glob
import time
import rasterio
import pandas as pd
import numpy as np
from tqdm import tqdm

# ========================== Configuration ==========================
EXCEL_INPUT = r"G:\samples\quality_control\input.xlsx"
SLICE_FOLDER = r"G:\samples\fusion_slice"
EXCEL_OUTPUT = r"G:\samples\quality_control\01-quality_control-b.xlsx"

# Band indices (1-based)
BAND_NDVI   = 12
BAND_NDSI   = 13
BAND_NIR    = 15
BAND_GREEN  = 17
BAND_SWIR2  = 19
BAND_SWIR3  = 20

# Thresholds
NDSI_THRESHOLD        = 0.3
GREEN_THRESHOLD       = 0.2
NIR_THRESHOLD         = 0.6
SWIR_THRESHOLD        = 0.4
NON_SNOW_RATIO_THRESH = 0.25
# ====================================================================

def compute_ndsi_mean(slice_path):
    """Compute mean value of NDSI band."""
    with rasterio.open(slice_path) as src:
        ndsi = src.read(BAND_NDSI).astype(float)
        ndsi[ndsi <= -32768] = np.nan  # Replace invalid values
        return float(np.nanmean(ndsi))

def compute_snow_band_means(slice_path):
    """Compute mean values for green, NIR, and SWIR bands."""
    with rasterio.open(slice_path) as src:
        green = src.read(BAND_GREEN).astype(np.float32)
        nir   = src.read(BAND_NIR).astype(np.float32)
        swir2 = src.read(BAND_SWIR2).astype(np.float32)
        swir3 = src.read(BAND_SWIR3).astype(np.float32)
        swir  = np.minimum(swir2, swir3)
    return float(np.nanmean(green)), float(np.nanmean(nir)), float(np.nanmean(swir))

def compute_non_snow_ratio(slice_path):
    """Compute ratio of pixels not satisfying non-snow condition."""
    with rasterio.open(slice_path) as src:
        ndsi = src.read(BAND_NDSI).astype(np.float32)
        ndvi = src.read(BAND_NDVI).astype(np.float32)
        swir2 = src.read(BAND_SWIR2).astype(np.float32)

    condition = (ndsi <= 0.2) & ((swir2 >= 0.2) | (ndvi >= 0.2))
    total_pixels = ndsi.size
    invalid_pixels = np.count_nonzero(~condition)
    return invalid_pixels / total_pixels

def process_slices(excel_path, slice_folder, output_excel):
    """Process all slices and perform quality control checks."""
    start_time = time.time()
    print("Starting processing...")

    df = pd.read_excel(excel_path)

    # Initialize new columns
    df["NDSI_mean"] = np.nan
    df["b1_NDSI"] = np.nan
    df["green_mean"] = np.nan
    df["nir_mean"] = np.nan
    df["swir_mean"] = np.nan
    df["b2_snow_signature"] = np.nan
    df["b3_non_snow_ratio"] = np.nan
    df["b3_non_snow"] = np.nan

    for idx in tqdm(df.index, desc="Processing slices"):
        row = df.loc[idx]
        date, fid, label, r_val = row["date"], str(row["fid"]), int(row["label"]), row.get("r-0.5", 1)

        # Only process records with r_val == 1
        if r_val != 1:
            continue

        # Locate slice file
        pattern = os.path.join(slice_folder, f"{date}_{fid}_*_slice.tif")
        matches = glob.glob(pattern)
        if not matches:
            print(f"File not found: {pattern}")
            continue
        slice_path = matches[0]

        # ----------- Check 1: NDSI Mean (b1) ----------------
        ndsi_mean = compute_ndsi_mean(slice_path)
        df.at[idx, "NDSI_mean"] = ndsi_mean
        if label >= 5:
            df.at[idx, "b1_NDSI"] = 0 if ndsi_mean < NDSI_THRESHOLD else 1
        else:
            df.at[idx, "b1_NDSI"] = 0 if ndsi_mean > NDSI_THRESHOLD else 1

        # ----------- Check 2: Snow Band Signature (b2) -----
        green_mean, nir_mean, swir_mean = compute_snow_band_means(slice_path)
        df.at[idx, "green_mean"] = green_mean
        df.at[idx, "nir_mean"] = nir_mean
        df.at[idx, "swir_mean"] = swir_mean

        if label >= 5:
            if (green_mean >= GREEN_THRESHOLD and nir_mean <= NIR_THRESHOLD and swir_mean <= SWIR_THRESHOLD):
                df.at[idx, "b2_snow_signature"] = 1
            else:
                df.at[idx, "b2_snow_signature"] = 0
        else:
            df.at[idx, "b2_snow_signature"] = 1

        # ----------- Check 3: Non-snow Signature (b3) -----
        if label <= 1:
            ratio_invalid = compute_non_snow_ratio(slice_path)
            df.at[idx, "b3_non_snow_ratio"] = ratio_invalid
            df.at[idx, "b3_non_snow"] = 0 if ratio_invalid > NON_SNOW_RATIO_THRESH else 1
        else:
            df.at[idx, "b3_non_snow_ratio"] = np.nan
            df.at[idx, "b3_non_snow"] = 1

    df.to_excel(output_excel, index=False)
    print(f"Processing completed. Output saved to: {output_excel}")
    print(f"Total time elapsed: {time.time() - start_time:.2f} seconds")

if __name__ == "__main__":
    process_slices(EXCEL_INPUT, SLICE_FOLDER, EXCEL_OUTPUT)
