# -*- coding: utf-8 -*-
"""
LST Quality Check for Remote Sensing Slices

This script reads an input Excel file and corresponding slice TIFF images,
computes mean values for DEM (band 3) and LST (band 9), and generates a
new column 'c_LST' based on predefined rules.
"""

import os
import time
import numpy as np
import pandas as pd
import rasterio
from tqdm import tqdm

# ===================== Configuration =====================
SLICE_DIR = r"G:\samples\fusion_slice"
INPUT_EXCEL = r"G:\samples\quality_control\01-quality_control-b.xlsx"
OUTPUT_EXCEL = r"G:\samples\quality_control\02-quality_control-c.xlsx"

DEM_BAND = 3        # DEM band index (1-based)
LST_BAND = 9        # LST band index (1-based)
BASE_LST_THRESHOLD = 278
DEM_INTERVAL = 1000  # DEM interval in meters
LST_INCREMENT = 2    # LST threshold increment per DEM interval
# =========================================================

def read_band_mean(filepath, band_index):
    """
    Compute the mean value of a specified band from a TIFF slice.
    
    Parameters:
        filepath (str): Path to the slice TIFF file.
        band_index (int): 1-based index of the band to read.
    
    Returns:
        float: Mean value of the band, excluding nodata.
    """
    with rasterio.open(filepath) as src:
        band_data = src.read(band_index).astype(float)
        nodata_val = src.nodata
        if nodata_val is not None:
            band_data[band_data == nodata_val] = np.nan
    return float(np.nanmean(band_data))

def compute_c_lst(dem_mean, lst_mean, label, r_val):
    """
    Compute the c_LST value based on DEM mean, LST mean, label, and r_val.
    
    Parameters:
        dem_mean (float): Mean DEM value.
        lst_mean (float): Mean LST value.
        label (int): Label of the slice.
        r_val (int or float): r>=0.5 value (1 or 0).
    
    Returns:
        int or float: Computed c_LST (0, 1, or NaN)
    """
    if r_val != 1:
        return np.nan
    
    if label >= 5:
        # Adjust LST threshold based on DEM elevation
        lst_threshold = BASE_LST_THRESHOLD + int(dem_mean // DEM_INTERVAL) * LST_INCREMENT
        if dem_mean < 1000 and lst_mean > BASE_LST_THRESHOLD:
            return 0
        elif lst_mean > lst_threshold:
            return 0
        else:
            return 1
    elif label < 5:
        return 1
    else:
        return np.nan

def main():
    """Main processing function."""
    start_time = time.time()
    print("Starting LST quality check...")

    # Load Excel
    df = pd.read_excel(INPUT_EXCEL)

    # Initialize new columns
    df["DEM_mean"] = np.nan
    df["LST_mean"] = np.nan
    df["c_LST"] = np.nan

    # Iterate over rows
    for idx, row in tqdm(df.iterrows(), total=len(df), desc="Processing slices"):
        date, fid, label, r_val = row["date"], str(row["fid"]), int(row["label"]), row.get("r>=0.5", 1)
        slice_filename = f"{date}_{fid}_{label}_slice.tif"
        slice_path = os.path.join(SLICE_DIR, slice_filename)

        if not os.path.exists(slice_path):
            print(f"File not found: {slice_path}")
            continue

        try:
            dem_mean = read_band_mean(slice_path, DEM_BAND)
            lst_mean = read_band_mean(slice_path, LST_BAND)

            df.at[idx, "DEM_mean"] = round(dem_mean, 2)
            df.at[idx, "LST_mean"] = round(lst_mean, 2)

            c_lst_value = compute_c_lst(dem_mean, lst_mean, label, r_val)
            df.at[idx, "c_LST"] = c_lst_value

        except Exception as e:
            print(f"❌ Failed to process {slice_path}: {e}")

    # Save results
    df.to_excel(OUTPUT_EXCEL, index=False)

    print(f"LST quality check completed. Results saved to: {OUTPUT_EXCEL}")
    print(f"Total elapsed time: {time.time() - start_time:.2f} seconds")

if __name__ == "__main__":
    main()
