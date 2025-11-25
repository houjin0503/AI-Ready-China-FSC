# -*- coding: utf-8 -*-
"""
FSC-NDSI Trend Analysis

This script evaluates remote sensing slices to check whether the FSC-NDSI
relationship exhibits significant reversals.

Workflow:
1. For valid slices :
    - Bin valid NDSI pixels into 10 equal intervals.
    - Calculate mean FSC for each bin.
    - Count significant decreases (reversals) in FSC mean.
    - If ≥2 significant reversals (FSC decrease > 10), f1_ndsi_flag = 0.
      Otherwise, f1_ndsi_flag = 1.
2. Outputs:
    - f1_ndsi_reversals: number of significant reversals.
    - f1_ndsi_flag: trend compliance flag (0 = ≥2 reversals, 1 = normal).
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
INPUT_EXCEL = r"G:\samples\quality_control\04-quality_control-e.xlsx"
OUTPUT_EXCEL = r"G:\samples\quality_control\05-quality_control-f.xlsx"

NDSI_BAND = 13
FSC_BAND = 1

BIN_COUNT = 10               # Number of NDSI bins
REVERSAL_THRESHOLD = 10      # FSC decrease threshold for significant reversal
REVERSAL_LIMIT = 2           # Number of reversals to flag trend as abnormal

NUM_WORKERS = 2              # Number of parallel processes
# =========================================================

def read_raster_band(filepath, band_index):
    """Read a raster band and replace nodata values with NaN."""
    with rasterio.open(filepath) as src:
        data = src.read(band_index).astype(float)
        if src.nodata is not None:
            data[data == src.nodata] = np.nan
    return data

def process_row(args):
    """
    Process a single slice to evaluate FSC-NDSI trend.

    Returns:
        idx (int): row index
        reversal_count (int): number of significant reversals
        f1_flag (int): 1 if trend is normal, 0 if ≥2 significant reversals
    """
    idx, row = args

    # Skip if not valid
    if row.get("r>=0.5", 0) != 1:
        return idx, 0, 1

    date, fid, label = str(row["date"]), str(row["fid"]), str(row["label"])
    slice_path = os.path.join(SLICE_DIR, f"{date}_{fid}_{label}_slice.tif")
    fsc_path = os.path.join(FSC_DIR, f"{date}_{fid}_{label}_fsc.tif")

    if not (os.path.exists(slice_path) and os.path.exists(fsc_path)):
        return idx, 0, 1

    try:
        ndsi = read_raster_band(slice_path, NDSI_BAND)
        fsc = read_raster_band(fsc_path, FSC_BAND)

        # Filter valid pixels
        valid_mask = ~np.isnan(ndsi) & ~np.isnan(fsc)
        if np.sum(valid_mask) == 0:
            return idx, 0, 1

        ndsi_valid = ndsi[valid_mask]
        fsc_valid = fsc[valid_mask]

        # Create fixed bins in NDSI range [-1, 1]
        bin_edges = np.linspace(-1, 1, BIN_COUNT + 1)
        bin_indices = np.digitize(ndsi_valid, bin_edges[1:-1], right=True)

        # Compute mean FSC per bin
        bin_means = []
        for b in range(BIN_COUNT):
            mask = bin_indices == b
            if np.sum(mask) == 0:
                bin_means.append(np.nan)
            else:
                bin_means.append(np.nanmean(fsc_valid[mask]))

        # Count significant reversals
        reversal_count = 0
        for i in range(1, BIN_COUNT):
            if np.isnan(bin_means[i-1]) or np.isnan(bin_means[i]):
                continue
            if (bin_means[i-1] - bin_means[i]) > REVERSAL_THRESHOLD:
                reversal_count += 1

        f1_flag = 0 if reversal_count >= REVERSAL_LIMIT else 1
        return idx, reversal_count, f1_flag

    except Exception:
        # Default to normal trend if exception occurs
        return idx, 0, 1

def main():
    start_time = time.time()
    print("FSC-NDSI trend analysis started...")

    df = pd.read_excel(INPUT_EXCEL)
    df["f_ndsi_reversals"] = np.nan
    df["f_ndsi_flag"] = np.nan

    args_list = [(idx, row) for idx, row in df.iterrows()]

    with Pool(processes=NUM_WORKERS) as pool:
        results = list(tqdm(pool.imap(process_row, args_list),
                            total=len(args_list),
                            desc="Processing"))

    # Update DataFrame with results
    for idx, reversal_count, f1_flag in results:
        df.at[idx, "f_ndsi_reversals"] = reversal_count
        df.at[idx, "f_ndsi_flag"] = f1_flag

    df.to_excel(OUTPUT_EXCEL, index=False)
    print(f"Analysis completed. Results saved to: {OUTPUT_EXCEL}")
    print(f"Total time: {time.time() - start_time:.2f} seconds")

if __name__ == "__main__":
    main()
