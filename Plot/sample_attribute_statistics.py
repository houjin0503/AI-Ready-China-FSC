#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
This script computes approximate kernel density distributions (KDE approximation)
for multiple remote-sensing attributes using histogram-based estimation.

Main features:
    1. For each of the 20 attribute bands, collect valid pixel values and compute
       histogram-based KDE approximation.
    2. Parallel processing across bands using ProcessPoolExecutor.
    3. Save KDE results for each band as a separate sheet in one Excel file.
    4. Display progress using tqdm and report total runtime.
"""

import os
import time
import numpy as np
import pandas as pd
import rasterio
from tqdm import tqdm
from concurrent.futures import ProcessPoolExecutor, as_completed

# ==============================
# Configuration
# ==============================
INPUT_ROOT = r"G:\FSC_sample_repo\Raw\XJ"
OUTPUT_DIR = r"G:\SampleRepo\KDE_Statistics"
EXCEL_NAME = "KDE_Histogram_Statistics.xlsx"
os.makedirs(OUTPUT_DIR, exist_ok=True)

FEATURES = [
    "Lon", "Lat", "Elev", "Aspect", "Slope", "Relief", "Roughness",
    "LC", "LST", "FTC", "DOY", "NDVI", "NDSI",
    "Red", "NIR", "Blue", "Green", "SWIR1", "SWIR2", "SWIR3"
]

GRID_SIZE = 50   # Number of histogram bins (resolution)


# ==============================
# Utility Functions
# ==============================
def collect_band_values(tif_paths, band_idx, band_name):
    """
    Collect valid pixel values for a specific band from all provided TIFF files.

    Parameters
    ----------
    tif_paths : list
        List of TIFF file paths.
    band_idx : int
        1-based band index to extract.
    band_name : str
        Feature name for logging only.

    Returns
    -------
    np.ndarray
        Valid pixel values for this band from all slices.
    """
    values = []

    for tif_path in tif_paths:
        try:
            with rasterio.open(tif_path) as src:
                if src.count < len(FEATURES):
                    continue

                # Read all bands at once
                arr_all = np.array([src.read(i + 1).astype(float) for i in range(len(FEATURES))])
                mask = np.ones(arr_all.shape[1:], dtype=bool)

                # Remove NaN / inf / nodata for all bands
                for i in range(len(FEATURES)):
                    band_data = arr_all[i]
                    band_valid = np.isfinite(band_data)
                    if src.nodata is not None:
                        band_valid &= (band_data != src.nodata)
                    mask &= band_valid

                # Cross-band validity filtering
                dem = arr_all[2]
                mask &= (dem >= -1000) & (dem <= 9000)

                lst = arr_all[8]
                mask &= (lst != 0)

                if np.any(mask):
                    band_values = arr_all[band_idx - 1][mask]
                    values.append(band_values)

        except Exception as e:
            print(f"[ERROR] Failed reading {tif_path} ({band_name}): {e}")

    return np.concatenate(values) if values else np.array([], dtype=float)


def compute_hist_kde(arr, grid_size=GRID_SIZE):
    """
    Compute histogram-based KDE approximation.

    Parameters
    ----------
    arr : np.ndarray
        Valid pixel values for one band.
    grid_size : int
        Number of histogram bins.

    Returns
    -------
    bin_centers : np.ndarray
        Center positions of histogram bins.
    density : np.ndarray
        Normalized density values.
    """
    if arr.size == 0:
        return np.array([]), np.array([])

    hist, edges = np.histogram(arr, bins=grid_size, density=True)
    centers = (edges[:-1] + edges[1:]) / 2
    return centers, hist


def process_band(band_idx, band_name, tif_paths):
    """
    Wrapper for parallel processing of a single band.

    Parameters
    ----------
    band_idx : int
        1-based band index.
    band_name : str
        Feature name.
    tif_paths : list
        All slice TIFF paths.

    Returns
    -------
    (str, DataFrame)
        Band name and KDE results.
    """
    arr = collect_band_values(tif_paths, band_idx, band_name)
    x, y = compute_hist_kde(arr)
    df = pd.DataFrame({"x": x, "density": y})
    return band_name, df


def collect_all_tifs(root_dir):
    """
    Recursively collect all TIFF files under folders named 'Slice'.

    Parameters
    ----------
    root_dir : str

    Returns
    -------
    list[str]
        TIFF paths.
    """
    tif_list = []
    for root, dirs, files in os.walk(root_dir):
        if os.path.basename(root).lower() == "slice":
            for f in files:
                if f.lower().endswith(".tif"):
                    tif_list.append(os.path.join(root, f))
    return tif_list


# ==============================
# Main
# ==============================
def main():
    start_time = time.time()
    print(f"Process started at: {time.strftime('%Y-%m-%d %H:%M:%S')}")

    excel_path = os.path.join(OUTPUT_DIR, EXCEL_NAME)

    # Collect slice TIFFs
    tif_paths = collect_all_tifs(INPUT_ROOT)
    if not tif_paths:
        raise FileNotFoundError(f"No TIFF found under any 'Slice' folder inside: {INPUT_ROOT}")

    print(f"Found {len(tif_paths)} TIFF files.")

    # Parallel KDE computation
    results = {}
    with ProcessPoolExecutor(max_workers=2) as executor:
        futures = {
            executor.submit(process_band, idx + 1, feat, tif_paths): feat
            for idx, feat in enumerate(FEATURES)
        }

        for future in tqdm(as_completed(futures), total=len(futures), desc="Processing bands"):
            band_name, df = future.result()
            results[band_name] = df

    # Save to Excel
    with pd.ExcelWriter(excel_path, engine="openpyxl") as writer:
        for feat in FEATURES:
            df = results.get(feat)
            if df is not None and not df.empty:
                sheet_name = feat[:31]
                df.to_excel(writer, sheet_name=sheet_name, index=False)

    elapsed = time.time() - start_time
    print(f"\nSaved KDE results to: {excel_path}")
    print(f"Total time: {elapsed:.2f} seconds")


if __name__ == "__main__":
    main()
