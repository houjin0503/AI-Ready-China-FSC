#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import time
import glob
from pathlib import Path
import numpy as np
import pandas as pd
import rasterio
from tqdm import tqdm


# ============================================================
#                      User Parameters
# ============================================================

INPUT_DIR = r"E:\sample_selection\2021_snow_season"
OUTPUT_STATS_XLSX = r"E:\sample_selection\2021_snow_season\band_stats.xlsx"
RASTER_EXT = ".tif"


# ============================================================
#                    Raster File Utilities
# ============================================================

def list_rasters(root_dir, ext):
    """Return a list of raster file paths under root_dir (recursive)."""
    root = Path(root_dir)
    return [str(p) for p in root.rglob(f"*{ext}")]


# ============================================================
#              Global Min/Max Computation per Band
# ============================================================

def init_stats(sample_raster):
    """Initialize dicts for global per-band min/max values."""
    with rasterio.open(sample_raster) as src:
        band_count = src.count

    min_val = {i: np.inf for i in range(1, band_count + 1)}
    max_val = {i: -np.inf for i in range(1, band_count + 1)}
    min_file = {i: "" for i in range(1, band_count + 1)}
    max_file = {i: "" for i in range(1, band_count + 1)}
    return min_val, max_val, min_file, max_file


def update_stats(raster_path, min_val, max_val, min_file, max_file):
    """Update global min/max statistics using a single raster."""
    fname = os.path.basename(raster_path)

    with rasterio.open(raster_path) as src:
        nodata = src.nodata

        for b in range(1, src.count + 1):
            data = src.read(b)
            mask = (data != nodata) if nodata is not None else np.ones_like(data, dtype=bool)
            valid = data[mask]

            if valid.size == 0:
                continue

            local_min = float(valid.min())
            local_max = float(valid.max())

            if local_min < min_val[b]:
                min_val[b] = local_min
                min_file[b] = fname

            if local_max > max_val[b]:
                max_val[b] = local_max
                max_file[b] = fname


def save_stats_to_excel(min_val, max_val, min_file, max_file, out_xlsx):
    """Save global per-band statistics to Excel."""
    records = []
    for b in sorted(min_val.keys()):
        records.append({
            "band": b,
            "global_min": min_val[b],
            "global_max": max_val[b],
            "min_file": min_file[b],
            "max_file": max_file[b]
        })

    df = pd.DataFrame(records)
    df.to_excel(out_xlsx, index=False)


# ============================================================
#           In-place Per-band Min-Max Normalization
# ============================================================

def normalize_raster(raster_path, stats):
    """Apply per-band min-max normalization to a raster (in-place)."""
    with rasterio.open(raster_path, "r") as src:
        meta = src.meta.copy()
        data = src.read()  # (bands, H, W)
        descriptions = src.descriptions

    out = np.empty_like(data, dtype=np.float32)

    for i in range(data.shape[0]):
        band_idx = i + 1
        bmin, bmax = stats[band_idx]
        arr = data[i].astype(np.float32)

        # Clip to global range
        arr = np.clip(arr, bmin, bmax)

        # Avoid division by zero
        denom = bmax - bmin if bmax != bmin else 1.0

        out[i] = (arr - bmin) / denom

    # Overwrite original raster
    with rasterio.open(raster_path, "r+") as dst:
        dst.write(out)
        for i, desc in enumerate(descriptions, start=1):
            if desc is not None:
                dst.set_band_description(i, desc)


# ============================================================
#                           Main
# ============================================================

def main():
    t0 = time.time()

    raster_files = list_rasters(INPUT_DIR, RASTER_EXT)
    if not raster_files:
        print("No raster files found.")
        return

    # -------------------- 1. Global statistics --------------------
    min_val, max_val, min_file, max_file = init_stats(raster_files[0])

    for rp in tqdm(raster_files, desc="Computing global min/max"):
        try:
            update_stats(rp, min_val, max_val, min_file, max_file)
        except Exception as e:
            print(f"[Warning] Failed on {rp}: {e}")

    save_stats_to_excel(min_val, max_val, min_file, max_file, OUTPUT_STATS_XLSX)

    # Prepare stats dict for normalization
    stats = {b: (min_val[b], max_val[b]) for b in min_val}

    # -------------------- 2. normalization --------------------
    for rp in tqdm(raster_files, desc="Applying min-max normalization"):
        try:
            normalize_raster(rp, stats)
        except Exception as e:
            print(f"[Warning] Normalization failed for {rp}: {e}")

    print(f"\nCompleted. Total time: {time.time() - t0:.2f} s")
    print(f"Statistics saved to: {OUTPUT_STATS_XLSX}")


if __name__ == "__main__":
    main()
