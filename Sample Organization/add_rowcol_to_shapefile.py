# -*- coding: utf-8 -*-
"""
Script: add_rowcol_to_shapefile.py

Purpose:
    Add a 'rowcol' field to a shapefile with the format rXXXcYYY
    (rows from bottom to top, columns from left to right, 3-digit zero-padded).

Features:
    - Automatically detects input CRS; if geographic (lat/lon), selects an appropriate UTM CRS
      based on the data center longitude.
    - Computes centroids in projected CRS and estimates cell size to calculate row/column indices.
    - Displays progress using tqdm and logs start/end time.
    - Supports automatic backup of the original shapefile (including all associated files).

Dependencies:
    geopandas, pyproj, shapely, numpy, tqdm
"""

import os
import time
import glob
import shutil
from datetime import datetime

import geopandas as gpd
import numpy as np
from tqdm import tqdm

# ========================== User Parameters ==========================
INPUT_SHP = r"./data/CN.shp"   # Input shapefile
OUTPUT_SHP = INPUT_SHP                # Output path (if same as input, original will be backed up)
TARGET_CRS = "EPSG:4326"             # Specify projected CRS (e.g., "EPSG:32648"); None = auto select
MAKE_BACKUP = True                    # Backup original file before overwriting
ROUND_DIGITS = 6                      # Rounding digits for coordinate uniqueness
# ====================================================================


def auto_select_utm_epsg(gdf):
    minx, miny, maxx, maxy = gdf.total_bounds
    center_lon = (minx + maxx) / 2.0
    center_lat = (miny + maxy) / 2.0
    zone = int((center_lon + 180) / 6) + 1
    epsg = 32600 + zone if center_lat >= 0 else 32700 + zone
    return f"EPSG:{epsg}"


def backup_shapefile(shp_path):
    """
    Backup all associated shapefile files (.shp, .shx, .dbf, .prj, .cpg, etc.) 
    to a timestamped backup folder.

    Args:
        shp_path (str): Path to the shapefile.
    """
    base = os.path.splitext(shp_path)[0]
    folder = os.path.dirname(shp_path) or "."
    basename = os.path.basename(base)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    backup_dir = os.path.join(folder, f"{basename}_backup_{timestamp}")
    os.makedirs(backup_dir, exist_ok=True)

    pattern = base + ".*"
    files = glob.glob(pattern)
    for f in files:
        try:
            shutil.copy(f, backup_dir)
        except Exception:
            pass
    print(f"Original files backed up to: {backup_dir}")


def estimate_cell_size(coords, round_digits=6):
    """
    Estimate grid cell size along a single axis using the median difference of unique coordinates.

    Args:
        coords (np.ndarray): Array of coordinates (x or y).
        round_digits (int): Decimal places to round coordinates to remove floating-point noise.

    Returns:
        float or None: Estimated cell size; None if cannot estimate.
    """
    uniq = np.unique(np.round(coords, round_digits))
    if uniq.size <= 1:
        return None
    diffs = np.diff(uniq)
    positive = diffs[diffs > 0]
    if positive.size == 0:
        return None
    return float(np.median(positive))


def add_rowcol_field(input_shp, output_shp, target_crs=None, make_backup=True, round_digits=6):
    """
    Add 'rowcol' field to a shapefile based on centroid coordinates.

    Args:
        input_shp (str): Path to input shapefile.
        output_shp (str): Path to output shapefile.
        target_crs (str or None): Target projection CRS. If None, auto select UTM.
        make_backup (bool): Whether to backup original shapefile.
        round_digits (int): Decimal rounding for coordinate uniqueness.
    """
    t0 = time.time()
    print("Start time:", time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(t0)))
    print("Reading shapefile:", input_shp)

    # Read shapefile
    gdf = gpd.read_file(input_shp)
    if gdf.empty:
        raise ValueError("Empty layer. Please check the input shapefile.")

    orig_crs = gdf.crs
    print("Original CRS:", orig_crs)

    if orig_crs is None:
        print("Warning: CRS is undefined. Assuming EPSG:4326 (WGS84).")
        gdf = gdf.set_crs("EPSG:4326")
        orig_crs = gdf.crs

    # Determine projected CRS for centroid calculation
    if target_crs:
        chosen_crs = target_crs
        print(f"Using user-specified CRS: {chosen_crs}")
    else:
        try:
            is_geographic = gdf.crs.is_geographic
        except Exception:
            is_geographic = True

        if is_geographic:
            chosen_crs = auto_select_utm_epsg(gdf)
            print(f"Geographic CRS detected. Auto-selected UTM CRS: {chosen_crs}")
        else:
            chosen_crs = orig_crs
            print("Projected CRS detected. Using original CRS for centroid calculation.")

    # Reproject if necessary
    if str(chosen_crs) != str(orig_crs):
        print("Reprojecting to:", chosen_crs)
        gdf_proj = gdf.to_crs(chosen_crs)
    else:
        gdf_proj = gdf.copy()

    # Compute centroids
    print("Computing centroids...")
    centroids = gdf_proj.geometry.centroid
    xs = centroids.x.values
    ys = centroids.y.values

    # Estimate cell size
    print("Estimating grid cell size...")
    cell_x = estimate_cell_size(xs, round_digits=round_digits)
    cell_y = estimate_cell_size(ys, round_digits=round_digits)

    # Fallback if estimation fails
    if cell_x is None or cell_y is None:
        print("Cell size estimation failed. Using fallback values (min non-zero diff or 1.0).")
        if cell_x is None:
            uniq_x = np.unique(np.round(xs, round_digits))
            diffs_x = np.diff(uniq_x)
            pos = diffs_x[diffs_x > 0]
            cell_x = float(np.min(pos)) if pos.size > 0 else 1.0
        if cell_y is None:
            uniq_y = np.unique(np.round(ys, round_digits))
            diffs_y = np.diff(uniq_y)
            pos = diffs_y[diffs_y > 0]
            cell_y = float(np.min(pos)) if pos.size > 0 else 1.0

    print(f"Estimated cell sizes: cell_x = {cell_x}, cell_y = {cell_y}")

    # Compute row/column indices
    x_min = float(np.min(xs))
    y_min = float(np.min(ys))

    print("Generating row/column indices...")
    col_idx = np.rint((xs - x_min) / cell_x).astype(int) + 1
    row_idx = np.rint((ys - y_min) / cell_y).astype(int) + 1
    col_idx[col_idx < 1] = 1
    row_idx[row_idx < 1] = 1

    # Format as rXXXcYYY strings
    print("Formatting 'rowcol' field...")
    rowcol_list = [f"r{r:02d}c{c:02d}" for r, c in tqdm(zip(row_idx, col_idx),
                                                          desc="Generating rowcol",
                                                          total=len(col_idx),
                                                          ncols=80)]

    # Assign to original GeoDataFrame
    gdf = gdf.copy()
    gdf["rowcol"] = rowcol_list

    # Backup if needed
    if make_backup and os.path.abspath(output_shp) == os.path.abspath(input_shp):
        try:
            backup_shapefile(input_shp)
        except Exception as e:
            print("Backup failed (non-critical):", e)

    # Ensure output directory exists
    out_dir = os.path.dirname(output_shp)
    if out_dir and not os.path.exists(out_dir):
        os.makedirs(out_dir, exist_ok=True)

    # Save shapefile
    print("Saving output to:", output_shp)
    gdf.to_file(output_shp, driver="ESRI Shapefile", encoding="utf-8")

    t1 = time.time()
    print("Finished at:", time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(t1)))
    print(f"Total elapsed time: {t1 - t0:.2f} seconds")


if __name__ == "__main__":
    try:
        add_rowcol_field(
            input_shp=INPUT_SHP,
            output_shp=OUTPUT_SHP,
            target_crs=TARGET_CRS,
            make_backup=MAKE_BACKUP,
            round_digits=ROUND_DIGITS,
        )
    except Exception as e:
        print("Error encountered:", e)
