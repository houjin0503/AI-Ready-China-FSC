# -*- coding: utf-8 -*-
"""
Batch Reprojection and Resampling for TRIMS Terra LST Daily Single-Band Images

This script performs batch reprojection and resampling of TRIMS Terra LST daily images
to EPSG:4326 with a fixed resolution of 0.005°. Only months 1, 2, 3, 10, 11, and 12
are processed. The output preserves the input year directory structure.

Dependencies:
    - gdal
    - tqdm
"""

import os
import time
import datetime
from tqdm import tqdm
from concurrent.futures import ProcessPoolExecutor, as_completed
from osgeo import gdal

# ======================== CONFIGURATION ========================
INPUT_ROOT = r"I:\auxiliary data\TRIMS_LST_Terra"   # Input root directory
OUTPUT_ROOT = r"I:\auxiliary data\CN_TRIMS_LST_Terra"  # Output root directory
TARGET_EPSG = "EPSG:4326"       # Target CRS
TARGET_RES = 0.005              # Target pixel resolution in degrees
MAX_WORKERS = 4                 # Number of parallel processes
# ===============================================================

gdal.UseExceptions()  # Enable GDAL exceptions for error handling


def doy_to_month(year: int, doy: int) -> int:
    """Convert day-of-year (DOY) to month."""
    date_obj = datetime.datetime(year, 1, 1) + datetime.timedelta(doy - 1)
    return date_obj.month


def is_required_month(filename: str) -> bool:
    """
    Check if the file belongs to the required months: Jan, Feb, Mar, Oct, Nov, Dec.
    Filename format: TRIMS_Terra{julian}D.tif (julian: YYYYDDD)
    """
    if not filename.startswith("TRIMS_Terra") or not filename.endswith("D.tif"):
        return False
    try:
        julian = filename.replace("TRIMS_Terra", "").replace("D.tif", "")
        if len(julian) != 7:
            return False
        year = int(julian[:4])
        doy = int(julian[4:])
        month = doy_to_month(year, doy)
        return month in {1, 2, 3, 10, 11, 12}
    except Exception:
        return False


def resample_and_reproject(in_file: str, out_file: str) -> str:
    """
    Reproject and resample input raster to EPSG:4326 and fixed resolution.
    Uses bilinear interpolation.
    """
    try:
        gdal.Warp(
            out_file,
            in_file,
            format="GTiff",
            dstSRS=TARGET_EPSG,
            xRes=TARGET_RES,
            yRes=TARGET_RES,
            resampleAlg="bilinear",
            targetAlignedPixels=True
        )
        return out_file
    except Exception as e:
        return f"Failed: {in_file} -> {e}"


def collect_tasks_for_year(year: str):
    """
    Collect all processing tasks for a given year.
    Only include required months and files not already processed.
    """
    tasks = []
    day_dir = os.path.join(INPUT_ROOT, year, "DAY")
    if not os.path.isdir(day_dir):
        return tasks

    out_year_dir = os.path.join(OUTPUT_ROOT, year)
    os.makedirs(out_year_dir, exist_ok=True)

    for fname in os.listdir(day_dir):
        if fname.lower().endswith(".tif") and is_required_month(fname):
            in_file = os.path.join(day_dir, fname)
            out_file = os.path.join(out_year_dir, fname)
            if not os.path.exists(out_file):  # Skip already processed files
                tasks.append((in_file, out_file))
    return tasks


def process_year(year: str):
    """
    Process all files for a given year with multi-processing and tqdm.
    """
    tasks = collect_tasks_for_year(year)
    if not tasks:
        print(f"{year}: No files to process or no matching months.")
        return

    with ProcessPoolExecutor(max_workers=MAX_WORKERS) as executor:
        futures = [executor.submit(resample_and_reproject, in_f, out_f) for in_f, out_f in tasks]
        for _ in tqdm(as_completed(futures), total=len(futures), desc=f"{year} Processing"):
            pass  # Optional: _.result() to debug


def main():
    start_time = time.time()
    print("Program start time:", time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(start_time)))

    years = [y for y in os.listdir(INPUT_ROOT) if os.path.isdir(os.path.join(INPUT_ROOT, y))]
    years.sort()

    for year in years:
        process_year(year)

    end_time = time.time()
    print("Program end time:", time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(end_time)))
    print(f"Total elapsed time: {(end_time - start_time)/60:.2f} minutes")


if __name__ == "__main__":
    main()
        