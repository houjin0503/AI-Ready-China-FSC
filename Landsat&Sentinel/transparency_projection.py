#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Batch Reproject Raster Files to EPSG:4326

This script recursively scans a directory for raster files (.tif) and
reprojects each raster to EPSG:4326. The original files are overwritten.

Requirements:
    - gdal
    - tqdm
"""

import os
import glob
from osgeo import gdal
from tqdm import tqdm

# ============================================================
# Configuration
# ============================================================

# Input folder containing raster files
input_folder = r"E:\data"  # Modify this path accordingly

# File extension to process
file_extension = "*.tif"

# Target EPSG code
target_epsg = 4326

# ============================================================
# Functions
# ============================================================

def reproject_raster(input_path, target_epsg):
    """
    Reproject a raster file to a given EPSG and overwrite the original file.

    Parameters:
        input_path (str): Path to the input raster file.
        target_epsg (int): EPSG code to reproject to.
    """
    # Open source raster
    src_ds = gdal.Open(input_path)
    if src_ds is None:
        print(f"Failed to open {input_path}")
        return

    # Get original projection and geotransform
    src_proj = src_ds.GetProjection()
    src_gt = src_ds.GetGeoTransform()

    # Skip if already in target projection
    srs = gdal.osr.SpatialReference()
    srs.ImportFromEPSG(target_epsg)
    target_proj = srs.ExportToWkt()
    if src_proj == target_proj:
        return

    # Define output options for overwrite
    temp_output = input_path + ".tmp.tif"
    gdal.Warp(
        temp_output,
        src_ds,
        dstSRS=f"EPSG:{target_epsg}",
        resampleAlg=gdal.GRA_Bilinear,
        format="GTiff"
    )

    # Replace original file
    os.remove(input_path)
    os.rename(temp_output, input_path)

# ============================================================
# Main Script
# ============================================================

def main():
    # Recursively get all raster files
    raster_files = glob.glob(os.path.join(input_folder, "**", file_extension), recursive=True)

    print(f"Found {len(raster_files)} raster files to process.")

    # Process with progress bar
    for raster_file in tqdm(raster_files, desc="Reprojecting rasters"):
        reproject_raster(raster_file, target_epsg)

    print("All rasters have been reprojected to EPSG:4326.")

if __name__ == "__main__":
    main()
