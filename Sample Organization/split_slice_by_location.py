#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Purpose:
    Split shapefile samples into training, validation, and test sets
    based on their spatial positions.

Strategy:
    1. Sort samples by spatial location: y-coordinate descending (top to bottom),
       then x-coordinate ascending (left to right).
    2. Assign 'data_type' field in a repeating pattern: ["train", "train", "valid", "test"].
    3. Save the output as a new shapefile.

Features:
    - Uses GeoPandas to read and write shapefiles.
    - Automatically adds the 'data_type' field.
    - Tracks runtime using the time module.
    - Code is organized for clarity and maintainability.
"""

import os
import time
import geopandas as gpd

# ========================== User Parameters ==========================
INPUT_SHP = r"./data/CN_merge.shp"                 # Input shapefile path
OUTPUT_SHP = r"./output/CN_with_type.shp"          # Output shapefile path
PATTERN = ["train", "train", "valid", "test"]     # Repeating assignment pattern
# ====================================================================


def main():
    """Main function: read shapefile -> sort spatially -> assign dataset type -> save result"""
    start_time = time.time()
    print(f"Program start time: {time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(start_time))}\n")

    # ---------- 1. Read shapefile ----------
    print("Reading input shapefile...")
    gdf = gpd.read_file(INPUT_SHP)
    if gdf.empty:
        raise ValueError("Input shapefile is empty. Please check the file path or content.")

    # ---------- 2. Compute centroids and sort by spatial position ----------
    print("Computing centroids and sorting spatially (top-to-bottom, left-to-right)...")
    gdf["centroid_x"] = gdf.geometry.centroid.x
    gdf["centroid_y"] = gdf.geometry.centroid.y
    gdf_sorted = gdf.sort_values(
        by=["centroid_y", "centroid_x"],
        ascending=[False, True]
    ).reset_index(drop=True)

    # ---------- 3. Assign dataset type ----------
    print("Assigning dataset type to each sample...")
    gdf_sorted["data_type"] = [PATTERN[i % len(PATTERN)] for i in range(len(gdf_sorted))]

    # ---------- 4. Drop temporary centroid columns ----------
    gdf_sorted = gdf_sorted.drop(columns=["centroid_x", "centroid_y"])

    # ---------- 5. Save output shapefile ----------
    print("Saving output shapefile...")
    os.makedirs(os.path.dirname(OUTPUT_SHP), exist_ok=True)
    gdf_sorted.to_file(OUTPUT_SHP, driver='ESRI Shapefile', encoding='utf-8')

    end_time = time.time()
    print(f"\nProgram end time: {time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(end_time))}")
    print(f"Total runtime: {end_time - start_time:.2f} seconds")
    print(f"Processing completed! Output saved to: {OUTPUT_SHP}")


if __name__ == "__main__":
    main()
