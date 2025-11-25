# -*- coding: utf-8 -*-
"""
Landsat-7 SLC-off missing stripe filling using focal mean
Dependencies: rasterio, numpy, scipy
"""

import os
import numpy as np
import rasterio
from scipy.ndimage import generic_filter

# ===============================
# Configuration
# ===============================
input_folder = r"E:\Landsat7" 
output_folder = input_folder
bands_to_fill = [B2', 'B4', 'B5']
focal_radius = 1

# ===============================
# Utility functions
# ===============================

def read_raster(path):
    with rasterio.open(path) as src:
        data = src.read()
        profile = src.profile
    return data, profile

def write_raster(data, profile, path):
    with rasterio.open(path, 'w', **profile) as dst:
        dst.write(data)

def focal_mean_fill(band, radius=1):
    """
    Fill missing values (assumed NaN) using neighborhood mean.
    """
    def nanmean_filter(values):
        arr = np.array(values)
        mean = np.nanmean(arr)
        return mean if not np.isnan(mean) else np.nan
    
    size = 2*radius + 1
    filled = generic_filter(band, nanmean_filter, size=size, mode='mirror')
    # Only fill NaNs
    band_filled = np.where(np.isnan(band), filled, band)
    return band_filled

# ===============================
# Main processing
# ===============================

for filename in os.listdir(input_folder):
    if not filename.endswith(".tif"):
        continue
    
    filepath = os.path.join(input_folder, filename)
    data, profile = read_raster(filepath)
    
    filled_data = data.copy()
    for idx, band_name in enumerate(bands_to_fill):
        band = data[idx].astype(np.float32)
        band[band == 0] = np.nan
        filled_band = focal_mean_fill(band, radius=focal_radius)
        filled_data[idx] = filled_band

    output_path = os.path.join(output_folder, filename.replace(".tif", "_filled.tif"))
    write_raster(filled_data, profile, output_path)
    print(f"Processed: {filename}")

print("All Landsat-7 images filled successfully.")
