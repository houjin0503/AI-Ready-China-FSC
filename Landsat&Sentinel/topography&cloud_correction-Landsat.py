# -*- coding: utf-8 -*-
"""
Python version of Landsat terrain correction + CFMask cloud masking
Dependencies: rasterio, numpy, scipy
"""

import os
import numpy as np
import rasterio
from rasterio.enums import Resampling
from scipy import stats

# ===============================
# Configuration
# ===============================
input_folder = r"E:\Landsat"
output_folder = r"E:\Landsat_cor"
dem_path = r"E:\CN-DEM.tif"
bands_to_correct = ['B2', 'B4', 'B5']  # Landsat bands
scale_factor = 0.0000275
add_offset = -0.2

# ===============================
# Utility functions
# ===============================

def read_raster(raster_path):
    with rasterio.open(raster_path) as src:
        data = src.read()
        profile = src.profile
    return data, profile

def write_raster(data, profile, output_path):
    with rasterio.open(output_path, 'w', **profile) as dst:
        dst.write(data)

def compute_slope_aspect(dem):
    """
    Compute slope and aspect in radians
    """
    x, y = np.gradient(dem, 30)  # assuming 30 m resolution
    slope = np.arctan(np.sqrt(x**2 + y**2))
    aspect = np.arctan2(-x, y)
    aspect = np.where(aspect < 0, 2*np.pi + aspect, aspect)
    return slope, aspect

def terrain_correction(band, cos_i):
    """
    Apply C-correction for a single band
    """
    valid_mask = cos_i > 0.5
    band_valid = band[valid_mask]
    cos_i_valid = cos_i[valid_mask]

    if band_valid.size == 0:
        return band

    # Linear regression band = a*cos_i + b
    slope, intercept, _, _, _ = stats.linregress(cos_i_valid.flatten(), band_valid.flatten())
    C = intercept / slope if abs(slope) > 1e-6 else 0

    correction_factor = (np.cos(sun_zenith) + C) / (cos_i + C)
    correction_factor = np.minimum(correction_factor, 2.0)

    band_corr = band * correction_factor
    # Apply scaling
    band_corr_scaled = band_corr * scale_factor + add_offset
    return band_corr_scaled

def cfmask_mask(image_data, qa_data):
    """
    Apply CFMask cloud/shadow fill mask (QA_PIXEL bits 0-4)
    """
    qa_mask = ((qa_data & int('11111', 2)) == 0)  # bits 0-4 are 0 for clear
    masked_data = np.where(qa_mask, image_data, np.nan)
    return masked_data

# ===============================
# Main processing loop
# ===============================

# Read DEM
dem_data, dem_profile = read_raster(dem_path)
slope, aspect = compute_slope_aspect(dem_data)

# Example: process all images in folder
for file_name in os.listdir(input_folder):
    if not file_name.endswith('.tif'):
        continue

    input_path = os.path.join(input_folder, file_name)
    image_data, profile = read_raster(input_path)

    # Assuming band order: [SR_B2, SR_B3, SR_B4, ... , QA_PIXEL last]
    # Adjust index if needed
    qa_data = image_data[-1]  # last band as QA_PIXEL
    sun_elevation = profile.get('SUN_ELEVATION', 45.0)  # default 45 deg if not stored
    sun_zenith = np.deg2rad(90.0 - sun_elevation)
    
    # Compute local incidence angle cos(i)
    cos_i = np.cos(slope) * np.cos(sun_zenith) + np.sin(slope) * np.sin(sun_zenith) * np.cos(aspect - 0)

    # Terrain correction + scaling for each band
    corrected_bands = []
    for idx, band_name in enumerate(bands_to_correct):
        band = image_data[idx]
        band_corr_scaled = terrain_correction(band, cos_i)
        corrected_bands.append(band_corr_scaled)

    corrected_bands = np.array(corrected_bands)

    # Apply CFMask
    corrected_bands_masked = cfmask_mask(corrected_bands, qa_data)

    # Save output
    profile.update(dtype=rasterio.float32, count=len(bands_to_correct))
    output_path = os.path.join(output_folder, file_name)
    write_raster(corrected_bands_masked.astype(np.float32), profile, output_path)

    print(f"Processed {file_name}")

print("Processing finished.")
