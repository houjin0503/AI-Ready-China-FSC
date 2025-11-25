# -*- coding: utf-8 -*-
"""
Sentinel-2 Terrain Correction + Cloud/Shadow Masking (using SCL)
Dependencies: rasterio, numpy, scipy
"""

import os
import numpy as np
import rasterio
from scipy import stats

# ===============================
# Configuration
# ===============================
input_folder = r"E:\Sentinel2"  
dem_path = r"E:\CN-DEM.tif"        
output_folder = r"E:\Sentinel2_cor"    
bands_to_correct = ['B3', 'B8', 'B11']  
scale_factor = 0.0001                   
cos_i_threshold = 0.5                    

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

def compute_slope_aspect(dem):
    """Compute slope and aspect in radians"""
    x, y = np.gradient(dem, 30)  
    slope = np.arctan(np.sqrt(x**2 + y**2))
    aspect = np.arctan2(-x, y)
    aspect = np.where(aspect < 0, 2*np.pi + aspect, aspect)
    return slope, aspect

def terrain_correction(band, cos_i, sun_zenith):
    """C-correction and scaling for a single band"""
    valid_mask = cos_i > cos_i_threshold
    band_valid = band[valid_mask]
    cos_i_valid = cos_i[valid_mask]

    if band_valid.size == 0:
        return band * scale_factor  # no correction if no valid pixels

    slope, intercept, _, _, _ = stats.linregress(cos_i_valid.flatten(), band_valid.flatten())
    C = intercept / slope if abs(slope) > 1e-6 else 0
    correction_factor = (np.cos(sun_zenith) + C) / (cos_i + C)
    correction_factor = np.minimum(correction_factor, 2.0)
    band_corr = band * correction_factor
    return band_corr * scale_factor

def cloud_shadow_mask_from_scl(scl):
    """
    SCL-based cloud and shadow mask
    Shadow: SCL == 3
    Clouds: SCL == 9, 10, 11, 12
    """
    return np.isin(scl, [3, 9, 10, 11, 12])

# ===============================
# Main processing
# ===============================

# Read DEM and compute slope/aspect
dem_data, dem_profile = read_raster(dem_path)
slope, aspect = compute_slope_aspect(dem_data)

# Iterate over all Sentinel-2 scenes
for scene in os.listdir(input_folder):
    scene_path = os.path.join(input_folder, scene)
    if not os.path.isdir(scene_path):
        continue

    # Paths for bands and SCL
    bands_file = os.path.join(scene_path, "BANDS.tif")  
    scl_file = os.path.join(scene_path, "SCL.tif")      

    # Read image bands and SCL
    bands_data, bands_profile = read_raster(bands_file)
    scl_data, _ = read_raster(scl_file)

    # Read sun angles from metadata (example: 45 deg zenith)
    sun_zenith_deg = 45.0
    sun_zenith = np.deg2rad(sun_zenith_deg)

    # Compute local incidence angle cos(i)
    cos_i = np.cos(slope) * np.cos(sun_zenith) + np.sin(slope) * np.sin(sun_zenith) * np.cos(aspect - 0)

    # Terrain correction + scaling
    corrected_bands = np.zeros_like(bands_data, dtype=np.float32)
    for idx, band_name in enumerate(bands_to_correct):
        band_idx = idx  
        corrected_bands[band_idx] = terrain_correction(bands_data[band_idx], cos_i, sun_zenith)

    # Cloud and shadow masking using SCL
    mask = ~cloud_shadow_mask_from_scl(scl_data)
    corrected_bands_masked = np.where(mask, corrected_bands, np.nan)

    # Save output
    output_path = os.path.join(output_folder, f"{scene}_corrected.tif")
    bands_profile.update(dtype=rasterio.float32)
    write_raster(corrected_bands_masked.astype(np.float32), bands_profile, output_path)

    print(f"Processed scene: {scene}")

print("All scenes processed successfully.")
