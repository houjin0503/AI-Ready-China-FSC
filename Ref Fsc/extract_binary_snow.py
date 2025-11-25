# -*- coding: utf-8 -*-
"""
Snow Mask Extraction Script from Landsat SR Imagery

This script reads Landsat surface reflectance bands (Green, NIR, SWIR),
computes the Normalized Difference Snow Index (NDSI), generates
a binary snow mask (0 = no snow, 1 = snow), and reprojects
the output to EPSG:4326 (WGS84).

Dependencies:
    - numpy
    - rasterio
    - os
"""

import os
import numpy as np
import rasterio
from rasterio.warp import calculate_default_transform, reproject, Resampling

def read_band(image_path: str, band_index: int):
    """
    Read a single band from a raster file.

    Args:
        image_path (str): Path to the input raster image.
        band_index (int): 1-based index of the band to read.

    Returns:
        tuple: (band_data as numpy array, raster profile)
    """
    with rasterio.open(image_path) as src:
        band_data = src.read(band_index)
        profile = src.profile
    return band_data, profile

def compute_ndsi(green_band: np.ndarray, swir_band: np.ndarray) -> np.ndarray:
    """
    Compute Normalized Difference Snow Index (NDSI).

    NDSI = (Green - SWIR) / (Green + SWIR)

    Args:
        green_band (np.ndarray): Green band array.
        swir_band (np.ndarray): SWIR band array.

    Returns:
        np.ndarray: NDSI array.
    """
    np.seterr(divide='ignore', invalid='ignore')
    denominator = green_band + swir_band
    ndsi = (green_band - swir_band) / denominator
    ndsi = np.nan_to_num(ndsi, nan=0.0)
    return ndsi

def reproject_to_epsg4326(src_array: np.ndarray, src_profile: dict) -> tuple:
    """
    Reproject raster array to EPSG:4326.

    Args:
        src_array (np.ndarray): Input raster array.
        src_profile (dict): Raster profile.

    Returns:
        tuple: (reprojected_array, updated_profile)
    """
    dst_crs = 'EPSG:4326'
    transform, width, height = calculate_default_transform(
        src_profile['crs'], dst_crs, src_profile['width'], src_profile['height'], *src_profile['transform'][2:4]
    )
    dst_array = np.zeros((height, width), dtype=np.float32)
    dst_profile = src_profile.copy()
    dst_profile.update({
        'crs': dst_crs,
        'transform': transform,
        'width': width,
        'height': height
    })

    reproject(
        source=src_array,
        destination=dst_array,
        src_transform=src_profile['transform'],
        src_crs=src_profile['crs'],
        dst_transform=transform,
        dst_crs=dst_crs,
        resampling=Resampling.nearest
    )

    return dst_array, dst_profile

def extract_snow_mask(image_path: str, green_idx=3, nir_idx=5, swir_idx=6, output_path: str = None) -> np.ndarray:
    """
    Extract binary snow mask from a Landsat image and reproject to EPSG:4326.
    """
    green_band, profile = read_band(image_path, green_idx)
    nir_band, _ = read_band(image_path, nir_idx)
    swir_band, _ = read_band(image_path, swir_idx)

    # Compute NDSI
    ndsi = compute_ndsi(green_band, swir_band)

    # Apply threshold conditions to generate snow mask
    snow_condition = (ndsi >= 0.4) & (nir_band > 0.11)
    snow_mask = np.zeros_like(green_band, dtype=np.float32)
    snow_mask[snow_condition] = 1.0

    # Reproject snow mask to EPSG:4326
    snow_mask_reprojected, reprojected_profile = reproject_to_epsg4326(snow_mask, profile)

    # Save snow mask if output path is provided
    if output_path:
        reprojected_profile.update(dtype=rasterio.float32, count=1, compress='lzw')
        with rasterio.open(output_path, 'w', **reprojected_profile) as dst:
            dst.write(snow_mask_reprojected, 1)

    return snow_mask_reprojected

def batch_process_snow_masks(input_folder: str, output_folder: str, green_idx=3, nir_idx=5, swir_idx=6):
    """
    Batch process all .tif images in a folder to extract snow masks
    and reproject outputs to EPSG:4326.

    Args:
        input_folder (str): Folder containing input images.
        output_folder (str): Folder to save output snow masks.
        green_idx (int): Green band index.
        nir_idx (int): NIR band index.
        swir_idx (int): SWIR band index.
    """
    os.makedirs(output_folder, exist_ok=True)

    for file_name in os.listdir(input_folder):
        if file_name.lower().endswith(".tif"):
            input_path = os.path.join(input_folder, file_name)
            output_path = os.path.join(output_folder, file_name.replace(".tif", "_snowmask.tif"))
            extract_snow_mask(input_path, green_idx, nir_idx, swir_idx, output_path)
            print(f"Processed snow mask: {file_name}")

# ======================
# Example usage
# ======================
if __name__ == "__main__":
    INPUT_FOLDER = r"G:\Landsat"
    OUTPUT_FOLDER = r"G:\snowmask"

    batch_process_snow_masks(INPUT_FOLDER, OUTPUT_FOLDER)
