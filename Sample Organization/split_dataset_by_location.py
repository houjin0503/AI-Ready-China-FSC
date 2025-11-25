#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Script for organizing Landsat/FSC slices based on fid (rowcol) mapping.

This script reads a fid-to-dataset type mapping from an Excel file and 
copies all .tif images from an input directory to an output directory 
organized by dataset type (Training, Validation, Testing) and snow season.

Directory structure:
Input:
    INPUT_ROOT/
        ├─ 2000/
        │    ├─ FSC/
        │    └─ Slice/
        ├─ 2001/
        └─ ...
Output:
    OUTPUT_ROOT/
        ├─ Training/
        │    ├─ 2000-2001/
        │    │    ├─ FSC/
        │    │    └─ Slice/
        ├─ Validation/
        └─ Testing/
"""

import os
import re
import shutil
import time
import pandas as pd
from tqdm import tqdm

# ======================== Configuration ========================
INPUT_ROOT = r".\NE-IM"        # Input root directory
EXCEL_PATH = r".\fid_mapping.xlsx"  # fid-to-dataset mapping Excel
OUTPUT_ROOT = r".\NE-IM"          # Output root directory

# Regex pattern to extract rowcol from filenames
FILENAME_PATTERN = re.compile(
    r"^\d{8}_([a-z]\d+[a-z]\d+)_\d+(?:_FSC)?\.tif$", re.IGNORECASE
)

# Mapping from dataset type in Excel to output folder names
DATA_TYPE_MAP = {
    "train": "Training",
    "valid": "Validation",
    "test": "Testing"
}
# ===============================================================


def load_fid_mapping(excel_path: str) -> dict:
    """
    Load fid (rowcol) to dataset type mapping from Excel.

    Args:
        excel_path: Path to the Excel file.

    Returns:
        Dictionary mapping rowcol to dataset type.
    """
    df = pd.read_excel(excel_path, dtype={"rowcol": str, "data_type": str})
    df["data_type"] = df["data_type"].str.lower().str.strip()
    return dict(zip(df["rowcol"], df["data_type"]))


def collect_all_tif_files(root_dir: str) -> list:
    """
    Recursively collect all .tif files in a directory.

    Args:
        root_dir: Root directory to search.

    Returns:
        List of full paths to .tif files.
    """
    tif_files = []
    for root, _, files in os.walk(root_dir):
        for file in files:
            if file.lower().endswith(".tif"):
                tif_files.append(os.path.join(root, file))
    return tif_files


def parse_rowcol_from_filename(filename: str) -> str:
    """
    Extract rowcol identifier from filename using regex.

    Args:
        filename: Filename string.

    Returns:
        Extracted rowcol string or None if pattern not matched.
    """
    match = FILENAME_PATTERN.match(os.path.basename(filename))
    return match.group(1) if match else None


def get_season_range(season_folder_name: str) -> str:
    """
    Convert season folder name (e.g., '2000') to season range (e.g., '2000-2001').

    Args:
        season_folder_name: Season folder name as string.

    Returns:
        Season range string.
    """
    try:
        start_year = int(season_folder_name)
        return f"{start_year}-{start_year + 1}"
    except ValueError:
        return season_folder_name


def copy_files(file_list: list, fid_map: dict, input_root: str, output_root: str):
    """
    Copy files to output folders based on rowcol -> dataset type mapping.

    Output directory structure: {dataset_type}/{season_range}/{data_type}/filename

    Args:
        file_list: List of all input file paths.
        fid_map: Dictionary mapping rowcol to dataset type.
        input_root: Input root directory.
        output_root: Output root directory.
    """
    for file_path in tqdm(file_list, desc="Copying files", ncols=80):
        rowcol = parse_rowcol_from_filename(file_path)
        if not rowcol or rowcol not in fid_map:
            continue

        data_type = fid_map[rowcol]
        if data_type not in DATA_TYPE_MAP:
            continue

        # Map to output folder name
        dataset_folder = DATA_TYPE_MAP[data_type]

        # Extract relative path components
        rel_path = os.path.relpath(file_path, input_root)
        parts = rel_path.split(os.sep)
        if len(parts) < 3:
            continue  # Ensure structure is {season}/{data_type}/filename

        season_folder = parts[0]       # e.g., "2000"
        data_type_name = parts[1]      # "FSC" or "Slice"
        filename = parts[-1]

        # Generate season range folder
        season_range = get_season_range(season_folder)

        # Construct target path
        target_dir = os.path.join(output_root, dataset_folder, season_range, data_type_name)
        os.makedirs(target_dir, exist_ok=True)
        target_path = os.path.join(target_dir, filename)

        shutil.copy2(file_path, target_path)


def main():
    start_time = time.time()
    print(f"Script started: {time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(start_time))}\n")

    # Load fid mapping
    print("1. Loading fid-to-dataset mapping ...")
    fid_map = load_fid_mapping(EXCEL_PATH)
    print(f"   Total mapping entries: {len(fid_map)}")

    # Collect all tif files
    print("2. Collecting all .tif files ...")
    all_files = collect_all_tif_files(INPUT_ROOT)
    print(f"   Total files found: {len(all_files)}")

    # Copy files according to mapping
    print("3. Copying files to output directories ...")
    copy_files(all_files, fid_map, INPUT_ROOT, OUTPUT_ROOT)

    end_time = time.time()
    print(f"\nScript finished: {time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(end_time))}")
    print(f"Total time elapsed: {end_time - start_time:.2f} seconds")
    print(f"Output files saved to: {OUTPUT_ROOT}")


if __name__ == "__main__":
    main()
