import os
import glob
import time
from osgeo import gdal
from concurrent.futures import ThreadPoolExecutor, as_completed
from tqdm import tqdm


def merge_rasters(file_list, output_path):
    """
    Build a virtual raster using gdal.BuildVRT and then generate
    the merged raster using gdal.Warp. Overlapping pixels will take the maximum value.
    """
    if not file_list:
        return

    vrt = gdal.BuildVRT("", file_list, options=gdal.BuildVRTOptions(srcNodata="nan"))

    gdal.Warp(
        output_path,
        vrt,
        options=gdal.WarpOptions(
            dstNodata="nan",
            multithread=True,
            creationOptions=["COMPRESS=LZW"],
            resampleAlg="max"
        )
    )


def process_month(subfolder, month, file_list, output_root):
    """
    Group raster files by date (YYYYMMDD), then merge each date separately.
    """
    date_groups = {}

    for filepath in tqdm(file_list, desc=f"Processing {month}", unit="file"):
        filename = os.path.basename(filepath)
        parts = filename.split("_")
        if len(parts) < 2:
            continue

        sensor = parts[0]
        date = parts[1]  # format: YYYYMMDD

        date_groups.setdefault(date, []).append(filepath)

    output_dir = os.path.join(output_root, month)
    os.makedirs(output_dir, exist_ok=True)

    date_items = list(date_groups.items())

    for date, files in tqdm(date_items, desc=f"Merging {month}", unit="date"):
        output_name = f"{sensor}_{date}_mosaic.tif"
        output_path = os.path.join(output_dir, output_name)
        merge_rasters(files, output_path)


def process_subfolder(subfolder, output_folder):
    """
    Group rasters by month (YYYYMM) and process each month independently.
    """
    all_files = glob.glob(os.path.join(subfolder, "*.tif"))
    month_groups = {}

    for filepath in all_files:
        filename = os.path.basename(filepath)
        parts = filename.split("_")
        if len(parts) < 2:
            continue

        date = parts[1]
        month = date[:6]  # YYYYMM

        month_groups.setdefault(month, []).append(filepath)

    for month, file_list in month_groups.items():
        process_month(subfolder, month, file_list, output_folder)


def process_year(year_folder, output_year_folder):
    """
    Process all subfolders inside a given year folder using a thread pool.
    """
    subfolders = [f.path for f in os.scandir(year_folder) if f.is_dir()]
    os.makedirs(output_year_folder, exist_ok=True)

    with ThreadPoolExecutor() as executor:
        futures = []
        for subfolder in subfolders:
            out_dir = os.path.join(output_year_folder, os.path.basename(subfolder) + "_mosaic")
            futures.append(executor.submit(process_subfolder, subfolder, out_dir))

        for _ in as_completed(futures):
            pass  # wait for all tasks to finish


def main(input_folder, output_folder):
    """
    Traverse all year folders in the input directory and process them one by one.
    """
    if not os.path.exists(input_folder):
        raise FileNotFoundError(f"Input folder does not exist: {input_folder}")

    os.makedirs(output_folder, exist_ok=True)

    year_folders = [f.path for f in os.scandir(input_folder) if f.is_dir()]

    for year_folder in year_folders:
        year_name = os.path.basename(year_folder)
        output_year_folder = os.path.join(output_folder, year_name + "_mosaic")
        process_year(year_folder, output_year_folder)


if __name__ == "__main__":
    input_folder = r"H:\snowmap"
    output_folder = r"H:\mosaic"
    main(input_folder, output_folder)

