import os
import time
import logging
import warnings
import numpy as np
import pandas as pd
import rasterio
from rasterio.mask import mask
from shapely.geometry import box, Point, mapping
from rasterio.errors import NotGeoreferencedWarning
from concurrent.futures import ProcessPoolExecutor
from tqdm import tqdm
from osgeo import gdal, osr
import rasterio.features


# ================================
# Global Settings
# ================================
logging.basicConfig(filename='process_log.log', level=logging.INFO,
                    format='%(asctime)s - %(levelname)s - %(message)s')

warnings.filterwarnings("ignore", category=NotGeoreferencedWarning)


# ================================
# Part A: Slice Extraction from Mosaic
# ================================
def clip_raster_to_fishnet(raster_path, fishnet_df, output_folder):
    """Clip a raster using multiple fishnet polygons."""
    results = []
    try:
        with rasterio.open(raster_path) as src:
            bounds = src.bounds

            for _, row in fishnet_df.iterrows():
                min_x, min_y = row["min_x"], row["min_y"]
                max_x, max_y = row["max_x"], row["max_y"]
                fishnet_id = str(int(row["FID_CNML"])).zfill(4)

                # Skip boxes fully outside raster extent
                if not (min_x >= bounds.left and max_x <= bounds.right and
                        min_y >= bounds.bottom and max_y <= bounds.top):
                    continue

                polygon = box(min_x, min_y, max_x, max_y)
                out_image, out_transform = mask(src, [polygon], crop=True)

                # Skip empty slices
                if np.all(out_image == 0):
                    continue

                # Metadata
                out_meta = src.meta.copy()
                out_meta.update({
                    "driver": "GTiff",
                    "height": out_image.shape[1],
                    "width": out_image.shape[2],
                    "transform": out_transform,
                    "compress": "lzw"
                })

                base = os.path.basename(raster_path).replace("mosaic", "slice")
                parts = base.split("_")
                output_name = f"{parts[0]}_{parts[1]}_FID{fishnet_id}_{parts[2]}"
                output_path = os.path.join(output_folder, output_name)

                results.append((output_path, out_image, out_meta))

    except Exception as e:
        logging.error(f"Error clipping raster {raster_path}: {e}")

    return results


# ================================
# Part B: FSC Computation
# ================================
def create_grid_coords(raster_path, grid_size=128):
    """Generate grid center coordinates for FSC computation."""
    with rasterio.open(raster_path) as src:
        bounds = src.bounds
        min_x, min_y, max_x, max_y = bounds.left, bounds.bottom, bounds.right, bounds.top

        grid_w = (max_x - min_x) / grid_size
        grid_h = (max_y - min_y) / grid_size

        coords = [(min_x + i * grid_w + grid_w / 2,
                   min_y + j * grid_h + grid_h / 2)
                  for i in range(grid_size) for j in range(grid_size)]

    return coords, grid_size, grid_size, min_x, max_y


def calculate_fsc(raster_path, grid_coords, rows, cols, buffer_radius=0.0075):
    """Compute FSC using circular buffer sampling."""
    try:
        with rasterio.open(raster_path) as src:
            data = src.read(1, masked=True)

            invalid = np.count_nonzero((data != 0) & (data != 1))
            total = data.size
            if invalid / total > 0.05:
                return np.full((rows, cols), np.nan), 1

            fsc_values = []
            invalid_count = 0

            for cx, cy in grid_coords:
                circle = Point(cx, cy).buffer(buffer_radius)
                extracted, transform = mask(src, [mapping(circle)], crop=True)
                arr = extracted[0]

                geom_mask = rasterio.features.geometry_mask(
                    [mapping(circle)], arr.shape, transform, invert=True
                )

                data_mask = (arr != src.nodata)
                valid_mask = data_mask & geom_mask
                arr_masked = np.ma.masked_array(arr, mask=~valid_mask)
                valid = arr_masked[~arr_masked.mask]

                snow = np.count_nonzero(valid == 1)
                nonsnow = np.count_nonzero(valid == 0)
                invalid_pix = np.count_nonzero(np.isnan(valid))

                total_pix = snow + nonsnow + invalid_pix
                if total_pix == 0:
                    fsc_values.append(np.nan)
                    continue

                if invalid_pix / total_pix > 0.15:
                    fsc_values.append(np.nan)
                    invalid_count += 1
                else:
                    fsc_values.append(100 * snow / (snow + nonsnow))

        arr = np.array(fsc_values).reshape(rows, cols)
        return arr, invalid_count

    except Exception as e:
        logging.error(f"Error computing FSC for {raster_path}: {e}")
        return np.full((rows, cols), np.nan), 1


def write_fsc_geotiff(output_path, fsc, rows, cols, min_x, max_y, pixel_size=0.005):
    """Write FSC result into GeoTIFF."""
    fsc = np.rot90(fsc)

    driver = gdal.GetDriverByName("GTiff")
    dst = driver.Create(output_path, rows, cols, 1, gdal.GDT_Float32)

    dst.SetGeoTransform([min_x, pixel_size, 0, max_y, 0, -pixel_size])
    srs = osr.SpatialReference()
    srs.ImportFromEPSG(4326)
    dst.SetProjection(srs.ExportToWkt())

    band = dst.GetRasterBand(1)
    band.WriteArray(fsc)
    band.SetNoDataValue(np.nan)
    dst.FlushCache()


# ================================
# Wrapper for FSC computation (parallel)
# ================================
def fsc_wrapper(args):
    raster_path, output_base = args

    filename = os.path.basename(raster_path)
    folder = os.path.dirname(raster_path)

    relative_path = os.path.relpath(folder, start=os.path.commonpath([folder, output_base]))
    output_folder = os.path.join(output_base, relative_path.replace("slices", "fsc"))
    os.makedirs(output_folder, exist_ok=True)

    grid, rows, cols, min_x, max_y = create_grid_coords(raster_path)
    fsc_arr, invalid = calculate_fsc(raster_path, grid, rows, cols)

    if invalid == 0:
        out_name = filename.replace(".tif", "_fsc.tif")
        out_path = os.path.join(output_folder, out_name)
        write_fsc_geotiff(out_path, fsc_arr, rows, cols, min_x, max_y)


# ================================
# Main Execution Pipeline
# ================================
def main():
    start = time.time()

    # Input paths
    fishnet_excel = r"E:\vector\slices_info\fishnet_infor.xlsx"
    mosaic_root = r"H:\mosaic"
    slice_root = r"H:\slice"
    fsc_root = r"H:\fsc"

    # Read fishnet definition
    fishnet_df = pd.read_excel(fishnet_excel)

    # ============================
    # Part A: Clip Mosaic → Slices
    # ============================
    for root, _, files in os.walk(mosaic_root):
        tif_files = [f for f in files if f.endswith(".tif")]
        if not tif_files:
            continue

        sub_rel = os.path.relpath(root, mosaic_root)
        out_dir = os.path.join(slice_root, sub_rel.replace("mosaic", "slices"))
        os.makedirs(out_dir, exist_ok=True)

        for f in tqdm(tif_files, desc=f"Clipping {root}", unit="file"):
            raster_path = os.path.join(root, f)
            results = clip_raster_to_fishnet(raster_path, fishnet_df, out_dir)

            for out_path, arr, meta in results:
                try:
                    with rasterio.open(out_path, "w", **meta) as dst:
                        dst.write(arr)
                except Exception as e:
                    logging.error(f"Error writing slice: {out_path}: {e}")

    # ============================
    # Part B: Slice → FSC
    # ============================
    os.makedirs(fsc_root, exist_ok=True)
    args_list = []

    for root, _, files in os.walk(slice_root):
        tifs = [os.path.join(root, f) for f in files if f.endswith(".tif")]
        for tif in tifs:
            args_list.append((tif, fsc_root))

    with ProcessPoolExecutor(max_workers=4) as ex:
        list(tqdm(ex.map(fsc_wrapper, args_list),
                  total=len(args_list), desc="Computing FSC", unit="slice"))

    end = time.time()
    h, m = divmod((end - start) / 60, 60)
    print(f"Finished: {int(h):02d}:{int(m):02d}")


if __name__ == "__main__":
    main()
