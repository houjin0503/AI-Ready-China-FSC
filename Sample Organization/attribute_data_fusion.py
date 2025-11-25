import os
import rasterio
import numpy as np
import pandas as pd
from rasterio.warp import reproject, Resampling
from rasterio.crs import CRS
from tqdm import tqdm

# ----------------------------------------------------------
# Paths Configuration
# ----------------------------------------------------------
input_root = r"G:\aux_data\slice_extend"
excel_path = r"G:\aux_data\resample\fsc_extend_clip.xlsx"
output_root = r"G:\aux_data\fusion_slice"
log_path = os.path.join(output_root, "missing_files_log.txt")

os.makedirs(output_root, exist_ok=True)

# Attribute folders
folders = {
    "position": os.path.join(input_root, "SRTM_position"),
    "dem": os.path.join(input_root, "SRTM_DEM"),
    "aspect": os.path.join(input_root, "SRTM_aspect"),
    "slope": os.path.join(input_root, "SRTM_slope"),
    "relief": os.path.join(input_root, "SRTM_relief"),
    "roughness": os.path.join(input_root, "SRTM_roughness"),
    "lc": os.path.join(input_root, "MCD12Q1_LC"),
    "ndvi": os.path.join(input_root, "SDC500_NDVI"),
    "ndsi": os.path.join(input_root, "SDC500_NDSI"),
    "lst": os.path.join(input_root, "TRIMS_LST"),
    "sr": os.path.join(input_root, "SDC500_SR"),
    "ftc": os.path.join(input_root, "GLOBMAP_FTC"),
    "doy": os.path.join(input_root, "doy")
}

# Read Excel
df = pd.read_excel(excel_path)

missing_records = []


# ----------------------------------------------------------
# Helper Functions
# ----------------------------------------------------------
def reproject_match(src, ref, band_idx=1):
    """Reproject a single band to match reference raster."""
    out = np.zeros((ref.height, ref.width), dtype=np.float32)
    reproject(
        source=src.read(band_idx),
        destination=out,
        src_transform=src.transform,
        src_crs=src.crs,
        dst_transform=ref.transform,
        dst_crs=ref.crs,
        resampling=Resampling.nearest
    )
    return out


def check_file(path, file_type, info):
    """Check file existence and log missing paths."""
    if not os.path.exists(path):
        missing_records.append({
            "year": info["year"], "month": info["month"],
            "day": info["day"], "rowcol": info["rowcol"],
            "missing_type": file_type
        })
        return False
    return True


# ----------------------------------------------------------
# Main Processing for Each Row
# ----------------------------------------------------------
def process_record(row):
    info = {
        "year": str(row["year"]),
        "month": str(row["month"]).zfill(2),
        "day": str(row["day"]).zfill(2),
        "rowcol": row["rowcol"],
        "label": row["label"]
    }

    # Build paths
    paths = {
        "position": os.path.join(folders["position"], f"{info['rowcol']}_position_slice.tif"),
        "dem": os.path.join(folders["dem"], f"{info['rowcol']}_DEM_slice.tif"),
        "aspect": os.path.join(folders["aspect"], f"{info['rowcol']}_aspect_slice.tif"),
        "slope": os.path.join(folders["slope"], f"{info['rowcol']}_slope_slice.tif"),
        "relief": os.path.join(folders["relief"], f"{info['rowcol']}_relief_slice.tif"),
        "roughness": os.path.join(folders["roughness"], f"{info['rowcol']}_roughness_slice.tif"),
        "lc": os.path.join(folders["lc"], info["year"], f"{info['year']}_{info['rowcol']}_MCD12Q1_LC_slice.tif"),
        "lst": os.path.join(folders["lst"], info["year"],
                            f"{info['year']}{info['month']}{info['day']}_{info['rowcol']}_LST_slice.tif"),
        "ftc": os.path.join(folders["ftc"], info["year"], f"{info['year']}_{info['rowcol']}_GLOBMAP_FTC_slice.tif"),
        "doy": os.path.join(folders["doy"], info["month"],
                            f"{info['month']}{info['day']}_{info['rowcol']}_doy_slice.tif"),
        "ndvi": os.path.join(folders["ndvi"], info["year"],
                             f"{info['year']}{info['month']}{info['day']}_{info['rowcol']}_NDVI_slice.tif"),
        "ndsi": os.path.join(folders["ndsi"], info["year"],
                             f"{info['year']}{info['month']}{info['day']}_{info['rowcol']}_NDSI_slice.tif"),
        "sr": os.path.join(folders["sr"], info["year"], info["month"],
                           f"{info['year']}{info['month']}{info['day']}_{info['rowcol']}_SR_slice.tif")
    }

    # Check missing files
    for k, p in paths.items():
        if not check_file(p, k, info):
            return

    try:
        with rasterio.open(paths["dem"]) as ref:
            bands = []

            # Position bands (lon, lat)
            with rasterio.open(paths["position"]) as src:
                bands.append(reproject_match(src, ref, 1))
                bands.append(reproject_match(src, ref, 2))

            # Single-band attributes
            for k in ["dem", "aspect", "slope", "relief", "roughness", "lc", "lst", "ftc"]:
                with rasterio.open(paths[k]) as src:
                    bands.append(reproject_match(src, ref))

            # DOY, NDVI, NDSI
            for k in ["doy", "ndvi", "ndsi"]:
                with rasterio.open(paths[k]) as src:
                    bands.append(reproject_match(src, ref))

            # SR (7 bands)
            with rasterio.open(paths["sr"]) as src:
                for i in range(1, src.count + 1):
                    bands.append(reproject_match(src, ref, i))

            # Stack
            data = np.stack(bands)

            # Output
            year_dir = os.path.join(output_root, info["year"])
            os.makedirs(year_dir, exist_ok=True)

            out_path = os.path.join(
                year_dir,
                f"{info['year']}{info['month']}{info['day']}_{info['fid']}_{info['label']}_slice.tif"
            )

            band_names = [
                "Lat", "Lon", "Elev", "Aspect", "Slope", "Relief", "Roughness",
                "LC", "LST", "FTC", "DOY", "NDVI", "NDSI",
                "Red", "NIR", "Blue", "Green", "SWIR1", "SWIR2", "SWIR3"
            ]
            
            with rasterio.open(
                out_path, "w",
                driver="GTiff",
                height=data.shape[1],
                width=data.shape[2],
                count=data.shape[0],
                dtype=np.float32,
                crs=ref.crs,
                transform=ref.transform
            ) as dst:
                for i in range(data.shape[0]):
                    dst.write(data[i], i + 1)
                    if i < len(band_names):
                        dst.set_band_description(i + 1, band_names[i])

    except Exception as e:
        missing_records.append({
            "year": info["year"],
            "month": info["month"],
            "day": info["day"],
            "rowcol": info["rowcol"],
            "missing_type": f"error: {str(e)}"
        })


# ----------------------------------------------------------
# Execution
# ----------------------------------------------------------
for _, row in tqdm(df.iterrows(), total=len(df), desc="Processing slices"):
    process_record(row)

# Save missing file log
if missing_records:
    with open(log_path, "w") as f:
        f.write("year,month,day,rowcol,missing_type\n")
        for rec in missing_records:
            f.write(f"{rec['year']},{rec['month']},{rec['day']},{rec['rowcol']},{rec['missing_type']}\n")

print("Finished.")
