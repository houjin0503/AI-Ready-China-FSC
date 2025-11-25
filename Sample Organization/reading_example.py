import rioxarray

# Read raster (relative path)
path = r"../QTP/2000/Slice/20001001_r21c10_2.tif"
ds = rioxarray.open_rasterio(path)

print(ds)
print(ds.dtype)
print(ds.dims)     # ('band', 'y', 'x')
print(ds.shape)    # (bands, height, width)
print(ds.coords)
print(ds.rio.crs)
print(ds.rio.transform())
print(ds.rio.resolution())
print(ds.rio.bounds())
