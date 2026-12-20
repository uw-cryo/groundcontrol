"""A float nodata value is matched the way GDAL's mask matches it.

Some writers tag a Float32 raster with the short decimal form -3.40282e+38
while the voids hold -FLT_MAX. The two differ as floats, so an equality test
finds no void and the sentinel is returned as a height. GDAL's mask calls
those pixels nodata, and the sampler follows it.
"""
import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin

from groundcontrol.sample import sample_gradient, sample_kernel, sample_points

UTM = "EPSG:32610"


@pytest.fixture
def short_nodata_tif(tmp_path):
    p = str(tmp_path / "short_nodata.tif")
    a = np.full((40, 40), 100.0, "float32")
    a[10:20, 10:20] = np.finfo("float32").min
    with rasterio.open(p, "w", driver="GTiff", height=40, width=40, count=1, dtype="float32",
                       crs=UTM, transform=from_origin(500000, 4000040, 1, 1),
                       nodata=-3.40282e+38) as d:
        d.write(a, 1)
    with rasterio.open(p) as d:                      # the case this file is about
        assert np.float32(d.nodata) != np.finfo("float32").min
        assert (d.read_masks(1) == 0).sum() == 100
    return p


X = np.array([500014.5, 500030.5])                   # in the void, in the data
Y = np.array([4000025.5, 4000005.5])


@pytest.mark.parametrize("method", ["nearest", "linear"])
def test_void_is_nan_for_points(short_nodata_tif, method):
    v = sample_points(short_nodata_tif, X, Y, points_crs=UTM, method=method)["value"]
    assert np.isnan(v[0]) and v[1] == 100.0


def test_void_is_nan_for_an_open_dataset(short_nodata_tif):
    with rasterio.open(short_nodata_tif) as ds:
        v = sample_points(ds, X, Y, points_crs=UTM, method="nearest")["value"]
    assert np.isnan(v[0]) and v[1] == 100.0


def test_void_is_left_out_of_kernel_and_gradient(short_nodata_tif):
    k = sample_kernel(short_nodata_tif, X, Y, points_crs=UTM, shape="rectangle",
                      length=6.0, width=6.0, azimuth=0.0, stats=["mean"])
    assert np.isnan(k["mean"][0]) and k["mean"][1] == 100.0
    g = sample_gradient(short_nodata_tif, X, Y, points_crs=UTM, length=6.0)
    assert g["count"][0] == 0 and np.isnan(g["dzdx"][0]) and g["dzdx"][1] == 0.0
