"""Edge cases of the sampler's reader and window gathering."""

import tracemalloc

import numpy as np
import pytest
import rasterio
import rioxarray
import xarray as xr
from rasterio.transform import Affine

from groundcontrol.sample import sample_gradient, sample_kernel, sample_points

UTM = "EPSG:32611"
X0, Y0 = 560000.0, 4100000.0


def _write(path, z, T, **kw):
    with rasterio.open(path, "w", driver="GTiff", height=z.shape[0], width=z.shape[1], count=1,
                       dtype="float64", crs=UTM, transform=T, **kw) as d:
        d.write(z, 1)
    return str(path)


def test_window_stack_memory_follows_the_read_not_the_unclipped_box(tmp_path):
    """Two points at opposite ends of a long, 3-row raster with a half-width far over
    the raster's height. The windows hang off the raster by hundreds of rows. The
    working array holds the pixels read, not the box the windows would span off the
    raster: here 3 rows against 1,001."""
    n, k = 40000, 499
    z = np.tile(1000.0 + 0.01 * np.arange(n), (3, 1))
    tif = _write(tmp_path / "strip.tif", z, Affine(1, 0, X0, 0, -1, Y0 + 3))
    x = np.array([X0 + 600.5, X0 + n - 600.5])
    y = np.full(2, Y0 + 1.5)
    tracemalloc.start()
    g = sample_gradient(tif, x, y, points_crs=UTM, k=k, frame="grid")
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    assert list(g["count"]) == [3 * (2 * k + 1)] * 2          # 3 valid rows of each window
    assert np.isnan(g["dzdx"]).all()                           # full windows only
    assert peak < 120e6, f"peak {peak / 1e6:.0f} MB"           # the unclipped box is 320 MB


def test_window_values_at_the_raster_edge_are_unchanged(tmp_path):
    """Windows that hang off every edge hold the raster's values where they overlap it
    and count only those pixels."""
    rng = np.random.default_rng(3)
    z = rng.normal(1000.0, 5.0, (30, 40))
    tif = _write(tmp_path / "small.tif", z, Affine(1, 0, X0, 0, -1, Y0 + 30))
    cols, rows = np.array([0, 39, 20, 0, 39]), np.array([0, 0, 29, 29, 15])
    x, y = X0 + cols + 0.5, Y0 + 30 - rows - 0.5
    k = 4
    g = sample_gradient(tif, x, y, points_crs=UTM, k=k, frame="grid")
    want = [(min(r + k, 29) - max(r - k, 0) + 1) * (min(c + k, 39) - max(c - k, 0) + 1)
            for r, c in zip(rows, cols)]
    assert list(g["count"]) == want
    r = sample_kernel(tif, x, y, points_crs=UTM, shape="rectangle", length=9.0, width=9.0,
                      azimuth=0.0, stats=("mean",), min_valid_fraction=0.0, frame="grid")
    for i, (rr, cc) in enumerate(zip(rows, cols)):
        box = z[max(rr - k, 0):rr + k + 1, max(cc - k, 0):cc + k + 1]
        assert r["count"][i] == box.size
        np.testing.assert_allclose(r["mean"][i], box.mean(), rtol=1e-12)


def test_lazy_array_with_a_nan_coordinate_raises(tmp_path):
    """A lazy array whose coordinates were shifted and one set to NaN is not the file's
    grid. The comparison with the file's pixel centers must not pass on NaN."""
    z = 1000.0 + np.arange(60 * 60, dtype="float64").reshape(60, 60)
    tif = _write(tmp_path / "a.tif", z, Affine(1, 0, X0, 0, -1, Y0 + 60))
    da = rioxarray.open_rasterio(tif)
    xs = da.x.values + 10.0
    xs[7] = np.nan
    bad = da.assign_coords(x=xs)
    with pytest.raises(ValueError, match="lazy view"):
        sample_points(bad, np.array([X0 + 30.5]), np.array([Y0 + 30.5]), points_crs=UTM)


def test_in_memory_array_from_a_rotated_raster_raises(tmp_path):
    """A loaded DataArray that still carries a rotated geotransform is refused, as the
    file itself is. Its x and y coordinates do not describe a north-up grid."""
    z = np.zeros((20, 20)) + 1000.0
    da = xr.DataArray(z, dims=("y", "x"),
                      coords={"y": Y0 + 20 - 0.5 - np.arange(20), "x": X0 + 0.5 + np.arange(20)})
    da = da.rio.write_crs(UTM).rio.write_transform(Affine(0.8, 0.6, X0, 0.6, -0.8, Y0 + 20))
    with pytest.raises(NotImplementedError, match="rotated"):
        sample_points(da, np.array([X0 + 5.5]), np.array([Y0 + 5.5]), points_crs=UTM)


@pytest.mark.parametrize("pts", ["outside", "nan", "empty"])
def test_gradient_by_length_with_no_point_inside(tmp_path, pts):
    """With a length and the true frame, a call whose points are all outside the
    raster, all non-finite, or absent returns NaN and zero counts."""
    z = 1000.0 + np.arange(60 * 60, dtype="float64").reshape(60, 60)
    tif = _write(tmp_path / "a.tif", z, Affine(1, 0, X0, 0, -1, Y0 + 60))
    x, y = {"outside": (np.array([X0 - 500.0, X0 + 900.0]), np.array([Y0 + 30.0, Y0 + 30.0])),
            "nan": (np.array([np.nan]), np.array([np.nan])),
            "empty": (np.array([]), np.array([]))}[pts]
    g = sample_gradient(tif, x, y, points_crs=UTM, length=10.0)
    assert len(g["count"]) == len(x) and not g["count"].any()
    assert np.isnan(g["slope_true"]).all() and not g["kx"].any()
