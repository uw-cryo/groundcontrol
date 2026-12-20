"""A flat window has gradient exactly 0, slope 0 and no aspect, for any height dtype.

The Horn sums cancel exactly on a constant window only when they are exact,
which holds for Float32 and integer heights. With Float64 heights they left
about 1e-15, and the slope and aspect made from that gave flat ground an
arbitrary aspect.
"""
import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin

from groundcontrol.sample import sample_gradient, window_gradient

UTM = "EPSG:32611"


@pytest.mark.parametrize("k", [1, 5, 20])
def test_constant_float64_windows_are_exactly_zero(k):
    rng = np.random.default_rng(k)
    vals = rng.uniform(0.0, 4000.0, 500)
    Z = np.broadcast_to(vals[:, None, None], (500, 2 * k + 1, 2 * k + 1)).copy()
    Z[::3, 0, 0] = np.nan                           # partial windows as well
    gx, gy, count = window_gradient(Z, 1.0, -1.0)
    assert (gx == 0.0).all() and (gy == 0.0).all()
    assert count.min() == (2 * k + 1) ** 2 - 1


def test_flat_window_that_determines_no_plane_stays_nan():
    Z = np.full((3, 3), np.nan)
    Z[1, :] = 5.0                                   # one line of equal pixels
    gx, gy, count = window_gradient(Z, 1.0, -1.0)
    assert np.isnan(gx) and np.isnan(gy) and count == 3


def test_other_windows_are_untouched():
    rng = np.random.default_rng(7)
    Z = rng.normal(1000.0, 5.0, (200, 5, 5))
    Z[::4, 1, 2] = np.nan
    gx, gy, _ = window_gradient(Z, 2.0, -2.0)
    # the closed form on a full window, and nothing forced to zero
    c = np.arange(-2, 3, dtype="float64")[None, None, :]
    w = np.where((np.arange(-2, 3)[:, None] == 0) | (np.arange(-2, 3)[None, :] == 0), 2.0, 1.0)
    w[2, 2] = 0.0
    full = np.isfinite(Z).all(axis=(1, 2))
    want = (w * Z[full] * c).sum(axis=(1, 2)) / ((w * c * c).sum() * 2.0)
    np.testing.assert_array_equal(gx[full], want)
    assert (gx != 0.0).all() and (gy != 0.0).all()


def test_sample_gradient_on_a_flat_float64_raster(tmp_path):
    z = np.full((60, 60), 1234.5678901234567)
    z[:, 30:] += 0.1 * np.arange(30)[None, :]       # the east half slopes
    p = str(tmp_path / "flat.tif")
    with rasterio.open(p, "w", driver="GTiff", height=60, width=60, count=1, dtype="float64",
                       crs=UTM, transform=from_origin(500000.0, 4100000.0, 1.0, 1.0)) as d:
        d.write(z, 1)
    x = np.array([500010.5, 500012.5, 500045.5])
    y = np.array([4099970.5, 4099950.5, 4099970.5])
    g = sample_gradient(p, x, y, points_crs=UTM, length=11.0)
    for key in ("dzdx", "dzdy", "dzde", "dzdn", "slope_grid", "slope_true"):
        assert (g[key][:2] == 0.0).all(), key
    assert np.isnan(g["aspect_grid"][:2]).all() and np.isnan(g["aspect_true"][:2]).all()
    assert g["slope_true"][2] > 5.0 and np.isfinite(g["aspect_true"][2])


def test_constant_flag(tmp_path):
    z = np.full((60, 60), 1234.5678901234567)
    z[:, 30:] += 0.1 * np.arange(30)[None, :]
    z[10:13, 5:8] = -9999.0                         # a void inside the flat half
    p = str(tmp_path / "flat.tif")
    with rasterio.open(p, "w", driver="GTiff", height=60, width=60, count=1, dtype="float64",
                       crs=UTM, nodata=-9999.0,
                       transform=from_origin(500000.0, 4100000.0, 1.0, 1.0)) as d:
        d.write(z, 1)
    # flat and full; flat beside the void; sloping; outside the raster
    x = np.array([500012.5, 500008.5, 500045.5, 499990.0])
    y = np.array([4099960.5, 4099988.5, 4099970.5, 4099970.5])
    full = sample_gradient(p, x, y, points_crs=UTM, length=5.0)
    assert full["constant"].tolist() == [True, True, False, False]
    assert full["slope_true"][0] == 0.0 and np.isnan(full["slope_true"][1])   # full-window rule
    part = sample_gradient(p, x, y, points_crs=UTM, length=5.0, min_valid_fraction=0.5)
    assert part["constant"].tolist() == [True, True, False, False]
    assert part["slope_true"][1] == 0.0 and np.isnan(part["aspect_true"][1])
    assert part["count"][3] == 0


def test_integer_window_can_have_zero_slope_without_being_constant(tmp_path):
    z = np.zeros((9, 9), dtype="int16")
    z[4, 4] = 7                                     # a spike at the center, weight 0
    z[3, 3] = z[5, 5] = z[3, 5] = z[5, 3] = 2       # symmetric about the center
    p = str(tmp_path / "int.tif")
    with rasterio.open(p, "w", driver="GTiff", height=9, width=9, count=1, dtype="int16",
                       crs=UTM, transform=from_origin(500000.0, 4100000.0, 1.0, 1.0)) as d:
        d.write(z, 1)
    g = sample_gradient(p, [500004.5], [4099995.5], points_crs=UTM, k=1, frame="grid")
    assert g["dzdx"][0] == 0.0 and g["dzdy"][0] == 0.0 and not g["constant"][0]
