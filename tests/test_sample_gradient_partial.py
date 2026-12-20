"""``sample_gradient(min_valid_fraction=...)``: partial windows on request."""
import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin

from groundcontrol.sample import sample_gradient, window_gradient

UTM = "EPSG:32611"
X0, Y0, PX, N = 500000.0, 4100000.0, 2.0, 40
GX, GY = 0.03, -0.07                               # plane gradient, m per m


def _raster(path, voids=(), curve=0.0):
    row, col = np.mgrid[0:N, 0:N]
    x = X0 + (col + 0.5) * PX
    y = Y0 - (row + 0.5) * PX
    z = 100.0 + GX * (x - X0) + GY * (y - Y0) + curve * (x - X0) ** 2
    for r, c in voids:
        z[r, c] = -9999.0
    with rasterio.open(path, "w", driver="GTiff", height=N, width=N, count=1, dtype="float64",
                       crs=UTM, transform=from_origin(X0, Y0, PX, PX), nodata=-9999.0) as d:
        d.write(z, 1)
    return str(path), z


def _pt(row, col):
    return np.array([X0 + (col + 0.5) * PX]), np.array([Y0 - (row + 0.5) * PX])


def test_default_is_the_full_window_rule(tmp_path):
    p, _ = _raster(tmp_path / "a.tif", voids=[(18, 21)])
    x, y = _pt(20, 20)
    a = sample_gradient(p, x, y, points_crs=UTM, k=2, frame="grid")
    b = sample_gradient(p, x, y, points_crs=UTM, k=2, frame="grid", min_valid_fraction=1.0)
    assert np.isnan(a["dzdx"][0]) and np.isnan(a["dzdy"][0])
    assert a["count"][0] == 24 and a["valid_fraction"][0] == 24 / 25
    for key in a:
        np.testing.assert_array_equal(a[key], b[key])


def test_partial_window_is_exact_on_a_plane(tmp_path):
    p, _ = _raster(tmp_path / "a.tif", voids=[(18, 21), (19, 22), (22, 18)])
    x, y = _pt(20, 20)
    g = sample_gradient(p, x, y, points_crs=UTM, k=2, frame="grid", min_valid_fraction=0.8)
    assert g["count"][0] == 22 and g["valid_fraction"][0] == 22 / 25
    np.testing.assert_allclose(g["dzdx"][0], GX, rtol=1e-9)
    np.testing.assert_allclose(g["dzdy"][0], GY, rtol=1e-9)


def test_threshold_is_a_count_test_at_the_boundary(tmp_path):
    p, _ = _raster(tmp_path / "a.tif", voids=[(18, 21), (19, 22), (22, 18)])   # 22 of 25
    x, y = _pt(20, 20)
    at = sample_gradient(p, x, y, points_crs=UTM, k=2, frame="grid", min_valid_fraction=22 / 25)
    above = sample_gradient(p, x, y, points_crs=UTM, k=2, frame="grid", min_valid_fraction=0.89)
    assert np.isfinite(at["dzdx"][0])
    assert np.isnan(above["dzdx"][0]) and above["count"][0] == 22
    # a threshold a hair above the boundary needs 23 pixels, so 22 are refused
    hair = sample_gradient(p, x, y, points_crs=UTM, k=2, frame="grid",
                           min_valid_fraction=22 / 25 + 1e-11)
    assert np.isnan(hair["dzdx"][0]) and hair["valid_fraction"][0] == 22 / 25


def test_partial_window_equals_window_gradient(tmp_path):
    p, z = _raster(tmp_path / "a.tif", voids=[(18, 21), (20, 22), (21, 19)], curve=1e-3)
    z = np.where(z == -9999.0, np.nan, z)
    x, y = _pt(20, 20)
    g = sample_gradient(p, x, y, points_crs=UTM, k=2, frame="grid", min_valid_fraction=0.5)
    gx, gy, c = window_gradient(z[18:23, 18:23], PX, -PX)
    assert g["dzdx"][0] == gx and g["dzdy"][0] == gy and g["count"][0] == c == 22
    # the curved surface makes the partial fit differ from the full-window one
    pf, zf = _raster(tmp_path / "b.tif", curve=1e-3)
    full = sample_gradient(pf, x, y, points_crs=UTM, k=2, frame="grid")
    assert full["valid_fraction"][0] == 1.0 and full["dzdx"][0] != g["dzdx"][0]


def test_window_past_the_raster_edge_counts_as_missing(tmp_path):
    p, _ = _raster(tmp_path / "a.tif")
    x, y = _pt(0, 20)                               # 2 of 5 window rows are off the raster
    full = sample_gradient(p, x, y, points_crs=UTM, k=2, frame="grid")
    part = sample_gradient(p, x, y, points_crs=UTM, k=2, frame="grid", min_valid_fraction=0.6)
    assert np.isnan(full["dzdx"][0]) and full["valid_fraction"][0] == 15 / 25
    np.testing.assert_allclose([part["dzdx"][0], part["dzdy"][0]], [GX, GY], rtol=1e-9)


def test_undetermined_window_stays_nan_at_zero(tmp_path):
    voids = [(r, c) for r in range(19, 22) for c in range(19, 22) if r != 20]   # one row left
    p, _ = _raster(tmp_path / "a.tif", voids=voids)
    x, y = _pt(20, 20)
    g = sample_gradient(p, x, y, points_crs=UTM, k=1, frame="grid", min_valid_fraction=0.0)
    assert g["count"][0] == 3 and np.isnan(g["dzdx"][0]) and np.isnan(g["dzdy"][0])


def test_true_frame_and_outside_point(tmp_path):
    p, _ = _raster(tmp_path / "a.tif", voids=[(18, 21)])
    x, y = _pt(20, 20)
    x, y = np.append(x, X0 - 50.0), np.append(y, Y0)
    g = sample_gradient(p, x, y, points_crs=UTM, length=10.0, min_valid_fraction=0.9)
    assert np.isfinite(g["dzde"][0]) and np.isfinite(g["slope_true"][0])
    assert g["kx"][0] == 3 and g["valid_fraction"][0] == 48 / 49      # 10 m at 2 m: 7 x 7
    assert g["count"][1] == 0 and g["valid_fraction"][1] == 0.0 and np.isnan(g["dzde"][1])


@pytest.mark.parametrize("bad", [-0.1, 1.1, float("nan")])
def test_bad_fraction_is_refused(tmp_path, bad):
    p, _ = _raster(tmp_path / "a.tif")
    x, y = _pt(20, 20)
    with pytest.raises(ValueError, match="min_valid_fraction"):
        sample_gradient(p, x, y, points_crs=UTM, k=1, min_valid_fraction=bad)
