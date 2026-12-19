"""Array-level sampling, footprint statistics and windowed gradients.

All offline, synthetic GeoTIFFs in tmp_path. Planes carry a large constant
(1500) on purpose: a gradient formula that lets the mean height leak in when
pixels are missing fails on it by tens of degrees.
"""

import geopandas as gpd
import numpy as np
import pyproj
import pytest
import rasterio
import rioxarray
import xarray as xr
from rasterio.transform import Affine

from groundcontrol import crs as gcrs
from groundcontrol.sample import (
    horn_weights,
    sample_footprint,
    sample_gradient,
    sample_points,
    sample_raster,
    window_gradient,
)

UTM = "EPSG:32611"
X0, Y0 = 560000.0, 4100000.0     # 60 km east of the central meridian: convergence ~0.4 deg
GX, GY = 0.21, -0.13             # plane gradient per m along grid +x and +y


def _plane(x, y):
    return 1500.0 + GX * (x - X0) + GY * (y - Y0)


def _write(path, arr, transform, crs=UTM, nodata=None):
    with rasterio.open(path, "w", driver="GTiff", height=arr.shape[0], width=arr.shape[1],
                       count=1, dtype="float64", crs=crs, transform=transform,
                       nodata=nodata) as d:
        d.write(arr, 1)
    return str(path)


def _centers(n, px, south_up=False):
    j, i = np.meshgrid(np.arange(n), np.arange(n))
    x = X0 + (j + 0.5) * px
    y = Y0 + (i + 0.5) * px if south_up else Y0 + (n - i - 0.5) * px
    return x, y


def _plane_tif(tmp_path, n=80, px=1.0, south_up=False, holes=None, name="plane.tif"):
    x, y = _centers(n, px, south_up)
    z = _plane(x, y)
    nodata = None
    if holes is not None:
        z = z.copy()
        z[holes] = -9999.0
        nodata = -9999.0
    t = Affine(px, 0, X0, 0, px, Y0) if south_up else Affine(px, 0, X0, 0, -px, Y0 + n * px)
    return _write(tmp_path / name, z, t, nodata=nodata)


def _mem(tif, name="mem"):
    r = rioxarray.open_rasterio(tif).squeeze("band", drop=True)
    nodata = r.rio.nodata
    mem = xr.DataArray(r.values, coords={"y": r.y.values, "x": r.x.values},
                       dims=("y", "x"), name=name).rio.write_crs(r.rio.crs)
    return mem if nodata is None else mem.rio.write_nodata(nodata)


def _rand_points(n, lo, hi, seed=0):
    rng = np.random.default_rng(seed)
    return X0 + rng.uniform(lo, hi, n), Y0 + rng.uniform(lo, hi, n)


# ---------------------------------------------------------------------------
# sample_points: the array entry gives sample_raster's numbers
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("kw", [{"method": "nearest"}, {"method": "linear"}, {"radius": 2.5}])
def test_sample_points_matches_sample_raster(tmp_path, kw):
    holes = (slice(30, 34), slice(40, 46))
    tif = _plane_tif(tmp_path, holes=holes)
    x, y = _rand_points(300, -3, 83, seed=1)
    x[:3], y[:3] = X0 + np.array([10.0, 10.5, 11.0]), Y0 + np.array([20.0, 20.5, 21.0])
    got = sample_points(tif, x, y, points_crs=UTM, **kw)
    ref = sample_raster(gpd.GeoDataFrame(geometry=gpd.points_from_xy(x, y), crs=UTM), tif, **kw)
    np.testing.assert_array_equal(got["value"], ref["plane"].to_numpy())
    assert np.isfinite(got["value"]).sum() > 200 and np.isnan(got["value"]).sum() > 5
    if "radius" in kw:
        for key, col in (("nmad", "plane_nmad"), ("n", "plane_n"), ("mean", "plane_mean")):
            np.testing.assert_array_equal(got[key], ref[col].to_numpy())
    else:
        assert set(got) == {"value"}


def test_sample_points_needs_the_points_crs_and_checks_it(tmp_path):
    tif = _plane_tif(tmp_path)
    x, y = _rand_points(5, 10, 70)
    with pytest.raises(TypeError):
        sample_points(tif, x, y)
    with pytest.raises(ValueError, match="points_crs is required"):
        sample_points(tif, x, y, points_crs=None)
    with pytest.raises(ValueError, match="different CRSs"):
        sample_points(tif, x, y, points_crs="EPSG:32612")
    with pytest.raises(ValueError, match="1-D arrays of one length"):
        sample_points(tif, x, y[:3], points_crs=UTM)


# ---------------------------------------------------------------------------
# window_gradient: the array-level kernel
# ---------------------------------------------------------------------------

def _windows(k, px, py, gx=GX, gy=GY, z0=1500.0, m=1):
    c, r = np.meshgrid(np.arange(-k, k + 1), np.arange(-k, k + 1))
    return np.repeat((z0 + gx * c * px + gy * r * py)[None], m, axis=0)


@pytest.mark.parametrize("k", [1, 2, 7, 20])
@pytest.mark.parametrize("py", [-1.0, 1.0, -3.0])
def test_window_gradient_exact_on_a_plane(k, py):
    gx, gy, count = window_gradient(_windows(k, 1.0, py), 1.0, py)
    np.testing.assert_allclose([gx[0], gy[0]], [GX, GY], rtol=0, atol=1e-12)
    assert count[0] == (2 * k + 1) ** 2


def test_window_gradient_at_k1_is_the_classic_horn_formula():
    rng = np.random.default_rng(3)
    Z = rng.normal(1500.0, 5.0, size=(50, 3, 3))
    px = 2.0
    gx, gy, _ = window_gradient(Z, px, -px)
    a, b, c, d, f, g, h, i = (Z[:, 0, 0], Z[:, 0, 1], Z[:, 0, 2], Z[:, 1, 0], Z[:, 1, 2],
                              Z[:, 2, 0], Z[:, 2, 1], Z[:, 2, 2])
    horn_x = ((c + 2 * f + i) - (a + 2 * d + g)) / (8 * px)          # toward +column = east
    horn_s = ((g + 2 * h + i) - (a + 2 * b + c)) / (8 * px)          # toward +row = south
    np.testing.assert_allclose(gx, horn_x, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(gy, -horn_s, rtol=1e-12, atol=1e-12)
    np.testing.assert_array_equal(horn_weights(1), [[1, 2, 1], [2, 0, 2], [1, 2, 1]])


def test_window_gradient_stays_exact_on_a_plane_with_pixels_missing():
    """A block missing on one side: the plane's own gradient, not one inflated by
    the mean height (1500 here) times the asymmetry of what is left."""
    k = 20
    Z = _windows(k, 1.0, -1.0, m=4)
    Z[0, 5:11, 30:37] = np.nan                       # 42 pixels, east of center
    Z[1, :, :12] = np.nan                            # a whole side
    Z[2, :k, :] = np.nan                             # the north half
    rng = np.random.default_rng(5)
    Z[3][rng.random(Z[3].shape) < 0.6] = np.nan      # scattered
    gx, gy, count = window_gradient(Z, 1.0, -1.0)
    np.testing.assert_allclose(gx, GX, rtol=0, atol=1e-10)
    np.testing.assert_allclose(gy, GY, rtol=0, atol=1e-10)
    assert (count < (2 * k + 1) ** 2).all() and count[0] == (2 * k + 1) ** 2 - 42
    # what the two separated Horn sums give on window 0: tens of degrees off
    w = horn_weights(k)
    c = np.meshgrid(np.arange(-k, k + 1), np.arange(-k, k + 1))[0]
    ok = np.isfinite(Z[0])
    separated = (w * np.where(ok, Z[0], 0) * c).sum() / (np.where(ok, w, 0) * c * c).sum()
    assert abs(separated - GX) > 1.0


def test_window_gradient_is_nan_when_the_pixels_do_not_fix_a_plane():
    Z = _windows(3, 1.0, -1.0, m=4)
    Z[0, :, :] = np.nan
    Z[0, 3, :] = _windows(3, 1.0, -1.0)[0, 3, :]     # one row: a line, no plane
    Z[1, :, :] = np.nan
    Z[1, 0, 0], Z[1, 6, 6] = 1.0, 2.0                # two pixels
    Z[2, :, :] = np.nan                              # nothing
    gx, gy, count = window_gradient(Z, 1.0, -1.0)
    assert np.isnan(gx[:3]).all() and np.isnan(gy[:3]).all()
    assert count.tolist() == [7, 2, 0, 49]
    assert np.isfinite(gx[3])
    with pytest.raises(ValueError, match="2k\\+1"):
        window_gradient(np.zeros((4, 4)), 1.0, -1.0)


# ---------------------------------------------------------------------------
# sample_gradient
# ---------------------------------------------------------------------------

def test_sample_gradient_on_a_plane_north_up_south_up_and_in_memory(tmp_path):
    x, y = _rand_points(200, -3, 83, seed=2)
    a = sample_gradient(_plane_tif(tmp_path), x, y, points_crs=UTM, k=4, true_north=False)
    b = sample_gradient(_plane_tif(tmp_path, south_up=True, name="south.tif"), x, y,
                        points_crs=UTM, k=4, true_north=False)
    c = sample_gradient(_mem(_plane_tif(tmp_path, name="p2.tif")), x, y, points_crs=UTM, k=4,
                        true_north=False)
    inside = (x >= X0) & (x < X0 + 80) & (y > Y0) & (y <= Y0 + 80)
    assert inside.sum() > 150 and (~inside).sum() > 5
    for g in (a, b, c):
        np.testing.assert_allclose(g["dzdx"][inside], GX, rtol=0, atol=1e-10)
        np.testing.assert_allclose(g["dzdy"][inside], GY, rtol=0, atol=1e-10)
        assert np.isnan(g["dzdx"][~inside]).all() and (g["count"][~inside] == 0).all()
        np.testing.assert_allclose(g["slope_grid"][inside],
                                   np.degrees(np.arctan(np.hypot(GX, GY))), atol=1e-9)
        # the plane rises to the east and falls to the north: it faces west of north
        np.testing.assert_allclose(g["aspect_grid"][inside],
                                   np.degrees(np.arctan2(-GX, -GY)) % 360, atol=1e-9)
        assert "dzde" not in g and g["k"] == 4
    np.testing.assert_array_equal(a["dzdx"], c["dzdx"])
    np.testing.assert_array_equal(a["count"], c["count"])
    # a window that crosses the raster's edge is fitted from what is inside
    edge = inside & (a["count"] < 81)
    assert edge.sum() > 5


def test_aspect_is_the_downhill_direction(tmp_path):
    x, y = _centers(20, 1.0)
    tif = _write(tmp_path / "east.tif", 1500.0 - 0.5 * (x - X0), Affine(1, 0, X0, 0, -1, Y0 + 20))
    g = sample_gradient(tif, [X0 + 10.3], [Y0 + 9.6], points_crs=UTM, k=1, true_north=False)
    assert g["aspect_grid"][0] == pytest.approx(90.0)       # drops toward the east
    assert g["slope_grid"][0] == pytest.approx(np.degrees(np.arctan(0.5)))
    flat = _write(tmp_path / "flat.tif", np.full((20, 20), 7.0), Affine(1, 0, X0, 0, -1, Y0 + 20))
    f = sample_gradient(flat, [X0 + 10.3], [Y0 + 9.6], points_crs=UTM, k=1, true_north=False)
    assert f["slope_grid"][0] == 0 and np.isnan(f["aspect_grid"][0])


def test_sample_gradient_length_sets_k_and_tiling_changes_nothing(tmp_path):
    holes = (slice(30, 36), slice(40, 47))
    tif = _plane_tif(tmp_path, holes=holes)
    x, y = _rand_points(300, 0, 80, seed=4)
    a = sample_gradient(tif, x, y, points_crs=UTM, length=10.0, true_north=False)
    b = sample_gradient(tif, x, y, points_crs=UTM, length=10.0, true_north=False, block=16)
    assert a["k"] == 5
    for key in ("dzdx", "dzdy", "count"):
        np.testing.assert_array_equal(a[key], b[key])
    near = (a["count"] < 121) & (a["count"] > 0)
    assert near.sum() > 20
    np.testing.assert_allclose(a["dzdx"][near], GX, rtol=0, atol=1e-10)
    for bad in ({}, {"length": 10.0, "k": 2}, {"k": 0}, {"length": -1.0}):
        with pytest.raises(ValueError):
            sample_gradient(tif, x, y, points_crs=UTM, true_north=False, **bad)


def test_true_north_gradient_matches_the_crs_functions(tmp_path):
    tif = _plane_tif(tmp_path)
    x, y = _rand_points(20, 10, 70, seed=6)
    g = sample_gradient(tif, x, y, points_crs=UTM, k=3)
    lon, lat = pyproj.Transformer.from_crs(UTM, "EPSG:4326", always_xy=True).transform(x, y)
    ge, gn = gcrs.grid_to_enu_gradient(g["dzdx"], g["dzdy"], UTM, lon, lat)
    np.testing.assert_allclose(g["dzde"], ge, rtol=1e-12)
    np.testing.assert_allclose(g["dzdn"], gn, rtol=1e-12)
    conv = gcrs.grid_convergence(UTM, lon, lat)
    assert 0.2 < conv.min() < conv.max() < 0.6            # degrees, east of the central meridian
    d = (g["aspect_true"] - g["aspect_grid"] + 180) % 360 - 180
    np.testing.assert_allclose(d, conv, atol=1e-6)
    np.testing.assert_allclose(gcrs.grid_to_true_azimuth(g["aspect_grid"], UTM, lon, lat),
                               g["aspect_true"], atol=1e-6)


# ---------------------------------------------------------------------------
# sample_footprint
# ---------------------------------------------------------------------------

def test_circle_in_the_grid_frame_is_sample_raster_radius(tmp_path):
    rng = np.random.default_rng(7)
    z = rng.normal(1500.0, 3.0, size=(60, 60))
    z[20:24, 30:35] = -9999.0
    tif = _write(tmp_path / "noise.tif", z, Affine(1, 0, X0, 0, -1, Y0 + 60), nodata=-9999.0)
    x, y = _rand_points(250, -2, 62, seed=8)
    f = sample_footprint(tif, x, y, points_crs=UTM, radius=3.5, frame="grid")
    ref = sample_raster(gpd.GeoDataFrame(geometry=gpd.points_from_xy(x, y), crs=UTM), tif,
                        radius=3.5)
    np.testing.assert_array_equal(f["n"], ref["noise_n"].to_numpy())
    np.testing.assert_array_equal(f["median"], ref["noise"].to_numpy())
    np.testing.assert_allclose(f["nmad"], ref["noise_nmad"].to_numpy(), rtol=1e-12, equal_nan=True)
    np.testing.assert_allclose(f["mean"], ref["noise_mean"].to_numpy(), rtol=1e-13, equal_nan=True)
    assert (f["n"] > 0).sum() > 200 and (f["n"] == 0).sum() > 3
    assert f["frame"] == "grid"


def test_circle_keeps_pixels_exactly_on_it_and_matches_radius_mode(tmp_path):
    """0.3 m pixels: a radius of 2, 3 and 5 pixels at pixel centers holds 13, 29 and
    81 centers, some exactly on the circle."""
    n, a = 40, 0.3
    x0, y0 = 500000.1, 4100000.7
    tif = _write(tmp_path / "third.tif", np.random.default_rng(0).normal(size=(n, n)),
                 Affine(a, 0, x0, 0, -a, y0))
    j, i = np.meshgrid(np.arange(8, 32), np.arange(8, 32))
    x, y = x0 + (j.ravel() + 0.5) * a, y0 - (i.ravel() + 0.5) * a
    for npx, want in ((2, 13), (3, 29), (5, 81)):
        f = sample_footprint(tif, x, y, points_crs=UTM, radius=npx * a, frame="grid")
        assert (f["n"] == want).all(), (npx, np.unique(f["n"]))
        ref = sample_points(tif, x, y, points_crs=UTM, radius=npx * a)
        np.testing.assert_array_equal(f["n"], ref["n"])
        np.testing.assert_array_equal(f["median"], ref["value"])


def test_azimuth_must_be_finite(tmp_path):
    tif = _plane_tif(tmp_path)
    with pytest.raises(ValueError, match="azimuth"):
        sample_footprint(tif, [X0 + 40.0, X0 + 41.0], [Y0 + 40.0, Y0 + 40.0], points_crs=UTM,
                         length=4.0, width=2.0, azimuth=[0.0, np.nan])


def test_in_memory_grid_from_a_file_matches_the_file_on_pixel_edges(tmp_path):
    n, a = 40, 0.3
    x0, y0 = 500000.1, 4100000.7
    xx, yy = np.meshgrid(x0 + (np.arange(n) + 0.5) * a, y0 - (np.arange(n) + 0.5) * a)
    z = 1500 + 2.0 * np.sin(xx * 3) + 0.7 * (yy - y0) ** 2
    tif = _write(tmp_path / "third.tif", z, Affine(a, 0, x0, 0, -a, y0))
    mem = rioxarray.open_rasterio(tif).squeeze("band", drop=True).load() * 1.0
    gx, gy = np.meshgrid(x0 + a * np.arange(3, n - 3), y0 - a * np.arange(3, n - 3))
    x, y = gx.ravel(), gy.ravel()                          # every point on a pixel corner
    a_ = sample_gradient(tif, x, y, points_crs=UTM, k=2, true_north=False)
    b_ = sample_gradient(mem, x, y, points_crs=UTM, k=2, true_north=False)
    np.testing.assert_array_equal(a_["dzdx"], b_["dzdx"])
    np.testing.assert_array_equal(a_["count"], b_["count"])


def test_rectangle_membership_is_pixel_centers_closed_about_the_point(tmp_path):
    tif = _plane_tif(tmp_path)
    cx, cy = X0 + 40.5, Y0 + 40.5                                  # a pixel center
    kw = dict(points_crs=UTM, frame="grid")
    a = sample_footprint(tif, [cx], [cy], length=4.0, width=2.0, azimuth=0.0, **kw)
    assert a["n"][0] == a["n_nominal"][0] == 5 * 3 and a["fraction"][0] == 1.0
    b = sample_footprint(tif, [cx], [cy], length=4.0, width=2.0, azimuth=90.0, **kw)
    assert b["n"][0] == 15
    # just short of the next ring of centers: open would lose a ring, closed keeps it
    c = sample_footprint(tif, [cx], [cy], length=3.999, width=2.0, azimuth=0.0, **kw)
    assert c["n"][0] == 3 * 3
    # the footprint follows the point, not its pixel: half a pixel east drops no column
    # but a point on a pixel edge has an even number of columns within reach
    d = sample_footprint(tif, [cx + 0.5], [cy], length=4.0, width=2.0, azimuth=0.0, **kw)
    assert d["n"][0] == 5 * 2
    assert d["off_x"][0] == pytest.approx(0.0) and a["off_x"][0] == pytest.approx(0.0)
    e = sample_footprint(tif, [cx + 0.25], [cy], length=4.0, width=2.0, azimuth=0.0, **kw)
    assert e["n"][0] == 5 * 2 and e["off_x"][0] == pytest.approx(0.25)


@pytest.mark.parametrize("az", [10.0, 100.0, 190.0, 280.0, 55.0])
@pytest.mark.parametrize("length", [40.0, 20.0])
def test_rectangle_mean_on_a_plane(tmp_path, az, length):
    """The mean is the plane at the centroid of the pixels used; with the plane's
    gradient supplied it is the plane at the point."""
    tif = _plane_tif(tmp_path, n=120)
    x, y = _rand_points(120, 30, 90, seed=int(az))
    f = sample_footprint(tif, x, y, points_crs=UTM, length=length, width=11.0, azimuth=az,
                         frame="grid", gradient=(GX, GY))
    assert (f["fraction"] == 1).all() and (f["n"] > length * 11 * 0.9).all()
    np.testing.assert_allclose(f["mean_recentered"], _plane(x, y), rtol=0, atol=1e-9)
    np.testing.assert_allclose(f["mean"], _plane(x + f["off_x"], y + f["off_y"]), rtol=0, atol=1e-9)
    assert np.abs(f["mean"] - _plane(x, y)).max() > 1e-4          # the offset is real
    np.testing.assert_allclose(f["median"], _plane(x, y), atol=0.2)
    g = sample_footprint(tif, x, y, points_crs=UTM, length=length, width=11.0, azimuth=az + 180,
                         frame="grid")
    np.testing.assert_array_equal(g["n"], f["n"])                 # the rectangle is symmetric
    assert "mean_recentered" not in g


def test_footprint_nodata_edge_and_outside(tmp_path):
    holes = (slice(36, 40), slice(38, 44))                          # 24 pixels
    tif = _plane_tif(tmp_path, holes=holes)
    kw = dict(points_crs=UTM, length=20.0, width=6.0, azimuth=90.0, frame="grid")
    # rows 36..39 are y in (40, 44]; a point at y 42.5 has the hole inside its footprint
    f = sample_footprint(tif, [X0 + 40.5, X0 + 2.5, X0 - 3.0, np.nan],
                         [Y0 + 42.5, Y0 + 10.5, Y0 + 10.5, Y0 + 10.5], **kw)
    assert f["n_nominal"][0] == 21 * 7 and f["n"][0] == 21 * 7 - 24
    assert f["fraction"][0] == pytest.approx(1 - 24 / 147)
    # 2.5 m from the west edge: centers at -7.5..-0.5 m are beyond it, 13 columns remain
    assert f["n_nominal"][1] == 21 * 7 and f["n"][1] == 13 * 7
    assert f["fraction"][1] == pytest.approx(13 / 21)
    assert f["off_x"][1] == pytest.approx(4.0)                     # centroid pulled inward
    for i in (2, 3):                                               # outside, and not finite
        assert f["n"][i] == 0 and np.isnan(f["mean"][i]) and np.isnan(f["fraction"][i])
    assert np.isfinite(f["mean"][:2]).all()


def test_footprint_in_memory_and_tiling_agree(tmp_path):
    holes = (slice(30, 36), slice(40, 47))
    tif = _plane_tif(tmp_path, holes=holes)
    x, y = _rand_points(200, -2, 82, seed=9)
    az = np.random.default_rng(10).uniform(0, 360, 200)
    kw = dict(points_crs=UTM, length=14.0, width=5.0, azimuth=az, frame="grid")
    a = sample_footprint(tif, x, y, **kw)
    b = sample_footprint(tif, x, y, block=16, **kw)
    c = sample_footprint(_mem(tif), x, y, **kw)
    for key in ("mean", "median", "nmad", "n", "n_nominal", "fraction", "off_x", "off_y"):
        np.testing.assert_array_equal(a[key], b[key])
        np.testing.assert_array_equal(a[key], c[key])
    assert (a["fraction"] < 1).sum() > 10 and (a["fraction"] == 1).sum() > 100


def test_footprint_arguments(tmp_path):
    tif = _plane_tif(tmp_path)
    x, y = [X0 + 40.0], [Y0 + 40.0]
    for bad in ({}, {"length": 4.0, "width": 2.0}, {"radius": 3.0, "length": 4.0},
                {"radius": -1.0}, {"length": 4.0, "width": 0.0, "azimuth": 0.0}):
        with pytest.raises(ValueError):
            sample_footprint(tif, x, y, points_crs=UTM, **bad)
    with pytest.raises(ValueError, match="frame must be"):
        sample_footprint(tif, x, y, points_crs=UTM, radius=3.0, frame="utm")
    with pytest.raises(ValueError, match="one value per point"):
        sample_footprint(tif, x, y, points_crs=UTM, radius=[3.0, 4.0])
    with pytest.raises(ValueError, match="pixel limit"):
        sample_footprint(tif, x, y, points_crs=UTM, radius=5000.0, frame="grid")


def test_true_frame_follows_the_ground_not_the_grid(tmp_path):
    """Polar stereographic, 25 degrees off its central meridian and 10 degrees off
    its standard parallel: grid north is 25 degrees from true north and the grid is
    ~4 % larger than the ground. The reference membership is built from geodesic
    distances and azimuths, independent of the code under test."""
    ps = "EPSG:3413"
    lon0, lat0 = -20.0, 60.0
    px0, py0 = pyproj.Transformer.from_crs("EPSG:4326", ps, always_xy=True).transform(lon0, lat0)
    n, px = 240, 10.0
    x00, y00 = np.floor(px0 / px) * px - (n // 2) * px, np.floor(py0 / px) * px + (n // 2) * px
    j, i = np.meshgrid(np.arange(n), np.arange(n))
    xc, yc = x00 + (j + 0.5) * px, y00 - (i + 0.5) * px
    lon, lat = pyproj.Transformer.from_crs(ps, "EPSG:4326", always_xy=True).transform(xc, yc)
    az, _, dist = pyproj.Geod(ellps="WGS84").inv(np.full(lon.shape, lon0), np.full(lat.shape, lat0),
                                                 lon, lat)
    az0, L, W = 15.0, 1000.0, 300.0
    along, across = dist * np.cos(np.radians(az - az0)), dist * np.sin(np.radians(az - az0))
    inside = (np.abs(along) <= L / 2) & (np.abs(across) <= W / 2)
    tif = _write(tmp_path / "ps.tif", inside.astype("float64"), Affine(px, 0, x00, 0, -px, y00),
                 crs=ps)
    kw = dict(points_crs=ps, length=L, width=W, azimuth=az0)
    t = sample_footprint(tif, [px0], [py0], frame="true", **kw)
    g = sample_footprint(tif, [px0], [py0], frame="grid", **kw)
    k_scale = (1 + np.sin(np.radians(70))) / (1 + np.sin(np.radians(lat0)))     # ~1.039
    assert t["frame"] == "true" and g["frame"] == "grid"
    # true frame: the same pixels as the geodesic rectangle, up to its boundary
    assert abs(int(t["n"][0]) - int(inside.sum())) <= 0.01 * inside.sum()
    assert t["mean"][0] > 0.99
    # grid frame: rotated by the convergence and too small by the scale factor
    assert g["mean"][0] < 0.75
    assert t["n"][0] / g["n"][0] == pytest.approx(k_scale ** 2, rel=0.02)
    assert g["n"][0] == pytest.approx(L * W / px ** 2, rel=0.02)
    # a circle has no direction: only the scale differs
    ct = sample_footprint(tif, [px0], [py0], points_crs=ps, radius=400.0, frame="true")
    cg = sample_footprint(tif, [px0], [py0], points_crs=ps, radius=400.0, frame="grid")
    assert ct["n"][0] / cg["n"][0] == pytest.approx(k_scale ** 2, rel=0.02)


def test_true_frame_on_utm_is_close_to_the_grid_frame(tmp_path):
    tif = _plane_tif(tmp_path, n=120)
    x, y = _rand_points(50, 30, 90, seed=11)
    kw = dict(points_crs=UTM, length=40.0, width=11.0, azimuth=37.0)
    t = sample_footprint(tif, x, y, frame="true", **kw)
    g = sample_footprint(tif, x, y, frame="grid", **kw)
    # 0.4 degrees of convergence over a 20 m half-length moves the ends by ~0.15 m:
    # a few boundary pixels change, the mean barely
    assert (np.abs(t["n"] - g["n"]) <= 12).all() and (t["n"] != g["n"]).any()
    np.testing.assert_allclose(t["mean"], g["mean"], atol=0.05)


# ---------------------------------------------------------------------------
# reference numbers from an independent implementation
# ---------------------------------------------------------------------------

REF = np.load(__file__.replace("test_sample_footprint.py", "data/sampler_reference.npz"))


def _reference_tif(tmp_path, px, n):
    """The analytic surface the reference numbers were computed on (Float32)."""
    x0, y0 = 500000.0, 4100000.0
    xx, yy = np.meshgrid(x0 + px * (0.5 + np.arange(n)), y0 - px * (0.5 + np.arange(n)))
    u, v = xx - x0, y0 - yy
    z = (1500 + 0.21 * u - 0.13 * v + 4e-4 * (u - 150) ** 2 - 2.5e-4 * (v - 180) ** 2
         + 3.0 * np.sin(u / 23.0) * np.cos(v / 31.0)).astype("float32")
    z[60:66, 90:97] = -9999.0
    path = tmp_path / f"ref_{px:g}m.tif"
    with rasterio.open(path, "w", driver="GTiff", height=n, width=n, count=1, dtype="float32",
                       crs=UTM, transform=Affine(px, 0, x0, 0, -px, y0), nodata=-9999.0) as d:
        d.write(z, 1)
    return str(path)


@pytest.mark.parametrize("tag,px,n,k", [("1m", 1.0, 400, 20), ("3m", 3.0, 200, 7)])
def test_bit_identical_to_an_independent_sampler_where_the_rules_agree(tmp_path, tag, px, n, k):
    """300 points (pixel edges and centers, beside a nodata patch, outside and near
    the border) sampled by a private pipeline's sampler: containing-pixel value,
    Horn slope and aspect over a 40 m window, and a 40 m x 11 m rectangle mean in the
    grid frame, moved to the point along the window's gradient. The two sets of rules
    agree on windows with every pixel valid and rectangles that fit the window; there
    the numbers are the same to the last bit. Where they differ, this package's rule
    is the stated one (docs/sampling.md)."""
    tif = _reference_tif(tmp_path, px, n)
    r = {key[:-len(tag) - 1]: REF[key] for key in REF.files if key.endswith("_" + tag)}
    x, y = r["x"], r["y"]
    v = sample_points(tif, x, y, points_crs=UTM, method="nearest")["value"]
    np.testing.assert_array_equal(v, r["value"])                       # NaN for NaN too
    g = sample_gradient(tif, x, y, points_crs=UTM, length=40.0, true_north=False)
    assert g["k"] == k
    full = g["count"] == (2 * k + 1) ** 2
    has = np.isfinite(r["slope"])
    np.testing.assert_array_equal(g["count"][has], r["count"][has])
    assert full.sum() > 200
    np.testing.assert_array_equal(g["slope_grid"][full], r["slope"][full])
    d = np.abs((g["aspect_grid"][full] - r["aspect"][full] + 180) % 360 - 180)
    assert d.max() < 1e-12
    f = sample_footprint(tif, x, y, points_crs=UTM, length=40.0, width=11.0,
                         azimuth=r["az_deg"], frame="grid", gradient=(g["dzdx"], g["dzdy"]))
    same = (r["fp_frac"] == 1) & np.isfinite(r["value_fp"])
    assert same.sum() > 200
    np.testing.assert_array_equal(f["n"][same], r["fp_count"][same])
    np.testing.assert_array_equal(f["mean_recentered"][same], r["value_fp"][same])
    # windows with nodata: the reference used the two separated sums there and is
    # tens of degrees off on this 1500 m surface; the plane fit is not
    part = has & ~full
    assert part.sum() >= 7
    assert np.abs(g["slope_grid"][part] - r["slope"][part]).min() > 15
    assert g["slope_grid"][part].max() < 30
