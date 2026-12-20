"""Array-level sampling and windowed gradients.

All offline, synthetic GeoTIFFs in tmp_path. Planes carry a large constant
(1500) on purpose: a gradient formula that lets the mean height leak in when
pixels are missing fails on it by tens of degrees.
"""

import warnings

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
    sample_gradient,
    sample_kernel,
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

@pytest.mark.parametrize("kw", [{"method": "nearest"}, {"method": "linear"}])
def test_sample_points_matches_sample_raster(tmp_path, kw):
    holes = (slice(30, 34), slice(40, 46))
    tif = _plane_tif(tmp_path, holes=holes)
    x, y = _rand_points(300, -3, 83, seed=1)
    x[:3], y[:3] = X0 + np.array([10.0, 10.5, 11.0]), Y0 + np.array([20.0, 20.5, 21.0])
    got = sample_points(tif, x, y, points_crs=UTM, **kw)
    ref = sample_raster(gpd.GeoDataFrame(geometry=gpd.points_from_xy(x, y), crs=UTM), tif, **kw)
    np.testing.assert_array_equal(got["value"], ref["plane"].to_numpy())
    assert np.isfinite(got["value"]).sum() > 200 and np.isnan(got["value"]).sum() > 5
    assert set(got) == {"value"}
    with pytest.raises(TypeError):
        sample_points(tif, x, y, points_crs=UTM, radius=2.5)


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


def _rect_windows(kx, ky, px, py, gx=GX, gy=GY, z0=1500.0, m=1):
    c, r = np.meshgrid(np.arange(-kx, kx + 1), np.arange(-ky, ky + 1))
    return np.repeat((z0 + gx * c * px + gy * r * py)[None], m, axis=0)


@pytest.mark.parametrize("kx,ky", [(22, 18), (20, 10), (1, 2), (3, 1)])
@pytest.mark.parametrize("px,py", [(1.0, -1.0), (0.9005, -1.1096), (-2.0, 3.0)])
def test_window_gradient_on_rectangular_windows(kx, ky, px, py):
    """A (2ky+1, 2kx+1) window on a plane gives the plane's gradient, full and
    with pixels missing; the default weights are horn_weights(kx, ky)."""
    Z = _rect_windows(kx, ky, px, py, m=2)
    Z[1, 0, :] = np.nan                                  # the first row missing
    gx, gy, count = window_gradient(Z, px, py)
    np.testing.assert_allclose(gx, GX, rtol=0, atol=1e-10)
    np.testing.assert_allclose(gy, GY, rtol=0, atol=1e-10)
    assert count.tolist() == [(2 * kx + 1) * (2 * ky + 1), (2 * kx + 1) * 2 * ky]
    w = horn_weights(kx, ky)
    assert w.shape == (2 * ky + 1, 2 * kx + 1) and w[ky, kx] == 0
    assert (w[ky, :] == 2).sum() == 2 * kx and (w[:, kx] == 2).sum() == 2 * ky
    np.testing.assert_array_equal(window_gradient(Z, px, py, weights=w)[0], gx)


def test_horn_weights_square_by_default():
    for k in (1, 2, 7, 20):
        np.testing.assert_array_equal(horn_weights(k), horn_weights(k, k))
    with pytest.raises(ValueError, match="at least 1"):
        horn_weights(2, 0)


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
    with pytest.raises(ValueError, match="2ky\\+1"):
        window_gradient(np.zeros((4, 4)), 1.0, -1.0)
    with pytest.raises(ValueError, match="2ky\\+1"):
        window_gradient(np.zeros((3, 4)), 1.0, -1.0)


# ---------------------------------------------------------------------------
# sample_gradient
# ---------------------------------------------------------------------------

def test_sample_gradient_on_a_plane_north_up_south_up_and_in_memory(tmp_path):
    x, y = _rand_points(200, -3, 83, seed=2)
    a = sample_gradient(_plane_tif(tmp_path), x, y, points_crs=UTM, k=4, frame="grid")
    b = sample_gradient(_plane_tif(tmp_path, south_up=True, name="south.tif"), x, y,
                        points_crs=UTM, k=4, frame="grid")
    c = sample_gradient(_mem(_plane_tif(tmp_path, name="p2.tif")), x, y, points_crs=UTM, k=4,
                        frame="grid")
    inside = (x >= X0) & (x < X0 + 80) & (y > Y0) & (y <= Y0 + 80)
    assert inside.sum() > 150 and (~inside).sum() > 5
    full = a["count"] == 81
    edge = inside & ~full
    assert full.sum() > 120 and edge.sum() > 5
    for g in (a, b, c):
        np.testing.assert_allclose(g["dzdx"][full], GX, rtol=0, atol=1e-10)
        np.testing.assert_allclose(g["dzdy"][full], GY, rtol=0, atol=1e-10)
        assert np.isnan(g["dzdx"][~inside]).all() and (g["count"][~inside] == 0).all()
        assert (g["kx"][~inside] == 0).all() and np.isnan(g["window_x"][~inside]).all()
        np.testing.assert_allclose(g["slope_grid"][full],
                                   np.degrees(np.arctan(np.hypot(GX, GY))), atol=1e-9)
        # the plane rises to the east and falls to the north: it faces west of north
        np.testing.assert_allclose(g["aspect_grid"][full],
                                   np.degrees(np.arctan2(-GX, -GY)) % 360, atol=1e-9)
        assert "dzde" not in g and "slope_true" not in g
        assert (g["kx"][inside] == 4).all() and (g["ky"][inside] == 4).all()
        # a window that crosses the raster's edge is not full: NaN
        assert np.isnan(g["dzdx"][edge]).all() and (g["count"][edge] < 81).all()
    np.testing.assert_array_equal(a["dzdx"], c["dzdx"])
    np.testing.assert_array_equal(a["count"], c["count"])


def test_aspect_is_the_downhill_direction(tmp_path):
    x, y = _centers(20, 1.0)
    tif = _write(tmp_path / "east.tif", 1500.0 - 0.5 * (x - X0), Affine(1, 0, X0, 0, -1, Y0 + 20))
    g = sample_gradient(tif, [X0 + 10.3], [Y0 + 9.6], points_crs=UTM, k=1, frame="grid")
    assert g["aspect_grid"][0] == pytest.approx(90.0)       # drops toward the east
    assert g["slope_grid"][0] == pytest.approx(np.degrees(np.arctan(0.5)))
    flat = _write(tmp_path / "flat.tif", np.full((20, 20), 7.0), Affine(1, 0, X0, 0, -1, Y0 + 20))
    f = sample_gradient(flat, [X0 + 10.3], [Y0 + 9.6], points_crs=UTM, k=1, frame="grid")
    assert f["slope_grid"][0] == 0 and np.isnan(f["aspect_grid"][0])


def test_sample_gradient_length_sets_k_and_tiling_changes_nothing(tmp_path):
    holes = (slice(30, 36), slice(40, 47))
    tif = _plane_tif(tmp_path, holes=holes)
    x, y = _rand_points(300, 0, 80, seed=4)
    a = sample_gradient(tif, x, y, points_crs=UTM, length=10.0, frame="grid")
    b = sample_gradient(tif, x, y, points_crs=UTM, length=10.0, frame="grid", block=16)
    assert (a["kx"] == 5).all() and (a["ky"] == 5).all()
    for key in ("dzdx", "dzdy", "count", "kx", "ky", "window_x", "window_y"):
        np.testing.assert_array_equal(a[key], b[key])
    full = a["count"] == 121
    near = (a["count"] < 121) & (a["count"] > 0)
    assert near.sum() > 20 and full.sum() > 100
    np.testing.assert_allclose(a["dzdx"][full], GX, rtol=0, atol=1e-10)
    assert np.isnan(a["dzdx"][near]).all()
    for bad in ({}, {"length": 10.0, "k": 2}, {"k": 0}, {"length": -1.0}, {"k": 2.5},
                {"k": (2, 3)}, {"length": [10.0, 20.0]}, {"length": np.nan}, {"k": True}):
        with pytest.raises(ValueError):
            sample_gradient(tif, x, y, points_crs=UTM, frame="grid", **bad)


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


def test_gradient_window_has_a_pixel_limit(tmp_path):
    tif = _plane_tif(tmp_path)
    with pytest.raises(ValueError, match="pixel limit"):
        sample_gradient(tif, [X0 + 40.0], [Y0 + 40.0], points_crs=UTM, k=600)


def test_true_north_gradient_needs_a_crs_it_can_use(tmp_path):
    """A raster with no CRS, or one on another prime meridian, cannot give a
    true-north gradient: a clear error that names the option that works."""
    x, y = _centers(20, 1.0)
    nocrs = _write(tmp_path / "nocrs.tif", _plane(x, y), Affine(1, 0, X0, 0, -1, Y0 + 20), crs=None)
    px, py = [X0 + 10.2], [Y0 + 10.3]
    with pytest.raises(ValueError, match="declares none; use frame='grid'"):
        sample_gradient(nocrs, px, py, points_crs=UTM, k=1, check_crs=False)
    g = sample_gradient(nocrs, px, py, points_crs=UTM, k=1, check_crs=False, frame="grid")
    np.testing.assert_allclose(g["dzdx"], GX, rtol=1e-9)
    # no CRS: the slope is taken from the gradient as it is
    assert g["slope_grid"][0] == pytest.approx(np.degrees(np.arctan(np.hypot(GX, GY))))
    paris = "EPSG:27572"                                   # NTF (Paris) / Lambert zone II
    ptif = _write(tmp_path / "paris.tif", _plane(x, y), Affine(1, 0, X0, 0, -1, Y0 + 20), crs=paris)
    with pytest.raises(NotImplementedError, match="Greenwich") as err:
        sample_gradient(ptif, px, py, points_crs=paris, k=1)
    assert "true_north" not in str(err.value) and "frame='grid'" in str(err.value)
    with pytest.raises(ValueError, match="frame must be one of"):
        sample_gradient(ptif, px, py, points_crs=paris, k=1, frame="north")
    geo = _write(tmp_path / "geo.tif", _plane(x, y), Affine(1e-5, 0, -117, 0, -1e-5, 36),
                 crs="EPSG:4326")
    with pytest.raises(ValueError, match="frame='grid' is not defined on a geographic"):
        sample_gradient(geo, [-116.99995], [35.99995], points_crs="EPSG:4326", k=1, frame="grid")


def test_in_memory_grid_from_a_file_matches_the_file_on_pixel_edges(tmp_path):
    n, a = 40, 0.3
    x0, y0 = 500000.1, 4100000.7
    xx, yy = np.meshgrid(x0 + (np.arange(n) + 0.5) * a, y0 - (np.arange(n) + 0.5) * a)
    z = 1500 + 2.0 * np.sin(xx * 3) + 0.7 * (yy - y0) ** 2
    tif = _write(tmp_path / "third.tif", z, Affine(a, 0, x0, 0, -a, y0))
    mem = rioxarray.open_rasterio(tif).squeeze("band", drop=True).load() * 1.0
    gx, gy = np.meshgrid(x0 + a * np.arange(3, n - 3), y0 - a * np.arange(3, n - 3))
    x, y = gx.ravel(), gy.ravel()                          # every point on a pixel corner
    a_ = sample_gradient(tif, x, y, points_crs=UTM, k=2, frame="grid")
    b_ = sample_gradient(mem, x, y, points_crs=UTM, k=2, frame="grid")
    np.testing.assert_array_equal(a_["dzdx"], b_["dzdx"])
    np.testing.assert_array_equal(a_["count"], b_["count"])


# ---------------------------------------------------------------------------
# reference numbers from an independent implementation
# ---------------------------------------------------------------------------

REF = np.load(__file__.replace("test_sample_gradient.py", "data/sampler_reference.npz"))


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
def test_matches_an_independent_sampler_where_the_rules_agree(tmp_path, tag, px, n, k):
    """Test 16 (this frozen fixture exists for a 40 m window only: k 20 on 1 m
    and k 7 on 3 m pixels). 300 points (pixel edges and centers, beside a nodata
    patch, outside and near the border) sampled by a private pipeline's sampler: containing-pixel value, and
    Horn slope and aspect over a 40 m window. The two sets of rules agree on windows
    with every pixel valid; there the values are equal and the slopes agree to 1e-12
    degrees, the room another platform's floating point needs. Where they
    differ, this package's rule is the stated one (docs/sampling.md)."""
    tif = _reference_tif(tmp_path, px, n)
    r = {key[:-len(tag) - 1]: REF[key] for key in REF.files if key.endswith("_" + tag)}
    x, y = r["x"], r["y"]
    v = sample_points(tif, x, y, points_crs=UTM, method="nearest")["value"]
    np.testing.assert_array_equal(v, r["value"])                       # NaN for NaN too
    g = sample_gradient(tif, x, y, points_crs=UTM, length=40.0, frame="grid")
    assert set(g["kx"][g["count"] > 0].tolist()) == {k} == set(g["ky"][g["count"] > 0].tolist())
    full = g["count"] == (2 * k + 1) ** 2
    has = np.isfinite(r["slope"])
    np.testing.assert_array_equal(g["count"][has], r["count"][has])
    assert full.sum() > 200
    np.testing.assert_allclose(g["slope_grid"][full], r["slope"][full], rtol=0, atol=1e-12)
    d = np.abs((g["aspect_grid"][full] - r["aspect"][full] + 180) % 360 - 180)
    assert d.max() < 1e-12
    # windows with nodata: the reference used the two separated sums there and is
    # tens of degrees off on this 1500 m surface; this package returns NaN there
    part = has & ~full
    assert part.sum() >= 7
    assert np.isnan(g["slope_grid"][part]).all()


# ---------------------------------------------------------------------------
# true east and north against an independent oracle
# ---------------------------------------------------------------------------

from _sampling_helpers import enu_plane, ground_pixel  # noqa: E402

B_E, C_N = 0.21, -0.13          # the oracle plane: dz/d(true east), dz/d(true north)

#: (name, CRS, lon, lat): a UTM raster 2.5 degrees off its central meridian, and a
#: polar stereographic raster at 85 N, 25 degrees off its central meridian
METER_GRIDS = [("utm", "EPSG:32611", -114.5, 36.1), ("polar", "EPSG:3413", -20.0, 85.0)]


def _center_points(xm, ym, px):
    """The middle pixel's center and points inside that pixel, within 0.2 m of it.
    Local east at a point ``d`` from the tangent point turns by about
    ``d tan(lat) / R`` against the tangent plane's east: 3.6e-7 at 0.2 m and 85 N."""
    d = min(0.4 * abs(px), 0.2)
    return xm + np.array([0.0, d, -d, 0.3 * d]), ym + np.array([0.0, -d, d, 0.7 * d])


@pytest.mark.parametrize("name,crs,lon,lat", METER_GRIDS)
@pytest.mark.parametrize("px", [0.5, 1.0, 3.0, 10.0, 30.0, 90.0])
@pytest.mark.parametrize("length", [10.0, 20.0, 40.0, 100.0])
def test_true_gradient_is_the_planes_on_meter_grids(tmp_path, name, crs, lon, lat, px, length):
    """Test 15 on meter rasters. The surface is a plane in PROJ's topocentric
    east and north about the middle pixel; dzde and dzdn are its coefficients.
    The tolerance 1e-6 covers the curvature of the grid over the window and the
    change of the local map within 0.2 m of the middle pixel's center."""
    n = int(2 * np.ceil(length / px / 2) + 9)
    tif, xm, ym, _ = enu_plane(tmp_path / "p.tif", crs, lon, lat, px, px, n, n, B_E, C_N)
    x, y = _center_points(xm, ym, px)
    g = sample_gradient(tif, x, y, points_crs=crs, length=length)
    np.testing.assert_allclose(g["dzde"], B_E, rtol=1e-6)
    np.testing.assert_allclose(g["dzdn"], C_N, rtol=1e-6)
    np.testing.assert_allclose(g["slope_true"], np.degrees(np.arctan(np.hypot(B_E, C_N))),
                               rtol=1e-6)
    np.testing.assert_allclose(g["aspect_true"], np.degrees(np.arctan2(-B_E, -C_N)) % 360,
                               atol=1e-4)


@pytest.mark.parametrize("name,crs,lon,lat", METER_GRIDS)
def test_south_up_and_west_left_give_the_north_up_gradient(tmp_path, name, crs, lon, lat):
    """Test 20, gradient part: the same plane on a north-up, a south-up and a
    west-left (negative x step) raster gives the same true-north gradient."""
    out = []
    for flips in ({}, {"south_up": True}, {"west_left": True},
                  {"south_up": True, "west_left": True}):
        tif, xm, ym, _ = enu_plane(tmp_path / f"p{len(out)}.tif", crs, lon, lat, 2.0, 2.0, 41, 41,
                                   B_E, C_N, **flips)
        x, y = _center_points(xm, ym, 2.0)
        out.append(sample_gradient(tif, x, y, points_crs=crs, k=5))
    for g in out[1:]:
        for key in ("dzde", "dzdn", "slope_true", "aspect_true", "slope_grid", "aspect_grid"):
            np.testing.assert_allclose(g[key], out[0][key], rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(out[0]["dzde"], B_E, rtol=1e-6)


# ---------------------------------------------------------------------------
# the window: per-axis half-widths in ground meters (spec of sample_gradient)
# ---------------------------------------------------------------------------

_oracle_ground_pixel = ground_pixel


@pytest.mark.parametrize("name,crs,lon,lat", METER_GRIDS)
@pytest.mark.parametrize("px", [0.5, 1.0, 3.0, 10.0, 30.0, 90.0])
def test_window_half_widths_follow_the_rule(tmp_path, name, crs, lon, lat, px):
    """Test 15, the window part: kx, ky, window_x, window_y equal the rule
    computed here from geodesic pixel lengths, for lengths 10, 20, 40, 100 m."""
    n = int(2 * np.ceil(100 / px / 2) + 9)
    tif, xm, ym, _ = enu_plane(tmp_path / "p.tif", crs, lon, lat, px, px, n, n, B_E, C_N)
    x, y = _center_points(xm, ym, px)
    gx, gy = _oracle_ground_pixel(crs, x, y, px, -px)
    for length in (10.0, 20.0, 40.0, 100.0):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            g = sample_gradient(tif, x, y, points_crs=crs, length=length)
        kx = np.maximum(1, np.floor(length / (2 * gx) * 1.002 + 0.5))
        ky = np.maximum(1, np.floor(length / (2 * gy) * 1.002 + 0.5))
        np.testing.assert_array_equal(g["kx"], kx)
        np.testing.assert_array_equal(g["ky"], ky)
        np.testing.assert_allclose(g["window_x"], (2 * kx + 1) * gx, rtol=1e-8)
        np.testing.assert_allclose(g["window_y"], (2 * ky + 1) * gy, rtol=1e-8)
        assert (g["count"] == (2 * kx + 1) * (2 * ky + 1)).all()


@pytest.mark.parametrize("ratio,k", [(0.5, 1), (1.5, 2), (2.5, 3), (20.5, 21)])
def test_half_integer_lengths_round_away_from_zero(tmp_path, ratio, k):
    """Test 17. In frame="grid" a length of exactly 2 * ratio pixels rounds half
    away from zero: L = 41 on 1 m pixels gives a 43 x 43 window."""
    tif = _plane_tif(tmp_path, n=60)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        g = sample_gradient(tif, [X0 + 30.2], [Y0 + 29.7], points_crs=UTM, length=2 * ratio,
                            frame="grid")
    assert g["kx"][0] == k and g["ky"][0] == k
    assert g["count"][0] == (2 * k + 1) ** 2
    np.testing.assert_allclose(g["window_x"], 2 * k + 1, rtol=1e-3)


def test_short_length_warns_and_40_m_on_1_m_does_not(tmp_path):
    """Test 17. A length under one pixel gives the 3 x 3 window and a warning;
    40 m on 1 m pixels gives 41 m and no warning."""
    tif = _plane_tif(tmp_path, n=60)
    with pytest.warns(UserWarning, match="more than 1.5 times the requested length"):
        g = sample_gradient(tif, [X0 + 30.2], [Y0 + 29.7], points_crs=UTM, length=0.4)
    assert g["kx"][0] == g["ky"][0] == 1
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        g = sample_gradient(tif, [X0 + 30.2], [Y0 + 29.7], points_crs=UTM, length=40.0)
    assert g["kx"][0] == g["ky"][0] == 20
    np.testing.assert_allclose(g["window_x"], 41.0, rtol=2e-3)


@pytest.mark.parametrize("px,length,k", [(2.0, 10.0, 3), (4.0, 20.0, 3), (8.0, 40.0, 3),
                                         (10.0, 30.0, 2), (30.0, 90.0, 2), (1.0, 41.0, 21)])
def test_nominal_half_integers_give_one_window_across_a_utm_zone(tmp_path, px, length, k):
    """The ground pixel of a UTM grid is the nominal size times 0.9990 to 1.0004.
    A length on a nominal half-integer gets the same half-width near the
    central meridian and 300 km from it."""
    for i, lon in enumerate((-117.0, -116.9, -114.5, -113.6)):
        tif, xm, ym, _ = enu_plane(tmp_path / f"p{i}.tif", "EPSG:32611", lon, 36.1, px, px,
                                   2 * k + 9, 2 * k + 9, B_E, C_N)
        g = sample_gradient(tif, [xm], [ym], points_crs="EPSG:32611", length=length)
        assert g["kx"][0] == k and g["ky"][0] == k, lon


def test_no_warning_on_the_knife_edge_of_15_m(tmp_path):
    """10 m on 3 m pixels spans 15 m, exactly 1.5 times the request on the nominal
    grid. With the EPS_K margin no easting of the zone warns."""
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        for i, lon in enumerate((-117.0, -116.0, -114.5, -113.6)):
            tif, xm, ym, _ = enu_plane(tmp_path / f"p{i}.tif", "EPSG:32611", lon, 36.1, 3.0, 3.0,
                                       11, 11, B_E, C_N)
            g = sample_gradient(tif, [xm], [ym], points_crs="EPSG:32611", length=10.0)
            assert g["kx"][0] == 2


def test_full_window_rule(tmp_path):
    """Test 19. One nodata pixel in the window gives NaN and a count one less
    than the window. A point within k pixels of the edge gives NaN."""
    holes = (np.array([40]), np.array([43]))
    tif = _plane_tif(tmp_path, n=80, holes=holes)
    x = X0 + np.array([40.5, 40.5, 2.5, 77.5, 40.5])
    y = Y0 + 80 - np.array([40.5, 50.5, 40.5, 40.5, 1.5])     # rows 40, 50, 40, 40, 1
    g = sample_gradient(tif, x, y, points_crs=UTM, k=4, frame="grid")
    assert g["count"].tolist() == [80, 81, 63, 63, 54]
    assert np.isnan(g["dzdx"][[0, 2, 3, 4]]).all() and np.isnan(g["dzdy"][[0, 2, 3, 4]]).all()
    np.testing.assert_allclose(g["dzdx"][1], GX, atol=1e-10)


# ---------------------------------------------------------------------------
# geographic and foot rasters
# ---------------------------------------------------------------------------

FT_US = 0.3048006096012192


def _unit_rasters(tmp_path, lon=-118.3, lat=34.1):
    """The same true-east/north plane on a UTM meter raster, a California zone 5
    US-foot raster with heights in US feet, and an EPSG:4326 raster with heights
    in meters, all with pixels of about 1 m."""
    utm, xu, yu, _ = enu_plane(tmp_path / "utm.tif", "EPSG:32611", lon, lat, 1.0, 1.0, 61, 61,
                               B_E, C_N)
    ft, xf, yf, _ = enu_plane(tmp_path / "ft.tif", "EPSG:2229", lon, lat, 3.0, 3.0, 61, 61,
                              B_E, C_N, height_unit=FT_US)
    geo, xg, yg, _ = enu_plane(tmp_path / "geo.tif", "EPSG:4326", lon, lat, 1e-5, 1e-5, 61, 61,
                               B_E, C_N)
    return {"utm": (utm, "EPSG:32611", xu, yu, {}),
            "ft": (ft, "EPSG:2229", xf, yf, {"declared_crs": "EPSG:2229+6360"}),
            "geo": (geo, "EPSG:4326", xg, yg, {})}


def test_meter_foot_and_degree_rasters_give_one_ground_gradient(tmp_path):
    """Test 9, gradient part. A US-foot grid with US-foot heights (declared by a
    compound CRS) and a degree raster give the plane's dzde, dzdn, as the meter
    raster does, within 1e-6 relative."""
    for name, (tif, crs, xm, ym, kw) in _unit_rasters(tmp_path).items():
        d = 1e-7 if name == "geo" else 0.1
        g = sample_gradient(tif, [xm, xm + d], [ym, ym - d], points_crs=crs, length=20.0, **kw)
        np.testing.assert_allclose(g["dzde"], B_E, rtol=1e-6, err_msg=name)
        np.testing.assert_allclose(g["dzdn"], C_N, rtol=1e-6, err_msg=name)
        np.testing.assert_allclose(g["window_x"], 21.0, atol=2.0, err_msg=name)
        if name == "geo":
            assert "slope_grid" not in g
        else:
            # slope_grid converts both units to meters: on these grids it is within
            # the scale factor (1e-3) of the true slope
            np.testing.assert_allclose(g["slope_grid"], g["slope_true"], rtol=2e-3, err_msg=name)


def test_foot_heights_without_their_unit_are_taken_as_meters(tmp_path):
    """The same foot raster with a 2-D header and no declaration: heights are taken
    as meters (logged), so the ground gradient is 1 / 0.3048 too steep. This is the
    published rule of assess.height_unit_factor."""
    tif, crs, xm, ym, _ = _unit_rasters(tmp_path)["ft"]
    g = sample_gradient(tif, [xm], [ym], points_crs=crs, length=20.0)
    np.testing.assert_allclose(g["dzde"], B_E / FT_US, rtol=1e-6)


def _sine(tmp_path, crs, T, n_cols, n_rows, name):
    """z = 1500 + 20 sin(E / 37) cos(N / 53) in a topocentric frame at the
    raster's center."""
    from _sampling_helpers import topocentric

    j, i = np.meshgrid(np.arange(n_cols), np.arange(n_rows))
    xc, yc = T.c + (j + 0.5) * T.a, T.f + (i + 0.5) * T.e
    xm, ym = T.c + (n_cols // 2 + 0.5) * T.a, T.f + (n_rows // 2 + 0.5) * T.e
    c = pyproj.CRS(crs)
    lon0, lat0 = pyproj.Transformer.from_crs(c, c.geodetic_crs.to_2d(), always_xy=True).transform(
        xm, ym)
    e, nn = topocentric(crs, lon0, lat0)(xc, yc)
    z = 1500.0 + 20.0 * np.sin(e / 37.0) * np.cos(nn / 53.0)
    return _write(tmp_path / name, z, T, crs=crs), z, xm, ym


@pytest.mark.parametrize("case", ["1x2m", "nad83_1e-5deg"])
def test_non_square_and_geographic_pixels(tmp_path, case):
    """Test 18. On 1 x 2 m pixels and on 1e-5 degree pixels at latitude 36.1
    (0.90 x 1.11 m on the ground) a 40 m window has kx != ky, each axis spans
    0 to 2 ground pixels more than the request (plus the EPS_K margin), and the
    gradient equals window_gradient applied here to the same pixels."""
    if case == "1x2m":
        crs, T = "EPSG:32611", Affine(1.0, 0, 560000.0, 0, -2.0, 4100000.0)
    else:
        crs, T = "EPSG:4269", Affine(1e-5, 0, -117.0005, 0, -1e-5, 36.1005)
    tif, z, xm, ym = _sine(tmp_path, crs, T, 101, 101, "s.tif")
    g = sample_gradient(tif, [xm], [ym], points_crs=crs, length=40.0)
    kx, ky = int(g["kx"][0]), int(g["ky"][0])
    assert kx != ky
    gx_m, gy_m = _oracle_ground_pixel(crs, xm, ym, T.a, T.e)
    for w, gm, k in ((g["window_x"][0], gx_m, kx), (g["window_y"][0], gy_m, ky)):
        assert -1e-9 <= w - 40.0 <= 2 * gm + 40.0 * 2e-3, (w, gm)
        np.testing.assert_allclose(w, (2 * k + 1) * gm, rtol=1e-8)
    r, c = 50, 50                                          # the middle pixel
    Z = z[r - ky:r + ky + 1, c - kx:c + kx + 1]
    ex, ey, _ = window_gradient(Z, T.a, T.e)
    np.testing.assert_allclose([g["dzdx"][0], g["dzdy"][0]], [ex, ey], rtol=1e-12)
    if case == "nad83_1e-5deg":
        assert (kx, ky) == (22, 18)
        np.testing.assert_allclose(gx_m, 0.9005, atol=5e-5)


@pytest.mark.parametrize("lat", [36.1, 70.0])
@pytest.mark.parametrize("arcsec", [1.0, 3.0])
def test_true_gradient_on_degree_rasters(tmp_path, lat, arcsec):
    """The topocentric plane on EPSG:4326 rasters of 1 and 3 arc-second pixels:
    dzde, dzdn within 1e-6 relative of the plane's coefficients."""
    px = arcsec / 3600.0
    tif, xm, ym, _ = enu_plane(tmp_path / "g.tif", "EPSG:4326", 20.0, lat, px, px, 31, 31,
                               B_E, C_N)
    g = sample_gradient(tif, [xm, xm + px * 0.01], [ym, ym + px * 0.01], points_crs="EPSG:4326",
                        k=2)
    np.testing.assert_allclose(g["dzde"], B_E, rtol=1e-6)
    np.testing.assert_allclose(g["dzdn"], C_N, rtol=1e-6)


def test_window_extents_are_returned_with_nan_where_there_is_no_map(tmp_path):
    """frame="grid" needs no local map for the gradient. window_x and window_y are
    returned for every call, NaN only at the points without a map: a point 0.2 m
    from the pole of a polar stereographic grid, every point of a raster with no
    CRS, on a non-Greenwich prime meridian or with west and south axes. A point
    with a map keeps the extent it has in a call of its own."""
    z = np.zeros((60, 60))
    polar = _write(tmp_path / "polar.tif", z, Affine(100.0, 0, -3000.0, 0, -100.0, 3000.0),
                   crs="EPSG:3413")
    far, near = (2500.0, 0.0), (0.2, 0.0)
    alone = sample_gradient(polar, [far[0]], [far[1]], points_crs="EPSG:3413", k=1,
                            frame="grid")
    both = sample_gradient(polar, [far[0], near[0]], [far[1], near[1]], points_crs="EPSG:3413",
                           k=1, frame="grid")
    assert np.isfinite(alone["window_x"][0]) and np.isfinite(alone["window_y"][0])
    assert both["window_x"][0] == alone["window_x"][0]
    assert both["window_y"][0] == alone["window_y"][0]
    assert np.isnan(both["window_x"][1]) and np.isnan(both["window_y"][1])
    assert np.isfinite(both["dzdx"]).all()
    T = Affine(1, 0, X0, 0, -1, Y0 + 20)
    for crs, pcrs, kw in ((None, UTM, {"check_crs": False}), ("EPSG:27572", "EPSG:27572", {}),
                          ("EPSG:22275", "EPSG:22275", {})):
        tif = _write(tmp_path / "w.tif", np.zeros((20, 20)), T, crs=crs)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            g = sample_gradient(tif, [X0 + 10.2, X0 + 5.5], [Y0 + 10.3, Y0 + 5.5],
                                points_crs=pcrs, k=1, frame="grid", **kw)
        assert np.isnan(g["window_x"]).all() and np.isnan(g["window_y"]).all(), crs
        assert np.isfinite(g["dzdx"]).all(), crs


def test_points_crs_may_be_none_only_with_check_crs_false(tmp_path):
    """On a raster with no CRS, check_crs=False takes the points as in the raster's
    frame, so points_crs=None is accepted there, with the unchecked-call warning,
    by every function. With the check on, None still raises."""
    x, y = _centers(20, 1.0)
    nocrs = _write(tmp_path / "nocrs.tif", _plane(x, y), Affine(1, 0, X0, 0, -1, Y0 + 20),
                   crs=None)
    px, py = [X0 + 10.2], [Y0 + 10.3]
    with pytest.warns(UserWarning, match="check_crs=False"):
        g = sample_gradient(nocrs, px, py, points_crs=None, k=1, frame="grid", check_crs=False)
    np.testing.assert_allclose(g["dzdx"], GX, rtol=1e-9)
    with pytest.warns(UserWarning, match="check_crs=False"):
        k = sample_kernel(nocrs, px, py, points_crs=None, shape="rectangle", length=3.0,
                          width=3.0, azimuth=0.0, frame="grid", check_crs=False)
    assert k["count"][0] == 16
    with pytest.warns(UserWarning, match="check_crs=False"):
        v = sample_points(nocrs, px, py, points_crs=None, check_crs=False)["value"]
    np.testing.assert_allclose(v, _plane(np.array(px), np.array(py)), rtol=1e-12)
    for call in (lambda: sample_gradient(nocrs, px, py, points_crs=None, k=1, frame="grid"),
                 lambda: sample_points(nocrs, px, py, points_crs=None)):
        with pytest.raises(ValueError, match="points_crs is required"):
            call()
