"""sample_kernel: statistics over a rectangle or an ellipse of stated ground size.

Oracles are independent of the code under test: shapely areas of kernel polygons
built with ``pyproj.Geod.fwd``, closed forms on planes and quadratics, and hand
area-weighted means. None of them calls ``grid_jacobian`` or
``geographic_jacobian``.
"""

import warnings

import numpy as np
import pyproj
import pytest
import rasterio
import shapely
from _sampling_helpers import (
    geod_ellipse_ring,
    geod_kernel_corners,
    grid_about,
    ground_pixel,
    topocentric,
    write_tif,
)
from rasterio.transform import Affine

import groundcontrol.sample as gs
from groundcontrol.sample import sample_gradient, sample_kernel, sample_points

UTM = "EPSG:32611"
SIZES = [(10, 11), (20, 11), (40, 11), (11, 11), (0.3, 0.2), (300, 100)]
PIXELS = [0.5, 1, 3, 10, 30, 90]
ALL_STATS = ("mean", "median", "stdev", "nmad", "min", "max")


def _random_raster(path, crs, lon, lat, px, py, n_cols, n_rows=None, seed=0, nodata=None,
                   **flips):
    n_rows = n_cols if n_rows is None else n_rows
    T, xc, yc, xm, ym = grid_about(crs, lon, lat, px, py, n_cols, n_rows, **flips)
    z = 1000.0 + np.random.default_rng(seed).uniform(0, 100, xc.shape)
    return write_tif(path, z, T, crs, nodata=nodata), z, T, xm, ym


# ---------------------------------------------------------------------------
# test 1, true frame: weights against kernels built with pyproj.Geod.fwd
# ---------------------------------------------------------------------------

TRUE_CASES = [
    ("utm_off_cm", "EPSG:32611", -114.5, 36.1, 1.0),
    ("ftus_state_plane", "EPSG:2229", -118.3, 34.1, 3.0),
    ("3413_85n", "EPSG:3413", -20.0, 85.0, 1.0),
    ("3031_80s", "EPSG:3031", 30.0, -80.0, 1.0),
    ("4326_60n", "EPSG:4326", 10.0, 60.0, 1e-5),
]
TRUE_KERNELS = [("rectangle", 40.0, 11.0, 30.0), ("ellipse", 20.0, 11.0, 120.0),
                ("rectangle", 11.0, 40.0, 300.0)]
N_RING = 16384


def _geod_linear_map(crs, x, y):
    """CRS units per ground meter (east, north) at the point, by finite steps of
    1 m with pyproj.Geod.fwd. Used only to measure the footprint's curvature."""
    crs = pyproj.CRS.from_user_input(crs)
    to_geo = pyproj.Transformer.from_crs(crs, crs.geodetic_crs.to_2d(), always_xy=True)
    back = pyproj.Transformer.from_crs(crs.geodetic_crs.to_2d(), crs, always_xy=True)
    geod = crs.get_geod()
    lon, lat = to_geo.transform(x, y)
    J = np.empty((2, 2))
    for k, az in enumerate((90.0, 0.0)):
        lo, la, _ = geod.fwd(lon, lat, az, 1.0)
        X, Y = back.transform(lo, la)
        J[:, k] = (X - x, Y - y)
    return J


def _ring_offsets(shape, L, W, az):
    """Ground offsets (east, north) of the oracle's ring points, as the helper
    functions build them with Geod.fwd (bearing and distance from the point)."""
    if shape == "rectangle":
        half = 0.5 * np.hypot(L, W)
        t = np.degrees(np.arctan2(W, L))
        b = np.radians(az + np.array([t, 180.0 - t, 180.0 + t, -t]))
        return np.c_[half * np.sin(b), half * np.cos(b)]
    th = 2 * np.pi * np.arange(N_RING) / N_RING
    s, t = 0.5 * L * np.cos(th), 0.5 * W * np.sin(th)
    a = np.radians(az)
    return np.c_[s * np.sin(a) + t * np.cos(a), s * np.cos(a) - t * np.sin(a)]


@pytest.mark.parametrize("name,crs,lon,lat,px", TRUE_CASES)
def test_true_frame_weights_against_geodesic_kernels(tmp_path, name, crs, lon, lat, px):
    """Test 1, true frame. The kernel's corners (rectangle) or a 16,384-point ring
    (ellipse) are built with pyproj.Geod.fwd from the point and transformed to the
    raster CRS. shapely gives the area of that polygon in each pixel. The package's
    weights must match within sqrt(2) times the footprint's curvature, which is the
    largest distance between the geodesic ring and the same ring under a linear map
    measured by 1 m Geod.fwd steps, plus the ring's sagitta. The curvature is under
    1e-3 of a pixel in every case. A transposed map or a wrong convergence sign
    moves the kernel by about a pixel. sample_kernel's mean then equals the
    weighted mean of the pixels with these weights."""
    n = 161
    tif, z, T, xm, ym = _random_raster(tmp_path / "r.tif", crs, lon, lat, px, px, n, seed=3)
    rng = np.random.default_rng(1)
    x = xm + rng.uniform(-10, 10, 4) * px
    y = ym + rng.uniform(-10, 10, 4) * px
    kind = gs._crs_kind(pyproj.CRS.from_user_input(crs))
    a, c, e, f = T.a, T.c, T.e, T.f
    worst = 0.0
    for shape, L, W, az in TRUE_KERNELS:
        A = gs._local_map(pyproj.CRS.from_user_input(crs), kind, x, y)
        G = A / np.array([a, e])[None, :, None]
        B = gs._kernel_frame(G, L, W, az)
        kc, kr = gs._kernel_reach(B, shape)
        col, _ = gs._floor_index(x, a, c, n)
        row, _ = gs._floor_index(y, e, f, n)
        du, dv = (x - c) / a - col, (y - f) / e - row
        got = sample_kernel(tif, x, y, points_crs=crs, shape=shape, length=L, width=W,
                            azimuth=az, stats=("mean",), min_valid_fraction=0.0)
        for i in range(len(x)):
            K, R = int(kc[i]), int(kr[i])
            w = gs._floor_weights(gs._kernel_weights(du[i:i + 1], dv[i:i + 1], B[i:i + 1],
                                                     shape, K, R))[0]
            if shape == "rectangle":
                ring = geod_kernel_corners(crs, x[i], y[i], L, W, az)
            else:
                ring = geod_ellipse_ring(crs, x[i], y[i], L, W, az, n=N_RING)
            pix = np.c_[(ring[:, 0] - c) / a - col[i], (ring[:, 1] - f) / e - row[i]]
            lin = (_ring_offsets(shape, L, W, az) @ _geod_linear_map(crs, x[i], y[i]).T
                   / [a, e] + [du[i], dv[i]])
            curvature = np.hypot(*(pix - lin).T).max()
            sagitta = 0.0 if shape == "rectangle" else (
                (max(L, W) / 2) * np.pi ** 2 / (2 * N_RING ** 2)
                * np.linalg.norm(G[i], 2) * np.sqrt(2))
            tol = np.sqrt(2) * curvature + sagitta + 1e-9
            assert curvature < 1e-3, (name, shape, curvature)
            poly = shapely.Polygon(pix)
            cc, rr = np.meshgrid(np.arange(-K, K + 1.0), np.arange(-R, R + 1.0))
            boxes = shapely.box(cc.ravel(), rr.ravel(), cc.ravel() + 1, rr.ravel() + 1)
            oracle = shapely.area(shapely.intersection(boxes, poly)).reshape(cc.shape)
            assert oracle.sum() == pytest.approx(poly.area, rel=1e-9)   # window holds it
            err = np.abs(w - oracle).max()
            assert err <= tol, (name, shape, err, tol)
            worst = max(worst, err)
            Zw = z[row[i] - R:row[i] + R + 1, col[i] - K:col[i] + K + 1]
            assert got["mean"][i] == pytest.approx((w * Zw).sum() / w.sum(), rel=1e-12)
            assert got["count"][i] == (w > 0).sum()
    print(name, "largest weight difference", worst)


# ---------------------------------------------------------------------------
# test 3: the full-kernel rule
# ---------------------------------------------------------------------------

def _n_kernels(L, W, px):
    """600 kernels per size, fewer where one window is large, to keep each case
    near 12 million window pixels."""
    side = 2 * np.ceil(np.hypot(L, W) / (2 * px * 0.9996)) + 3
    return int(min(600, max(40, 12e6 // side ** 2)))


@pytest.mark.parametrize("L,W", SIZES)
def test_full_kernel_rule(tmp_path, L, W):
    """Test 3. Oblique kernels on an all-valid raster have valid_fraction exactly
    1.0 and a finite mean at min_valid_fraction=1.0. With the containing pixel of
    every point set to nodata, every kernel has valid_fraction < 1 and a NaN mean.
    600 kernels per size, and 40 to 600 where a window holds over 20,000 pixels."""
    rng = np.random.default_rng(int(L * 10 + W))
    for px in PIXELS:
        m = _n_kernels(L, W, px)
        n = int(np.hypot(L, W) / px) + 70
        tif, z, T, xm, ym = _random_raster(tmp_path / "v.tif", UTM, -114.5, 36.1, px, px, n,
                                           seed=4, nodata=-9999.0)
        x = xm + rng.uniform(-25, 25, m) * px
        y = ym + rng.uniform(-25, 25, m) * px
        az = rng.uniform(0, 360, m)
        kw = dict(points_crs=UTM, shape="rectangle", length=L, width=W, azimuth=az)
        full = sample_kernel(tif, x, y, **kw)
        assert (full["valid_fraction"] == 1.0).all(), (px, (full["valid_fraction"] < 1).sum())
        assert np.isfinite(full["mean"]).all()
        col = np.floor((x - T.c) / T.a).astype(int)
        row = np.floor((y - T.f) / T.e).astype(int)
        holed = z.copy()
        holed[row, col] = -9999.0
        tif2 = write_tif(tmp_path / "h.tif", holed, T, UTM, nodata=-9999.0)
        part = sample_kernel(tif2, x, y, **kw)
        assert (part["valid_fraction"] < 1.0).all() and np.isnan(part["mean"]).all(), px


def test_lattice_kernel_with_nodata_all_around_is_full(tmp_path):
    """Test 3 and 4 in grid frame on a raster: a 40 x 10 pixel kernel with its edges on
    pixel edges, with nodata in every pixel just outside it, is full and counts 400."""
    px = 0.25
    T, xc, yc, xm, ym = grid_about(UTM, -117.0, 40.0, px, px, 60, 60)
    z = np.full(xc.shape, -9999.0)
    # kernel 40 rows (azimuth 0, length along grid y) by 10 columns, centered on a corner
    r0, c0 = 10, 25
    z[r0:r0 + 40, c0:c0 + 10] = 7.0
    tif = write_tif(tmp_path / "lat.tif", z, T, UTM, nodata=-9999.0)
    x = np.array([T.c + (c0 + 5) * T.a])
    y = np.array([T.f + (r0 + 20) * T.e])
    for az in (0.0, 180.0):
        k = sample_kernel(tif, x, y, points_crs=UTM, shape="rectangle", length=40 * px,
                          width=10 * px, azimuth=az, frame="grid")
        assert k["count"][0] == 400 and k["valid_fraction"][0] == 1.0 and k["mean"][0] == 7.0


# ---------------------------------------------------------------------------
# test 5: the plane identity
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("L,W", SIZES)
@pytest.mark.parametrize("shape", ["rectangle", "ellipse"])
def test_offsets_correct_a_mean_to_the_point_on_a_plane(tmp_path, shape, L, W):
    """Test 5. On z = 1500 + b (x - x0) + c (y - y0), linear in CRS units, the mean
    minus b off_x minus c off_y equals z at the point within 1e-9 max|z|, for full
    kernels and for partly valid kernels across a nodata stripe at
    min_valid_fraction 0."""
    b, c = 0.043, -0.027
    rng = np.random.default_rng(int(L * 7 + W))
    partial = 0
    for px in PIXELS:
        n = int(np.hypot(L, W) / px) + 50
        T, xc, yc, xm, ym = grid_about(UTM, -114.5, 36.1, px, px, n, n)
        z = 1500 + b * (xc - xm) + c * (yc - ym)
        stripe = n // 2 + 3
        z[:, stripe] = -9999.0
        tif = write_tif(tmp_path / "pl.tif", z, T, UTM, nodata=-9999.0)
        m = 40
        x = xm + rng.uniform(-15, 15, m) * px
        y = ym + rng.uniform(-15, 15, m) * px
        k = sample_kernel(tif, x, y, points_crs=UTM, shape=shape, length=L, width=W,
                          azimuth=rng.uniform(0, 360, m), min_valid_fraction=0.0)
        want = 1500 + b * (x - xm) + c * (y - ym)
        got = k["mean"] - b * k["off_x"] - c * k["off_y"]
        ok = k["count"] > 0        # a kernel inside the one-pixel stripe has no valid pixel
        assert ok.sum() >= m // 2
        err = np.abs(got - want)[ok].max()
        assert err <= 1e-9 * 1500 * 1.1, (px, err)
        partial += int(((k["valid_fraction"] > 0) & (k["valid_fraction"] < 1)).sum())
    assert partial > 0


# ---------------------------------------------------------------------------
# test 6: a quadratic surface against the closed-form mean
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("crs,lon,lat", [(UTM, -114.5, 36.1), ("EPSG:3413", -20.0, 85.0)])
@pytest.mark.parametrize("L,W", [(40.0, 11.0), (11.0, 40.0), (300.0, 100.0)])
def test_quadratic_surface_mean(tmp_path, crs, lon, lat, L, W):
    """Test 6. z = 1500 + q E N in true east and north about the raster's center
    (PROJ topocentric). Over a rectangle centered on (Ep, Np) with its length along
    u = (sin a, cos a), the mean of E N is Ep Np + (L^2 - W^2) sin(2a) / 24. The
    test asserts first that the difference between azimuths +30 and -30,
    q (L^2 - W^2) sin(60) / 12, is at least 5 times the tolerance
    4 (L + W) p^2 max|grad z| / (L W). Points are within 10 m of the center, on 0.5 m
    pixels, 2.5 degrees off the UTM central meridian and 25 degrees off that of
    EPSG:3413."""
    px, q = 0.5, 0.01
    n = int(np.hypot(L, W) / px) + 60
    T, xc, yc, xm, ym = grid_about(crs, lon, lat, px, px, n, n)
    enu = topocentric(crs, lon, lat)
    E, N = enu(xc, yc)
    tif = write_tif(tmp_path / "q.tif", 1500 + q * E * N, T, crs)
    rng = np.random.default_rng(2)
    x = xm + rng.uniform(-10, 10, 12)
    y = ym + rng.uniform(-10, 10, 12)
    Ep, Np = enu(x, y)
    max_grad = q * (np.hypot(Ep, Np).max() + np.hypot(L, W) / 2)
    tol = 4 * (L + W) * px ** 2 * max_grad / (L * W)
    signal = q * abs(L ** 2 - W ** 2) * np.sin(np.radians(60)) / 12
    assert signal >= 5 * tol, (signal, tol)
    for az in (30.0, -30.0):
        k = sample_kernel(tif, x, y, points_crs=crs, shape="rectangle", length=L, width=W,
                          azimuth=az)
        want = 1500 + q * (Ep * Np + (L ** 2 - W ** 2) * np.sin(np.radians(2 * az)) / 24)
        assert np.abs(k["mean"] - want).max() <= tol, (az, np.abs(k["mean"] - want).max(), tol)


# ---------------------------------------------------------------------------
# tests 7 and 8: azimuth and per-point arrays
# ---------------------------------------------------------------------------

def test_azimuth_wraps_and_quarter_turns(tmp_path):
    """Test 7. A rectangle at a equals the one at a + 180, a - 180 and a + 360, for a
    in {0, 1e-9, 89.999, 179.999, 359.999}; L x W at a equals W x L at a + 90."""
    tif, z, T, xm, ym = _random_raster(tmp_path / "r.tif", UTM, -114.5, 36.1, 1.0, 1.0, 121)
    rng = np.random.default_rng(6)
    x = xm + rng.uniform(-20, 20, 50)
    y = ym + rng.uniform(-20, 20, 50)
    kw = dict(points_crs=UTM, shape="rectangle", stats=ALL_STATS)
    exact, close = 0, 0
    for a in (0.0, 1e-9, 89.999, 179.999, 359.999):
        ref = sample_kernel(tif, x, y, length=40, width=11, azimuth=a, **kw)
        for b in (a + 180, a - 180, a + 360):
            other = sample_kernel(tif, x, y, length=40, width=11, azimuth=b, **kw)
            for key in ref:
                np.testing.assert_allclose(other[key], ref[key], rtol=1e-12, atol=1e-12,
                                           err_msg=f"{a} {b} {key}")
                exact += int(np.array_equal(other[key], ref[key]))
                close += 1
        turned = sample_kernel(tif, x, y, length=11, width=40, azimuth=a + 90, **kw)
        for key in ("mean", "median", "stdev", "nmad", "min", "max", "off_x", "off_y"):
            np.testing.assert_allclose(turned[key], ref[key], rtol=1e-12, atol=1e-12)
        assert (turned["count"] == ref["count"]).all()
    print(f"azimuth wraps: {exact} of {close} result arrays bit-equal, all within 1e-12")


def test_per_point_arrays_equal_scalar_calls(tmp_path):
    """Test 8. Per-point length, width and azimuth give exactly the per-point scalar
    results; a disc gives the same result with and without an azimuth."""
    tif, z, T, xm, ym = _random_raster(tmp_path / "r.tif", UTM, -114.5, 36.1, 1.0, 1.0, 121)
    rng = np.random.default_rng(8)
    m = 12
    x = xm + rng.uniform(-20, 20, m)
    y = ym + rng.uniform(-20, 20, m)
    L = rng.uniform(5, 40, m)
    W = rng.uniform(3, 30, m)
    az = rng.uniform(-400, 400, m)
    for shape in ("rectangle", "ellipse"):
        arr = sample_kernel(tif, x, y, points_crs=UTM, shape=shape, length=L, width=W,
                            azimuth=az, stats=ALL_STATS, min_valid_fraction=0.0)
        for i in range(m):
            one = sample_kernel(tif, x[i:i + 1], y[i:i + 1], points_crs=UTM, shape=shape,
                                length=L[i], width=W[i], azimuth=az[i], stats=ALL_STATS,
                                min_valid_fraction=0.0)
            for key in arr:
                assert np.array_equal(arr[key][i:i + 1], one[key], equal_nan=True), key
    disc = dict(points_crs=UTM, shape="ellipse", length=L, width=L, stats=ALL_STATS)
    a = sample_kernel(tif, x, y, **disc)
    b = sample_kernel(tif, x, y, azimuth=az, **disc)
    for key in a:
        assert np.array_equal(a[key], b[key], equal_nan=True), key


# ---------------------------------------------------------------------------
# test 9: meter, foot and degree rasters
# ---------------------------------------------------------------------------

UNIT_GRIDS = [
    ("meter_utm", "EPSG:32611", 1.0, 1.0),
    ("ftus_state_plane", "EPSG:2229", 3.0, 3.0),
    ("degree_4326", "EPSG:4326", 1e-5, 1e-5),
]


@pytest.mark.parametrize("shape,L,W", [("rectangle", 40.0, 11.0), ("ellipse", 25.0, 25.0)])
def test_meter_foot_and_degree_rasters_give_one_kernel(tmp_path, shape, L, W):
    """Test 9, kernel part. One plane in true east and north, heights in meters,
    written on a meter, a US-foot and a degree raster near (-118.3, 34.1). The
    offset-corrected mean equals the plane at the point, with the grid gradient from
    a 3 x 3 window. The tolerance is the second-order term of east and north in the
    grid coordinates over the kernel, |grad z| r^2 (1 + tan(lat)) / (2 R) with r the
    half-diagonal and R = 6.37e6 m, and at least 1e-9 max|z|. Feet taken as meters
    would be off by meters. count times the ground pixel area lies
    between L W and the area of the kernel dilated by a pixel diagonal, the bound
    for pixels that touch the kernel."""
    lon0, lat0 = -118.3, 34.1
    area = L * W if shape == "rectangle" else np.pi * L * W / 4
    for name, crs, px, py in UNIT_GRIDS:
        T, xc, yc, xm, ym = grid_about(crs, lon0, lat0, px, py, 161, 161)
        enu = topocentric(crs, lon0, lat0)
        E, N = enu(xc, yc)
        tif = write_tif(tmp_path / f"{name}.tif", 1500 + 0.21 * E - 0.13 * N, T, crs)
        rng = np.random.default_rng(10)
        x = xm + rng.uniform(-10, 10, 8) * px
        y = ym + rng.uniform(-10, 10, 8) * py
        k = sample_kernel(tif, x, y, points_crs=crs, shape=shape, length=L, width=W,
                          azimuth=35.0)
        g = sample_gradient(tif, x, y, points_crs=crs, k=1)
        Ep, Np = enu(x, y)
        got = k["mean"] - g["dzdx"] * k["off_x"] - g["dzdy"] * k["off_y"]
        r_half = np.hypot(L, W) / 2
        tol = max(1.5e-6, np.hypot(0.21, 0.13) * r_half ** 2
                  * (1 + np.tan(np.radians(lat0))) / (2 * 6.37e6))
        assert np.abs(got - (1500 + 0.21 * Ep - 0.13 * Np)).max() <= tol, name
        gx, gy = ground_pixel(crs, x, y, T.a, T.e)
        r = np.hypot(gx, gy)
        if shape == "rectangle":
            dilated = L * W + 2 * r * (L + W) + np.pi * r ** 2
        else:
            dilated = np.pi * (L / 2 + r) * (W / 2 + r)
        px_area = gx * gy
        assert (k["count"] * px_area >= area * (1 - 1e-6)).all(), name
        assert (k["count"] * px_area <= dilated).all(), name


# ---------------------------------------------------------------------------
# test 13: negative heights and a nodata near -3.4e38
# ---------------------------------------------------------------------------

def test_negative_heights_and_large_negative_nodata(tmp_path):
    """Test 13. A -86 m plane with float32 nodata -3.4028235e38 in a stripe: min, max
    and mean are those of the valid pixels and no nodata value enters."""
    T, xc, yc, xm, ym = grid_about(UTM, -116.8, 36.4, 1.0, 1.0, 81, 81)
    z = (-86.0 + 0.01 * (xc - xm) - 0.02 * (yc - ym)).astype("float32")
    nd = np.float32(-3.4028235e38)
    z[:, 45] = nd
    tif = write_tif(tmp_path / "neg.tif", z, T, UTM, nodata=float(nd), dtype="float32")
    x = xm + np.array([0.3, 5.2, -12.0])
    y = ym + np.array([0.1, -3.3, 7.7])
    k = sample_kernel(tif, x, y, points_crs=UTM, shape="rectangle", length=20, width=11,
                      azimuth=90.0, stats=ALL_STATS, min_valid_fraction=0.0)
    assert (k["min"] > -90).all() and (k["max"] < -80).all()
    assert (k["mean"] > -90).all() and (k["mean"] < -80).all()
    assert k["valid_fraction"][1] < 1.0 and k["valid_fraction"][2] == 1.0


# ---------------------------------------------------------------------------
# test 14: the consumer contract
# ---------------------------------------------------------------------------

def test_consumer_contract(tmp_path):
    """Test 14. count, valid_fraction and the offsets do not depend on
    min_valid_fraction; statistics are finite exactly where valid_fraction >=
    min_valid_fraction and count >= 1. Points outside the raster, including one 1 m
    outside whose kernel overlaps the raster, give count 0, valid_fraction 0, NaN."""
    T, xc, yc, xm, ym = grid_about(UTM, -114.5, 36.1, 1.0, 1.0, 101, 101)
    z = 1000 + np.random.default_rng(3).uniform(0, 10, xc.shape)
    z[:, 40:43] = -9999.0
    tif = write_tif(tmp_path / "s.tif", z, T, UTM, nodata=-9999.0)
    rng = np.random.default_rng(4)
    x = np.r_[T.c + rng.uniform(20, 70, 300), T.c - 1.0, T.c + 500.0, np.nan]
    y = np.r_[T.f - rng.uniform(20, 80, 300), T.f - 50.0, T.f - 50.0, T.f - 50.0]
    res = {}
    for mvf in (1.0, 0.5, 0.0):
        res[mvf] = sample_kernel(tif, x, y, points_crs=UTM, shape="rectangle", length=20,
                                 width=11, azimuth=60.0, stats=ALL_STATS,
                                 min_valid_fraction=mvf)
    for mvf in (0.5, 0.0):
        for key in ("count", "valid_fraction", "off_x", "off_y"):
            assert np.array_equal(res[mvf][key], res[1.0][key], equal_nan=True), key
    for mvf, k in res.items():
        keep = (k["valid_fraction"] >= mvf) & (k["count"] >= 1)
        for name in ALL_STATS:
            assert np.array_equal(np.isfinite(k[name]), keep), (mvf, name)
    k = res[0.0]
    vf = k["valid_fraction"][:300]
    assert (vf == 1.0).sum() > 50 and ((vf > 0) & (vf < 1)).sum() > 20
    assert k["count"][-3:].tolist() == [0, 0, 0]
    assert k["valid_fraction"][-3:].tolist() == [0.0, 0.0, 0.0]
    assert np.isnan(k["mean"][-3:]).all() and np.isnan(k["off_x"][-3:]).all()


# ---------------------------------------------------------------------------
# test 20: south-up and west-left rasters
# ---------------------------------------------------------------------------

def test_south_up_and_west_left_give_the_north_up_kernel(tmp_path):
    """Test 20, kernel part. The same values on north-up, south-up and west-left
    grids give the same statistics and count, and offsets equal in ground terms:
    off_x and off_y flip sign with the axis."""
    rng = np.random.default_rng(12)
    base = None
    for flips in ({}, {"south_up": True}, {"west_left": True},
                  {"south_up": True, "west_left": True}):
        T, xc, yc, xm, ym = grid_about(UTM, -114.5, 36.1, 1.0, 1.0, 81, 81, **flips)
        enu = topocentric(UTM, -114.5, 36.1)
        E, N = enu(xc, yc)
        z = 1500 + 0.2 * E - 0.1 * N + 3 * np.sin(E / 7.0) * np.cos(N / 5.0)
        tif = write_tif(tmp_path / "f.tif", z, T, UTM)
        if base is None:
            x = xm + rng.uniform(-15, 15, 30)
            y = ym + rng.uniform(-15, 15, 30)
        k = sample_kernel(tif, x, y, points_crs=UTM, shape="rectangle", length=20, width=11,
                          azimuth=25.0, stats=ALL_STATS)
        if base is None:
            base = k
            continue
        for key in ALL_STATS:
            np.testing.assert_allclose(k[key], base[key], rtol=1e-12, err_msg=key)
        assert (k["count"] == base["count"]).all()
        np.testing.assert_allclose(k["off_x"], base["off_x"], atol=1e-9)
        np.testing.assert_allclose(k["off_y"], base["off_y"], atol=1e-9)


# ---------------------------------------------------------------------------
# test 24: coarse pixels
# ---------------------------------------------------------------------------

COARSE = [
    ("utm_90m", UTM, -117.0, 36.1, 90.0, True),
    ("utm_30m", UTM, -117.0, 36.1, 30.0, True),
] + [(f"4326_{s}as_lat{lat}", "EPSG:4326", 10.0, float(lat), s / 3600.0, False)
     for s in (1, 3) for lat in (0, 45, 70)]


@pytest.mark.parametrize("name,crs,lon,lat,px,projected", COARSE)
def test_coarse_pixels(tmp_path, name, crs, lon, lat, px, projected):
    """Test 24. (a) Each kernel size whose diagonal is under the smaller ground
    pixel side, centered in a pixel, equals sample_points nearest with count 1 and
    valid_fraction 1.0. (b) A kernel across a pixel edge equals the hand
    area-weighted mean of the two values, the split computed from the geodesic
    distance to the edge. (c) sample_gradient(length=40) returns the kx, ky of the
    half-width rule computed here from geodesic pixel sizes; kx = ky = 1 on the
    projected rasters, with window_x three ground pixels, and a warning. (d) A
    kernel whose diagonal is at most the smaller ground pixel side has count <= 4."""
    n = 21
    tif, z, T, xm, ym = _random_raster(tmp_path / "c.tif", crs, lon, lat, px, px, n, seed=5)
    xcen, ycen = T.c + 10.5 * T.a, T.f + 10.5 * T.e
    gx, gy = ground_pixel(crs, xcen, ycen, T.a, T.e)
    gmin = min(gx, gy)
    # (a)
    ran = 0
    for L, W in ((40.0, 11.0), (20.0, 11.0), (10.0, 11.0)):
        if np.hypot(L, W) >= gmin:
            continue
        k = sample_kernel(tif, np.array([xcen]), np.array([ycen]), points_crs=crs,
                          shape="rectangle", length=L, width=W, azimuth=17.0)
        v = sample_points(tif, np.array([xcen]), np.array([ycen]), points_crs=crs,
                          method="nearest")["value"]
        assert k["count"][0] == 1 and k["valid_fraction"][0] == 1.0 and k["mean"][0] == v[0]
        ran += 1
    assert ran >= (1 if gmin > 21 else 0)
    # (b) a kernel 10 m long along true north, across the edge between rows, and
    # narrow enough to stay in one column
    geod = pyproj.CRS.from_user_input(crs).get_geod()
    to_geo = pyproj.Transformer.from_crs(crs, pyproj.CRS.from_user_input(crs).geodetic_crs
                                         .to_2d(), always_xy=True)
    edge_y = T.f + 10 * T.e                      # between rows 9 and 10
    d = 2.0                                      # ground meters north of the edge
    lo, la = to_geo.transform(xcen, edge_y)
    plo, pla, _ = geod.fwd(lo, la, 0.0, d)
    back = pyproj.Transformer.from_crs(pyproj.CRS.from_user_input(crs).geodetic_crs.to_2d(),
                                       crs, always_xy=True)
    xp, yp = back.transform(plo, pla)
    k = sample_kernel(tif, np.array([xp]), np.array([yp]), points_crs=crs, shape="rectangle",
                      length=10.0, width=min(11.0, 0.4 * gx), azimuth=0.0)
    north = (5.0 + d) / 10.0
    want = north * z[9, 10] + (1 - north) * z[10, 10]
    assert k["count"][0] == 2
    assert k["mean"][0] == pytest.approx(want, abs=1e-3 * abs(z[9, 10] - z[10, 10]))
    # (c)
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        g = sample_gradient(tif, np.array([xcen]), np.array([ycen]), points_crs=crs,
                            length=40.0)
    kx = max(1, int(np.floor(40.0 / (2 * gx) * (1 + gs.EPS_K) + 0.5)))
    ky = max(1, int(np.floor(40.0 / (2 * gy) * (1 + gs.EPS_K) + 0.5)))
    assert (g["kx"][0], g["ky"][0]) == (kx, ky)
    if projected:
        assert kx == ky == 1
        assert g["window_x"][0] == pytest.approx(3 * gx, rel=1e-9)
    if max((2 * kx + 1) * gx, (2 * ky + 1) * gy) > 1.5 * (1 + gs.EPS_K) * 40.0:
        assert any("more than 1.5 times" in str(w.message) for w in rec)
    # (d)
    rng = np.random.default_rng(14)
    m = 400
    side = gmin / np.sqrt(2) * 0.999
    xs = xcen + rng.uniform(-3, 3, m) * T.a
    ys = ycen + rng.uniform(-3, 3, m) * T.e
    k = sample_kernel(tif, xs, ys, points_crs=crs, shape="rectangle", length=side, width=side,
                      azimuth=rng.uniform(0, 360, m))
    assert k["count"].max() <= 4 and k["count"].min() >= 1


# ---------------------------------------------------------------------------
# test 25: high latitudes and the antimeridian
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("crs,lon,lat", [("EPSG:3413", -20.0, 85.0), ("EPSG:3031", 30.0, -80.0)])
def test_polar_plane_identity(tmp_path, crs, lon, lat):
    """Test 25, polar part. The plane identity of test 5 holds on polar
    stereographic grids at 85N and 80S. Test 1 checks the weights there."""
    T, xc, yc, xm, ym = grid_about(crs, lon, lat, 1.0, 1.0, 101, 101)
    b, c = 0.031, 0.017
    tif = write_tif(tmp_path / "p.tif", 1500 + b * (xc - xm) + c * (yc - ym), T, crs)
    rng = np.random.default_rng(15)
    x = xm + rng.uniform(-20, 20, 50)
    y = ym + rng.uniform(-20, 20, 50)
    for shape in ("rectangle", "ellipse"):
        k = sample_kernel(tif, x, y, points_crs=crs, shape=shape, length=40, width=11,
                          azimuth=rng.uniform(0, 360, 50))
        got = k["mean"] - b * k["off_x"] - c * k["off_y"]
        assert np.abs(got - (1500 + b * (x - xm) + c * (y - ym))).max() <= 1.5e-6


def test_antimeridian(tmp_path):
    """Test 25, antimeridian. The same values on a 0..360 and a -180..180 EPSG:4326
    raster. Points in each raster's own longitude convention give equal results,
    within 1e-9 relative, where the kernel lies inside both rasters. The point's
    position in its pixel differs in the last bits between the two longitudes. The sampler does not wrap: a kernel
    that reaches the +-180 edge of the -180..180 raster is an edge kernel."""
    px = 0.01
    ncol, nrow = 36000, 11
    lat_top = 0.055
    vals = 1000 + np.random.default_rng(16).uniform(0, 100, (nrow, ncol))
    t360 = Affine(px, 0, 0.0, 0, -px, lat_top)
    t180 = Affine(px, 0, -180.0, 0, -px, lat_top)
    a = write_tif(tmp_path / "a360.tif", vals, t360, "EPSG:4326")
    b = write_tif(tmp_path / "b180.tif", np.roll(vals, -ncol // 2, axis=1), t180, "EPSG:4326")
    lon360 = np.array([179.0043, 179.5017, 180.5021, 180.9987, 179.9975, 180.0031])
    lat = np.array([0.0012, -0.0101, 0.0207, 0.0003, 0.0, 0.0])
    lon180 = np.where(lon360 > 180, lon360 - 360, lon360)
    kw = dict(shape="rectangle", length=2000.0, width=1000.0, azimuth=70.0, stats=ALL_STATS,
              min_valid_fraction=0.0)
    ka = sample_kernel(a, lon360, lat, points_crs="EPSG:4326", **kw)
    kb = sample_kernel(b, lon180, lat, points_crs="EPSG:4326", **kw)
    inside = slice(0, 4)
    for key in ka:
        np.testing.assert_allclose(kb[key][inside], ka[key][inside], rtol=1e-9, atol=1e-9,
                                   err_msg=key)
    assert (kb["count"][inside] == ka["count"][inside]).all()
    assert (ka["valid_fraction"][4:] == 1.0).all()
    assert (kb["valid_fraction"][4:] < 1.0).all()


# ---------------------------------------------------------------------------
# test 28 and the reader rows: errors
# ---------------------------------------------------------------------------

@pytest.fixture
def small(tmp_path):
    tif, z, T, xm, ym = _random_raster(tmp_path / "e.tif", UTM, -114.5, 36.1, 1.0, 1.0, 41)
    return tif, np.array([xm, xm + 3]), np.array([ym, ym - 2])


def test_errors_for_every_row(small, tmp_path):
    """Test 28, sample_kernel rows of the error table."""
    tif, x, y = small
    kw = dict(points_crs=UTM, shape="rectangle", length=20.0, width=11.0, azimuth=10.0)

    def call(**over):
        args = {k: v for k, v in {**kw, **over}.items() if v is not _DROP}
        return sample_kernel(tif, x, y, **args)

    for missing in ("points_crs", "shape", "length", "width"):
        with pytest.raises(TypeError):
            call(**{missing: _DROP})
    with pytest.raises(ValueError, match="shape must be one of"):
        call(shape="disc")
    with pytest.raises(ValueError, match="frame must be one of"):
        call(frame="local")
    with pytest.raises(ValueError, match="unknown statistic.*valid names"):
        call(stats=("mean", "p90"))
    with pytest.raises(ValueError, match="empty"):
        call(stats=())
    for bad in (0.0, -1.0, np.nan, np.inf):
        with pytest.raises(ValueError, match="length must be finite and > 0"):
            call(length=bad)
        with pytest.raises(ValueError, match="width must be finite and > 0"):
            call(width=bad)
    with pytest.raises(ValueError, match="one value per point"):
        call(length=np.array([10.0, 20.0, 30.0]))
    with pytest.raises(ValueError, match="azimuth is required"):
        call(azimuth=None)
    with pytest.raises(ValueError, match="azimuth is required"):
        call(shape="ellipse", azimuth=None)
    with pytest.raises(ValueError, match="azimuth must be finite"):
        call(azimuth=np.array([10.0, np.nan]))
    for bad in (-0.1, 1.1, np.nan):
        with pytest.raises(ValueError, match="min_valid_fraction"):
            call(min_valid_fraction=bad)
    with pytest.raises(ValueError, match="same shape|1-D"):
        sample_kernel(tif, x, y[:1], **kw)
    # a raster with no CRS: frame='true' refuses before any point is tested
    T = Affine(1.0, 0, 0.0, 0, -1.0, 41.0)
    nocrs = write_tif(tmp_path / "nocrs.tif", np.ones((41, 41)), T, None)
    with pytest.raises(ValueError, match="frame='true' needs the raster's CRS"):
        sample_kernel(nocrs, np.array([1e9]), np.array([1e9]), points_crs=UTM,
                      check_crs=False, shape="rectangle", length=5, width=5, azimuth=0)
    k = sample_kernel(nocrs, np.array([20.5]), np.array([20.5]), points_crs=UTM,
                      check_crs=False, shape="rectangle", length=5, width=5, azimuth=0,
                      frame="grid")
    assert k["count"][0] == 25
    # frame='grid' on a geographic raster
    geo, *_ = _random_raster(tmp_path / "g.tif", "EPSG:4326", 10.0, 45.0, 1e-4, 1e-4, 21)
    with pytest.raises(ValueError, match="frame='grid' is not defined on a geographic"):
        sample_kernel(geo, np.array([10.0]), np.array([45.0]), points_crs="EPSG:4326",
                      shape="rectangle", length=1e-4, width=1e-4, azimuth=0, frame="grid")
    # frame='true' where grid_jacobian refuses: a pole inside its limit
    pole, *_ = _random_raster(tmp_path / "pole.tif", "EPSG:3413", 0.0, 90.0, 1.0, 1.0, 21)
    with pytest.raises(ValueError):
        sample_kernel(pole, np.array([0.3]), np.array([0.2]), points_crs="EPSG:3413",
                      shape="rectangle", length=5, width=5, azimuth=0)
    # a window over the pixel limit
    with pytest.raises(ValueError, match="pixel limit"):
        call(length=3000.0, width=3000.0)
    # a CRS mismatch and a declared vertical conflict
    with pytest.raises(ValueError):
        call(points_crs="EPSG:32612")
    vert = write_tif(tmp_path / "v.tif", np.ones((41, 41)),
                     rasterio.open(tif).transform, "EPSG:32611+5703")
    with pytest.raises(ValueError, match="vertical|NAVD88|height"):
        sample_kernel(vert, x, y, points_crs="EPSG:32611", shape="rectangle", length=5,
                      width=5, azimuth=0, height_kind="ellipsoidal")


_DROP = object()


def test_reader_rows_hold_for_the_kernel(tmp_path):
    """Test 28, reader rows: more than one band, a closed dataset, a WarpedVRT and a
    rotated geotransform are refused by sample_kernel as by the other samplers."""
    from rasterio.vrt import WarpedVRT

    T = Affine(1.0, 0, 500000.0, 0, -1.0, 4000041.0)
    kw = dict(points_crs=UTM, shape="ellipse", length=5.0, width=5.0)
    x, y = np.array([500020.5]), np.array([4000020.5])
    two = tmp_path / "two.tif"
    with rasterio.open(two, "w", driver="GTiff", height=41, width=41, count=2,
                       dtype="float64", crs=UTM, transform=T) as d:
        d.write(np.ones((2, 41, 41)))
    with pytest.raises(ValueError, match="2 bands"):
        sample_kernel(str(two), x, y, **kw)
    one = write_tif(tmp_path / "one.tif", np.ones((41, 41)), T, UTM)
    ds = rasterio.open(one)
    ds.close()
    with pytest.raises(ValueError, match="closed"):
        sample_kernel(ds, x, y, **kw)
    with rasterio.open(one) as src, WarpedVRT(src) as vrt:
        with pytest.raises(ValueError, match="WarpedVRT"):
            sample_kernel(vrt, x, y, **kw)
    rot = write_tif(tmp_path / "rot.tif", np.ones((41, 41)),
                    Affine(1.0, 0.1, 500000.0, 0.0, -1.0, 4000041.0), UTM)
    with pytest.raises(NotImplementedError):
        sample_kernel(rot, x, y, **kw)


def test_min_and_max_ignore_window_pixels_with_zero_weight(tmp_path):
    """A disc of diameter 3 pixels at a pixel center reads a 5 x 5 window, but only
    the central 3 x 3 pixels overlap it. Extreme values in the window's corners
    and edge midpoints have weight 0 and change neither min nor max."""
    n = 21
    T = Affine(1.0, 0, 500000.0, 0, -1.0, 4100000.0 + n)
    z = 1000.0 + np.arange(n)[None, :] + 10.0 * np.arange(n)[:, None]
    r, c = 10, 10
    for dr, dc, v in ((-2, -2, 9999.0), (2, 2, -9999.0), (-2, 2, 9999.0), (2, -2, -9999.0),
                      (0, 2, 8888.0), (0, -2, -8888.0), (2, 0, 8888.0), (-2, 0, -8888.0)):
        z[r + dr, c + dc] = v
    tif = write_tif(tmp_path / "corners.tif", z, T, UTM)
    x, y = np.array([T.c + c + 0.5]), np.array([T.f - r - 0.5])
    k = sample_kernel(tif, x, y, points_crs=UTM, shape="ellipse", length=3.0, width=3.0,
                      frame="grid", stats=("min", "max"))
    block = z[r - 1:r + 2, c - 1:c + 2]
    assert k["count"][0] == 9
    assert k["min"][0] == block.min() and k["max"][0] == block.max()


def test_scalar_arguments_reject_strings(tmp_path):
    """A string where a number belongs raises the same ValueError as any other bad
    value, not a numpy TypeError: k, length and radius."""
    import geopandas as gpd
    tif, *_ = _random_raster(tmp_path / "r.tif", UTM, -117.0, 36.1, 1.0, 1.0, 21)
    with rasterio.open(tif) as ds:
        x, y = (ds.bounds.left + ds.bounds.right) / 2, (ds.bounds.bottom + ds.bounds.top) / 2
    for bad in ("3", True, [3]):
        with pytest.raises(ValueError, match="k must be one whole number"):
            sample_gradient(tif, [x], [y], points_crs=UTM, k=bad)
    for bad in ("40", True, [40.0]):
        with pytest.raises(ValueError, match="length must be one positive finite number"):
            sample_gradient(tif, [x], [y], points_crs=UTM, length=bad)
    gdf = gpd.GeoDataFrame(geometry=gpd.points_from_xy([x], [y]), crs=UTM)
    for bad in ("3", True):
        with pytest.raises(ValueError, match="radius must be a positive number"):
            gs.sample_raster(gdf, tif, radius=bad)
    assert sample_gradient(tif, [x], [y], points_crs=UTM, k=np.int64(2))["kx"][0] == 2
    assert sample_gradient(tif, [x], [y], points_crs=UTM, k=3.0)["kx"][0] == 3


def test_sizes_are_read_only_at_points_with_finite_coordinates(tmp_path):
    """length and width, like azimuth, need to be valid only where the coordinates
    are finite: a table row with NaN coordinates and NaN sizes gives count 0, and
    the other rows match a call without it. A NaN size at a finite point raises."""
    tif, z, T, xm, ym = _random_raster(tmp_path / "r.tif", UTM, -117.0, 36.1, 1.0, 1.0, 41)
    x, y = np.array([xm, np.nan, xm + 3.3]), np.array([ym, np.nan, ym - 2.1])
    for shape, az in (("rectangle", np.array([10.0, np.nan, 40.0])), ("ellipse", None)):
        L = np.array([7.0, np.nan, 9.0])
        Wd = L if az is None else np.array([5.0, np.nan, 6.0])
        k = sample_kernel(tif, x, y, points_crs=UTM, shape=shape, length=L, width=Wd,
                          azimuth=az, stats=("mean",))
        keep = [0, 2]
        ref = sample_kernel(tif, x[keep], y[keep], points_crs=UTM, shape=shape, length=L[keep],
                            width=Wd[keep], azimuth=None if az is None else az[keep],
                            stats=("mean",))
        assert k["count"][1] == 0 and np.isnan(k["mean"][1])
        np.testing.assert_array_equal(k["mean"][keep], ref["mean"])
    with pytest.raises(ValueError, match="length must be finite and > 0 at every point with "
                                         "finite coordinates"):
        sample_kernel(tif, x[:1], y[:1], points_crs=UTM, shape="ellipse", length=np.nan,
                      width=5.0, azimuth=0.0)
