"""What moves and what does not: point modes, radius mode, and the assess CLI.

The point modes (``method="nearest"`` and ``"linear"``) are unchanged from 607d9fc.
Radius mode is the area-weighted disc of :func:`sample_kernel` with the radius in
ground meters.
"""

import os
import sys
import warnings

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
from _sampling_helpers import grid_about, ground_pixel, write_tif

from groundcontrol.sample import sample_kernel, sample_points, sample_raster

sys.path.insert(0, os.path.dirname(__file__))
import make_sample_points_607d9fc as ref607  # noqa: E402

REF = np.load(os.path.join(os.path.dirname(__file__), "data", "sample_points_607d9fc.npz"))


@pytest.mark.parametrize("px", ref607.PIXELS)
def test_point_modes_match_607d9fc(tmp_path, px):
    """Test 29. sample_points nearest and linear at 0.5, 1, 3 and 30 m, 400 random
    points and 100 on pixel edges or corners, against values frozen from 607d9fc by
    tests/make_sample_points_607d9fc.py. nearest is exact. linear is within 4 units
    in the last place, the room left for a platform's fused multiply-add; the test
    prints how many are exact. The nearest values of the frozen fixture of test 16
    are checked in test_sample_gradient.py."""
    path, x, y = ref607.case(px, str(tmp_path))
    near = sample_points(path, x, y, points_crs=ref607.CRS, method="nearest")["value"]
    np.testing.assert_array_equal(near, REF[f"nearest_{px:g}m"])
    lin = sample_points(path, x, y, points_crs=ref607.CRS, method="linear")["value"]
    want = REF[f"linear_{px:g}m"]
    assert np.array_equal(np.isnan(lin), np.isnan(want))
    ok = np.isfinite(want)
    np.testing.assert_array_max_ulp(lin[ok], want[ok], maxulp=4)
    print(f"{px:g} m: linear {int((lin[ok] == want[ok]).sum())} of {int(ok.sum())} exact")


def _gdf(x, y, crs):
    return gpd.GeoDataFrame(geometry=gpd.points_from_xy(x, y), crs=crs)


def test_radius_mode_is_the_kernel(tmp_path):
    """Test 30. sample_raster(radius=R) equals sample_kernel with an ellipse of
    length and width 2R, frame "true", stats median, nmad and mean, and
    min_valid_fraction 0, column for column, near a nodata patch and the edge."""
    T, xc, yc, xm, ym = grid_about("EPSG:32611", -114.5, 36.1, 1.0, 1.0, 81, 81)
    z = 1000 + np.random.default_rng(1).uniform(0, 20, xc.shape)
    z[30:35, 40:44] = -9999.0
    tif = write_tif(tmp_path / "r.tif", z, T, "EPSG:32611", nodata=-9999.0)
    rng = np.random.default_rng(2)
    x = np.r_[T.c + rng.uniform(-2, 83, 300), np.nan]
    y = np.r_[T.f - rng.uniform(-2, 83, 300), T.f - 10]
    out = sample_raster(_gdf(x, y, "EPSG:32611"), tif, radius=3.5)
    k = sample_kernel(tif, x, y, points_crs="EPSG:32611", shape="ellipse", length=7.0,
                      width=7.0, frame="true", stats=("median", "nmad", "mean"),
                      min_valid_fraction=0.0)
    for col, key in (("r", "median"), ("r_nmad", "nmad"), ("r_n", "count"),
                     ("r_mean", "mean"), ("r_valid_fraction", "valid_fraction")):
        assert np.array_equal(out[col].to_numpy(), k[key], equal_nan=True), col
    vf = out["r_valid_fraction"].to_numpy()
    assert (vf == 1.0).sum() > 200 and ((vf > 0) & (vf < 1)).sum() > 10 and (vf == 0).sum() > 0


@pytest.mark.parametrize("crs,px", [("EPSG:32611", 1.0), ("EPSG:2229", 3.0),
                                    ("EPSG:4326", 1e-5)])
def test_radius_is_ground_meters_on_every_grid(tmp_path, crs, px):
    """Test 30. On a meter, a US-foot and a degree raster the disc of radius 5 m has
    the same ground area: count times the ground pixel area lies between pi R^2 and
    pi (R + d)^2, with d the ground pixel diagonal. Read as feet or degrees, the
    radius would give a disc 3.28 times smaller or thousands of kilometers wide."""
    T, xc, yc, xm, ym = grid_about(crs, -118.3, 34.1, px, px, 61, 61)
    tif = write_tif(tmp_path / "g.tif", np.ones(xc.shape), T, crs)
    rng = np.random.default_rng(3)
    x = xm + rng.uniform(-5, 5, 20) * px
    y = ym + rng.uniform(-5, 5, 20) * px
    R = 5.0
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        out = sample_raster(_gdf(x, y, crs), tif, radius=R)
    gx, gy = ground_pixel(crs, x, y, T.a, T.e)
    area = out["g_n"].to_numpy() * gx * gy
    d = np.hypot(gx, gy)
    assert (area >= np.pi * R ** 2 * (1 - 1e-6)).all() and (area <= np.pi * (R + d) ** 2).all()


def test_radius_warns_when_the_median_count_is_under_ten(tmp_path):
    """One UserWarning per call when the median count over the valid points is
    under 10, and none at a radius that holds tens of pixels."""
    T, xc, yc, xm, ym = grid_about("EPSG:32611", -114.5, 36.1, 1.0, 1.0, 61, 61)
    tif = write_tif(tmp_path / "w.tif", np.ones(xc.shape), T, "EPSG:32611")
    g = _gdf(xm + np.arange(5.0), ym + np.zeros(5), "EPSG:32611")
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        sample_raster(g, tif, radius=1.0)
    hits = [w for w in rec if "fewer than 10 pixels" in str(w.message)]
    assert len(hits) == 1 and "method=\"linear\"" in str(hits[0].message)
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        out = sample_raster(g, tif, radius=5.0)
    assert (out["w_n"] > 70).all()


# ---------------------------------------------------------------------------
# test 31: the assess CLI
# ---------------------------------------------------------------------------

sys.path.insert(0, os.path.dirname(__file__))
import test_cli as tc  # noqa: E402

# points off pixel centers, one with x on a pixel edge and one with y on a pixel edge
_XS = tc.X0 + np.array([2.3, 4.71, 7.06, 9.42, 5.0, 6.37])
_YS = tc.Y0 + np.array([2.6, 3.33, 5.91, 4.18, 4.44, 3.0])
# h_DSM written by the published v0.5.0 CLI (d855021) for these points
_MAIN = {"linear": [232.4, 239.41, 251.85, 251.38, 243.32, 241.74],
         "nearest": [232.5, 239.5, 251.5, 252.5, 244.5, 243.5]}


def _cli(tmp_path, extra):
    pts = gpd.GeoDataFrame(
        {"source": ["3dep", "3dep", "opus", "ngs", "3dep", "opus"],
         "point_type": ["NVA", "VVA", "gnss_campaign", "monument", "NVA", "gnss_campaign"],
         "height": 2.0 * _XS + 3.0 * _YS - 0.05},
        geometry=gpd.points_from_xy(_XS, _YS), crs=tc.CRS)
    dsm = tc._plane_tif(tmp_path, "a-DSM_mos.tif")
    cache = tmp_path / "ctl.parquet"
    pts.to_parquet(cache)
    rc = tc._assess(tc._base(tmp_path, dsm, target_crs=tc.CRS)
                    + ["--source-crs", tc.CRS, "--control", str(cache)] + extra)
    assert rc == 0
    return pd.read_parquet(tmp_path / "out" / "t_assessed.parquet")


def test_cli_radius_writes_the_new_column(tmp_path, monkeypatch):
    """Test 31. groundcontrol-assess --radius 3.5 runs and writes h_DSM with its
    _nmad, _n, _mean and _valid_fraction columns."""
    tc._forbid_fetch(monkeypatch)
    df = _cli(tmp_path, ["--radius", "3.5"])
    assert {"h_DSM", "h_DSM_nmad", "h_DSM_n", "h_DSM_mean", "h_DSM_valid_fraction",
            "dz_DSM"} <= set(df.columns)
    assert (df["h_DSM_n"] > 0).all() and (df["h_DSM_valid_fraction"] > 0).all()


@pytest.mark.parametrize("method", ["linear", "nearest"])
def test_cli_method_output_matches_the_published_cli(tmp_path, monkeypatch, method):
    """Test 31. --method output equals the published CLI's, value for value. The
    one exception is nearest at a point exactly on a pixel edge: it now takes the
    pixel that contains the point by the geotransform's floor rule, the pixel south
    of a north-up edge, where the published CLI took the pixel north of it."""
    tc._forbid_fetch(monkeypatch)
    df = _cli(tmp_path, ["--method", method])
    got = df["h_DSM"].to_numpy()
    want = np.array(_MAIN[method])
    if method == "nearest":
        # y on the edge between rows 4 and 5 (north-up, 8 rows): row 5 contains it
        want[5] = 2.0 * (tc.X0 + 6.5) + 3.0 * (tc.Y0 + 2.5)
        assert _MAIN["nearest"][5] == 2.0 * (tc.X0 + 6.5) + 3.0 * (tc.Y0 + 3.5)
    np.testing.assert_array_equal(got, want)
