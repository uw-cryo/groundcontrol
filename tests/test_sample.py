"""sample_raster tests — plan A5 port with the B3/B4/B11 fixes.

All offline; synthetic GeoTIFF fixtures are built in tmp_path via rasterio.
The known-value fixtures use a planar field z = 2x + 3y: bilinear interpolation
reproduces a plane exactly, so 'linear' results are checkable anywhere, and
pixel-center values check 'nearest'. North-up and south-up rasters encode the
SAME georeferenced field (B4: results must agree).
"""

import geopandas as gpd
import numpy as np
import pytest
import rasterio
import rioxarray
import xarray as xr
from rasterio.transform import Affine

from groundcontrol.sample import sample_raster

CRS = "EPSG:32611"
NX, NY = 12, 8         # raster size (pixel size 1 m — exact FP arithmetic)
X0, Y0 = 50.0, 40.0    # grid origin (nonzero: exercises the transform math)


def _plane(x, y):
    return 2.0 * x + 3.0 * y


def _exp(rx, ry):
    """Expected plane value at raster-relative coords (rx in 0..NX, ry in 0..NY)."""
    return _plane(X0 + rx, Y0 + ry)


def _write_tif(path, arr, transform, crs=CRS, nodata=None):
    with rasterio.open(
        path, "w", driver="GTiff", height=arr.shape[0], width=arr.shape[1],
        count=1, dtype=str(arr.dtype), crs=crs, transform=transform, nodata=nodata,
    ) as dst:
        dst.write(arr, 1)
    return str(path)


@pytest.fixture
def north_up_tif(tmp_path):
    """North-up (descending y): row 0 is the TOP of the raster."""
    j, i = np.meshgrid(np.arange(NX), np.arange(NY))
    arr = _plane(X0 + j + 0.5, Y0 + NY - i - 0.5)  # y = Y0 + NY - (row + 0.5)
    t = Affine(1.0, 0.0, X0, 0.0, -1.0, Y0 + NY)
    return _write_tif(tmp_path / "north_up.tif", arr, t)


@pytest.fixture
def south_up_tif(tmp_path):
    """South-up (ascending y): same georeferenced plane as north_up_tif."""
    j, i = np.meshgrid(np.arange(NX), np.arange(NY))
    arr = _plane(X0 + j + 0.5, Y0 + i + 0.5)  # y = Y0 + row + 0.5
    t = Affine(1.0, 0.0, X0, 0.0, 1.0, Y0)
    return _write_tif(tmp_path / "south_up.tif", arr, t)


def _points(xy, crs=CRS, **cols):
    """Points from raster-relative (rx, ry) pairs (see _exp)."""
    xs, ys = zip(*xy)
    return gpd.GeoDataFrame(
        cols, geometry=gpd.points_from_xy(np.asarray(xs) + X0, np.asarray(ys) + Y0), crs=crs)


# ---------------------------------------------------------------------------
# known-value sampling: nearest + linear, north-up AND south-up (B4)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("fixture", ["north_up_tif", "south_up_tif"])
def test_linear_known_values_on_plane(fixture, request):
    tif = request.getfixturevalue(fixture)
    pts = [(2.3, 5.4), (0.5, 0.5), (11.49, 7.49), (6.0, 4.0)]  # interior points
    out = sample_raster(_points(pts), tif, method="linear")
    expected = [_exp(x, y) for x, y in pts]
    np.testing.assert_allclose(out[out.columns[-1]].to_numpy(), expected, rtol=1e-12)


@pytest.mark.parametrize("fixture", ["north_up_tif", "south_up_tif"])
def test_nearest_known_values_pixel_centers(fixture, request):
    tif = request.getfixturevalue(fixture)
    # (2.3, 5.4) is inside the pixel centered at (2.5, 5.5)
    out = sample_raster(_points([(2.3, 5.4), (7.9, 1.1)]), tif, method="nearest")
    np.testing.assert_allclose(
        out[out.columns[-1]].to_numpy(),
        [_exp(2.5, 5.5), _exp(7.5, 1.5)], rtol=1e-12)


@pytest.mark.parametrize("method", ["nearest", "linear"])
def test_north_up_and_south_up_agree(north_up_tif, south_up_tif, method):
    """B4: the two encodings of the same field must sample identically."""
    rng = np.random.default_rng(4)
    pts = list(zip(rng.uniform(0.6, NX - 0.6, 50), rng.uniform(0.6, NY - 0.6, 50)))
    a = sample_raster(_points(pts), north_up_tif, method=method)
    b = sample_raster(_points(pts), south_up_tif, method=method)
    np.testing.assert_allclose(a[a.columns[-1]].to_numpy(), b[b.columns[-1]].to_numpy(),
                               rtol=1e-12)


def _mem(tif):
    """The raster as a computed array with no source file (the in-memory path)."""
    r = rioxarray.open_rasterio(tif).squeeze("band", drop=True)
    mem = xr.DataArray(r.values, coords={"y": r.y.values, "x": r.x.values},
                       dims=("y", "x"), name="mem")
    return mem.rio.write_crs(CRS)


# (point, the pixel center the file's floor index rule picks) per fixture. A point
# exactly on a pixel edge belongs to the pixel floor((x - x0) / a), floor((y - y0) / e)
# names: the east pixel on an x tie; on a y tie the south pixel of a north-up file
# (e < 0) and the north pixel of a south-up one (e > 0).
_TIES = {
    "north_up_tif": [((3.0, 5.5), (3.5, 5.5)), ((3.5, 5.0), (3.5, 4.5)), ((3.0, 5.0), (3.5, 4.5))],
    "south_up_tif": [((3.0, 5.5), (3.5, 5.5)), ((3.5, 5.0), (3.5, 5.5)), ((3.0, 5.0), (3.5, 5.5))],
}
# companions that pull the neighboring rows and columns into the same window read
_COMPANIONS = [(2.5, 5.5), (3.5, 5.5), (2.5, 4.5), (3.5, 4.5), (3.5, 6.5), (3.5, 3.5)]


@pytest.mark.parametrize("fixture", ["north_up_tif", "south_up_tif"])
def test_nearest_on_a_pixel_edge_is_the_floor_rule_pixel(fixture, request):
    """One answer for a point on a pixel edge: alone, with other points in the call
    (which used to pull the neighboring row into the read and flip the result), and
    for an array with no source file."""
    tif = request.getfixturevalue(fixture)
    for pt, center in _TIES[fixture]:
        want = _exp(*center)
        alone = sample_raster(_points([pt]), tif, method="nearest")
        crowd = sample_raster(_points([pt] + _COMPANIONS), tif, method="nearest")
        mem = sample_raster(_points([pt]), _mem(tif), method="nearest")
        mem_crowd = sample_raster(_points([pt] + _COMPANIONS), _mem(tif), method="nearest")
        got = [alone[alone.columns[-1]].iloc[0], crowd[crowd.columns[-1]].iloc[0],
               mem["mem"].iloc[0], mem_crowd["mem"].iloc[0]]
        assert got == [want] * 4, (pt, got, want)


@pytest.mark.parametrize("fixture", ["north_up_tif", "south_up_tif"])
def test_nearest_in_memory_matches_the_file_everywhere(fixture, request):
    """Edges, corners, the raster's own border and interior points: both paths agree,
    NaN for NaN (the east and far-row borders are outside the raster)."""
    tif = request.getfixturevalue(fixture)
    g = np.arange(-1.0, NX + 1.01, 0.5)
    pts = _points([(x, y) for x in g for y in np.arange(-1.0, NY + 1.01, 0.5)])
    a = sample_raster(pts, tif, method="nearest")
    b = sample_raster(pts, _mem(tif), method="nearest")
    va, vb = a[a.columns[-1]].to_numpy(), b["mem"].to_numpy()
    assert np.isfinite(va).sum() > 100 and np.isnan(va).sum() > 20
    np.testing.assert_array_equal(va, vb)


def test_in_memory_dims_in_either_order(north_up_tif):
    """An (x, y)-ordered array is the same raster."""
    mem = _mem(north_up_tif)
    pts = _points([(2.3, 5.4), (7.9, 1.1), (3.0, 5.0)])
    for kw in ({"method": "nearest"}, {"method": "linear"}, {"radius": 1.5}):
        a = sample_raster(pts, mem, **kw)["mem"].to_numpy()
        b = sample_raster(pts, mem.transpose("x", "y"), **kw)["mem"].to_numpy()
        np.testing.assert_array_equal(a, b)
        assert np.isfinite(a).all()


def test_in_memory_array_from_a_file_keeps_the_files_pixel_edges(tmp_path):
    """0.3 m pixels at an origin that is not a round number: an array that still
    carries the file's geotransform puts every point on a pixel edge in the pixel
    the file path picks. (Rebuilding the grid from center coordinates is only good
    to rounding there.)"""
    n, a = 40, 0.3
    x0, y0 = 500000.1, 4100000.7
    arr = np.arange(n * n, dtype="float64").reshape(n, n)
    tif = _write_tif(tmp_path / "third.tif", arr, Affine(a, 0.0, x0, 0.0, -a, y0))
    xs = x0 + a * np.arange(0, n + 1)                 # every vertical pixel edge
    ys = y0 - a * np.arange(0, n + 1)
    gx, gy = np.meshgrid(xs, ys)
    pts = gpd.GeoDataFrame(geometry=gpd.points_from_xy(gx.ravel(), gy.ravel()), crs=CRS)
    mem = rioxarray.open_rasterio(tif).squeeze("band", drop=True).load() * 1.0
    mem.name = "mem"
    assert "source" not in mem.encoding
    f = sample_raster(pts, tif, method="nearest")["third"].to_numpy()
    m = sample_raster(pts, mem, method="nearest")["mem"].to_numpy()
    assert np.isfinite(f).sum() > 1500
    np.testing.assert_array_equal(f, m)
    assert f[0] == arr[0, 0]                           # the raster's own origin corner is inside


def test_point_outside_raster_is_nan(north_up_tif):
    out = sample_raster(_points([(-5.0, 4.0), (2.3, 5.4)]), north_up_tif, method="nearest")
    v = out[out.columns[-1]].to_numpy()
    assert np.isnan(v[0]) and np.isfinite(v[1])


# ---------------------------------------------------------------------------
# nodata masking (B3): NaN-nodata float raster and -9999 sentinel
# ---------------------------------------------------------------------------

@pytest.fixture
def nan_nodata_tif(tmp_path):
    j, i = np.meshgrid(np.arange(NX), np.arange(NY))
    arr = _plane(X0 + j + 0.5, Y0 + NY - i - 0.5)
    arr[2, 3] = np.nan  # pixel centered at relative x=3.5, y=NY-2.5=5.5
    t = Affine(1.0, 0.0, X0, 0.0, -1.0, Y0 + NY)
    return _write_tif(tmp_path / "nan_nodata.tif", arr, t, nodata=np.nan)


@pytest.fixture
def sentinel_nodata_tif(tmp_path):
    j, i = np.meshgrid(np.arange(NX), np.arange(NY))
    arr = _plane(X0 + j + 0.5, Y0 + NY - i - 0.5)
    arr[2, 3] = -9999.0
    t = Affine(1.0, 0.0, X0, 0.0, -1.0, Y0 + NY)
    return _write_tif(tmp_path / "sentinel.tif", arr, t, nodata=-9999.0)


@pytest.mark.parametrize("fixture", ["nan_nodata_tif", "sentinel_nodata_tif"])
def test_nodata_masked_never_returned_as_height(fixture, request):
    """B3: `arr == nodata` is always False for NaN nodata — must still mask."""
    tif = request.getfixturevalue(fixture)
    # on the nodata pixel (nearest), adjacent to it (linear), and far from it
    pts = _points([(3.5, 5.5), (3.9, 5.9), (9.5, 2.5)])
    near = sample_raster(pts, tif, method="nearest")[
        "nan_nodata" if "nan" in fixture else "sentinel"].to_numpy()
    lin = sample_raster(pts, tif, method="linear")[
        "nan_nodata" if "nan" in fixture else "sentinel"].to_numpy()
    assert np.isnan(near[0]) and np.isnan(lin[0])
    assert np.isnan(lin[1])  # linear neighborhood touches the nodata pixel
    assert near[2] == pytest.approx(_exp(9.5, 2.5))
    assert lin[2] == pytest.approx(_exp(9.5, 2.5))
    # the sentinel must never leak through as a plausible height
    for v in (near, lin):
        assert not np.any(v == -9999.0)


# ---------------------------------------------------------------------------
# tiling (B11): tiled-vs-single-window identity at seams for linear
# ---------------------------------------------------------------------------

def test_tiled_matches_single_window_bit_identical(tmp_path):
    """Points straddling tile seams must be unaffected by the tiling (halo=2)."""
    nx, ny = 64, 48
    rng = np.random.default_rng(11)
    arr = rng.normal(1000.0, 50.0, size=(ny, nx))
    t = Affine(1.0, 0.0, X0, 0.0, -1.0, Y0 + ny)  # exact FP grid arithmetic
    tif = _write_tif(tmp_path / "tiles.tif", arr, t)
    xs = rng.uniform(0.0, nx, 300)
    ys = rng.uniform(0.0, ny, 300)
    # add points ON pixel seams near tile boundaries
    xs = np.concatenate([xs, [15.0, 16.0, 17.0, 31.5, 32.5]])
    ys = np.concatenate([ys, [16.0, 15.5, 32.0, 31.0, 16.5]])
    pts = _points(list(zip(xs, ys)))
    single = sample_raster(pts, tif, method="linear", block=4096)
    tiled = sample_raster(pts, tif, method="linear", block=16)
    np.testing.assert_array_equal(single["tiles"].to_numpy(), tiled["tiles"].to_numpy())


def test_tiled_matches_single_window_nearest(tmp_path):
    nx, ny = 40, 40
    rng = np.random.default_rng(7)
    arr = rng.normal(0.0, 1.0, size=(ny, nx))
    tif = _write_tif(tmp_path / "tiles_n.tif", arr,
                     Affine(1.0, 0.0, X0, 0.0, -1.0, Y0 + ny))
    pts = _points(list(zip(rng.uniform(0, nx, 200), rng.uniform(0, ny, 200))))
    single = sample_raster(pts, tif, method="nearest", block=4096)
    tiled = sample_raster(pts, tif, method="nearest", block=8)
    np.testing.assert_array_equal(single["tiles_n"].to_numpy(), tiled["tiles_n"].to_numpy())


# ---------------------------------------------------------------------------
# API contract: CRS check, no mutation, method restriction, diff, inputs
# ---------------------------------------------------------------------------

def test_crs_mismatch_raises(north_up_tif):
    pts = _points([(2.3, 5.4)], crs="EPSG:4326")
    with pytest.raises(ValueError, match="different CRS"):
        sample_raster(pts, north_up_tif)


def test_missing_points_crs_raises(north_up_tif):
    pts = _points([(2.3, 5.4)], crs=None)
    with pytest.raises(ValueError, match="cannot verify CRS"):
        sample_raster(pts, north_up_tif)


def test_check_crs_false_escape_hatch_warns(north_up_tif):
    pts = _points([(2.3, 5.4)], crs="EPSG:4326")
    with pytest.warns(UserWarning, match="check_crs=False"):
        out = sample_raster(pts, north_up_tif, method="nearest", check_crs=False)
    assert out["north_up"].iloc[0] == pytest.approx(_exp(2.5, 5.5))


def test_input_gdf_not_mutated(north_up_tif):
    pts = _points([(2.3, 5.4)], height=[10.0])
    cols_before = list(pts.columns)
    out = sample_raster(pts, north_up_tif, diff=True)
    assert list(pts.columns) == cols_before  # no new columns on the input
    assert out is not pts
    assert "north_up" in out.columns and "north_up minus height" in out.columns


@pytest.mark.parametrize("method", ["cubic", "quintic", "bilinear", "spline"])
def test_unsupported_method_rejected(north_up_tif, method):
    with pytest.raises(ValueError, match="unsupported method"):
        sample_raster(_points([(2.3, 5.4)]), north_up_tif, method=method)


def test_diff_column_values(north_up_tif):
    pts = _points([(6.0, 4.0)], height=[20.0])
    out = sample_raster(pts, north_up_tif, method="linear", diff=True)
    assert out["north_up minus height"].iloc[0] == pytest.approx(_exp(6.0, 4.0) - 20.0)


def test_diff_without_height_column_raises(north_up_tif):
    with pytest.raises(ValueError, match="height"):
        sample_raster(_points([(6.0, 4.0)]), north_up_tif, diff=True)


def test_dataarray_input_matches_path_input(north_up_tif):
    pts = _points([(2.3, 5.4), (6.0, 4.0)])
    r = rioxarray.open_rasterio(north_up_tif)
    a = sample_raster(pts, r, method="linear")
    b = sample_raster(pts, north_up_tif, method="linear")
    np.testing.assert_array_equal(a[a.columns[-1]].to_numpy(), b["north_up"].to_numpy())


def test_in_memory_dataarray_no_source(north_up_tif):
    """Computed arrays (no encoding['source']) use the xarray fallback (B4 there too)."""
    r = rioxarray.open_rasterio(north_up_tif).squeeze("band", drop=True)
    mem = xr.DataArray(r.values, coords={"y": r.y.values, "x": r.x.values},
                       dims=("y", "x"), name="mem")
    mem = mem.rio.write_crs(CRS)
    assert "source" not in mem.encoding
    pts = _points([(2.3, 5.4), (6.0, 4.0), (-5.0, 4.0)])
    lin = sample_raster(pts, mem, method="linear")["mem"].to_numpy()
    near = sample_raster(pts, mem, method="nearest")["mem"].to_numpy()
    np.testing.assert_allclose(lin[:2], [_exp(2.3, 5.4), _exp(6.0, 4.0)], rtol=1e-12)
    # (6.0, 4.0) is on a pixel corner: the floor rule gives the east, south pixel (north-up)
    np.testing.assert_allclose(near[:2], [_exp(2.5, 5.5), _exp(6.5, 3.5)], rtol=1e-12)
    assert np.isnan(lin[2]) and np.isnan(near[2])  # outside -> NaN, not edge-snapped


def test_multiband_raster_rejected(tmp_path):
    arr = np.zeros((2, 4, 4), dtype="float64")
    with rasterio.open(
        tmp_path / "mb.tif", "w", driver="GTiff", height=4, width=4, count=2,
        dtype="float64", crs=CRS, transform=Affine(1.0, 0.0, X0, 0.0, -1.0, Y0 + 4.0),
    ) as dst:
        dst.write(arr)
    with pytest.raises(ValueError, match="single-band"):
        sample_raster(_points([(1.0, 1.0)]), str(tmp_path / "mb.tif"))


# ---------------------------------------------------------------------------
# radius mode: the area-weighted disc of sample_kernel, radius in ground meters
# ---------------------------------------------------------------------------

def _disc_px(tif, x, y, radius):
    """Radius of the disc in pixels of a 1 m grid: the radius over the ground
    length of one pixel step, a geodesic between the step's ends."""
    import pyproj
    crs = pyproj.CRS(CRS)
    to_geo = pyproj.Transformer.from_crs(crs, crs.geodetic_crs.to_2d(), always_xy=True)
    lo1, la1 = to_geo.transform(x - 0.5, y)
    lo2, la2 = to_geo.transform(x + 0.5, y)
    return radius / crs.get_geod().inv(lo1, la1, lo2, la2)[2]


@pytest.mark.parametrize("fixture", ["north_up_tif", "south_up_tif"])
def test_radius_known_neighborhood(fixture, request):
    """radius=1.0 at a pixel center: the center pixel and the 8 pixels the disc
    reaches. The weights are symmetric about the center, so on the plane the
    median and the mean are the center value. The absolute deviations 0, 1, 2, 3, 5
    carry weights 1, 2 w_d, 2 w_r, 2 w_r, 2 w_d with w_r about 0.46 and w_d about
    0.08, so their weighted median is 2."""
    tif = request.getfixturevalue(fixture)
    with pytest.warns(UserWarning, match="fewer than 10 pixels"):
        out = sample_raster(_points([(2.5, 5.5)]), tif, radius=1.0)
    name = out.columns[-5]
    assert list(out.columns[-5:]) == [name, f"{name}_nmad", f"{name}_n", f"{name}_mean",
                                      f"{name}_valid_fraction"]
    assert out[f"{name}_n"].iloc[0] == 9
    assert out[f"{name}_valid_fraction"].iloc[0] == 1.0
    assert out[name].iloc[0] == pytest.approx(_exp(2.5, 5.5), abs=1e-9)
    assert out[f"{name}_mean"].iloc[0] == pytest.approx(_exp(2.5, 5.5), abs=1e-9)
    assert out[f"{name}_nmad"].iloc[0] == pytest.approx(2 * 1.4826)


def test_radius_single_pixel(north_up_tif):
    """A disc inside the center pixel takes that pixel alone. The grid's scale
    factor here is about 1.002, so a radius of 0.5 m would reach the neighbors."""
    assert _disc_px(north_up_tif, X0 + 2.5, Y0 + 5.5, 0.49) < 0.5
    out = sample_raster(_points([(2.5, 5.5)]), north_up_tif, radius=0.49)
    assert out["north_up_n"].iloc[0] == 1
    assert out["north_up"].iloc[0] == pytest.approx(_exp(2.5, 5.5))
    assert out["north_up_nmad"].iloc[0] == 0.0


def test_radius_under_half_the_diagonal_at_a_corner(north_up_tif):
    """A point on a pixel corner, radius 0.6: no pixel center is within the radius,
    and the disc covers a quarter of each of the four pixels. The median of four
    equal weights is the mean of the middle two, the corner's plane value."""
    out = sample_raster(_points([(3.0, 5.0)]), north_up_tif, radius=0.6)
    assert out["north_up_n"].iloc[0] == 4
    assert out["north_up"].iloc[0] == pytest.approx(_exp(3.0, 5.0), abs=1e-9)
    assert out["north_up_mean"].iloc[0] == pytest.approx(_exp(3.0, 5.0), abs=1e-9)


def test_radius_excludes_nan_pixels_from_stats_and_n(nan_nodata_tif):
    """NaN-nodata pixel at the center: left out of the statistics and of n. The
    eight others are symmetric about the center, so the median and the mean are
    the center's plane value. The deviations 1, 2, 3, 5 split the weight in half at
    2, so their median is 2.5."""
    out = sample_raster(_points([(3.5, 5.5)]), nan_nodata_tif, radius=1.0)
    assert out["nan_nodata_n"].iloc[0] == 8
    assert 0.0 < out["nan_nodata_valid_fraction"].iloc[0] < 1.0
    assert out["nan_nodata"].iloc[0] == pytest.approx(_exp(3.5, 5.5), abs=1e-9)
    assert out["nan_nodata_nmad"].iloc[0] == pytest.approx(2.5 * 1.4826)
    assert out["nan_nodata_mean"].iloc[0] == pytest.approx(_exp(3.5, 5.5), abs=1e-9)


def test_radius_of_two_pixels_on_a_lattice(tmp_path):
    """0.3 m pixels at an origin that is not a round number, a radius of two pixels
    at pixel centers: the disc reaches 21 pixels, the 5 x 5 block less its corners,
    at every point. Floating-point slivers of the next ring are not counted."""
    n, a = 30, 0.3
    tif = _write_tif(tmp_path / "third_r.tif", np.ones((n, n)),
                     Affine(a, 0.0, 500000.1, 0.0, -a, 4100000.7))
    j, i = np.meshgrid(np.arange(5, 25), np.arange(5, 25))
    pts = gpd.GeoDataFrame(geometry=gpd.points_from_xy(
        500000.1 + (j.ravel() + 0.5) * a, 4100000.7 - (i.ravel() + 0.5) * a), crs=CRS)
    out = sample_raster(pts, tif, radius=2 * a)
    assert (out["third_r_n"] == 21).all()
    assert (out["third_r_valid_fraction"] == 1.0).all()


def test_radius_outside_raster_is_nan(north_up_tif):
    out = sample_raster(_points([(-5.0, 4.0), (3.0, 5.0)]), north_up_tif, radius=0.6)
    assert out["north_up_n"].tolist() == [0, 4]
    assert out["north_up_valid_fraction"].iloc[0] == 0.0
    assert np.isnan(out["north_up_mean"].iloc[0]) and np.isnan(out["north_up"].iloc[0])
    assert np.isfinite(out["north_up"].iloc[1])


def test_radius_clipped_at_raster_edge(north_up_tif):
    """A disc over the raster's corner pixel: the corner pixel, its two neighbors
    and the diagonal one, with part of the disc beyond the edge. The corner pixel
    holds more than half of the weight, so the median is its value."""
    out = sample_raster(_points([(0.5, 0.5)]), north_up_tif, radius=1.0)
    assert out["north_up_n"].iloc[0] == 4
    assert 0.0 < out["north_up_valid_fraction"].iloc[0] < 1.0
    assert out["north_up"].iloc[0] == pytest.approx(_exp(0.5, 0.5))


def test_radius_tiled_matches_single_window(tmp_path):
    """Tile seams (B11-style identity): radius results independent of tiling."""
    nx, ny = 64, 48
    rng = np.random.default_rng(21)
    arr = rng.normal(500.0, 20.0, size=(ny, nx))
    arr[10, 12] = np.nan  # a hole near a seam
    tif = _write_tif(tmp_path / "rtiles.tif", arr,
                     Affine(1.0, 0.0, X0, 0.0, -1.0, Y0 + ny), nodata=np.nan)
    xs = np.concatenate([rng.uniform(0.0, nx, 250), [15.9, 16.1, 31.5, 32.5, 16.0]])
    ys = np.concatenate([rng.uniform(0.0, ny, 250), [16.1, 15.9, 32.5, 31.5, 16.0]])
    pts = _points(list(zip(xs, ys)))
    single = sample_raster(pts, tif, radius=2.5, block=4096)
    tiled = sample_raster(pts, tif, radius=2.5, block=16)
    for suffix in ("", "_nmad", "_n", "_mean", "_valid_fraction"):
        np.testing.assert_array_equal(single[f"rtiles{suffix}"].to_numpy(),
                                      tiled[f"rtiles{suffix}"].to_numpy())


def test_radius_in_memory_matches_windowed(north_up_tif):
    r = rioxarray.open_rasterio(north_up_tif).squeeze("band", drop=True)
    mem = xr.DataArray(r.values, coords={"y": r.y.values, "x": r.x.values},
                       dims=("y", "x"), name="north_up").rio.write_crs(CRS)
    pts = _points([(2.5, 5.5), (0.5, 0.5), (7.9, 3.2)])
    a = sample_raster(pts, mem, radius=1.5)
    b = sample_raster(pts, north_up_tif, radius=1.5)
    for suffix in ("", "_nmad", "_n", "_mean", "_valid_fraction"):
        np.testing.assert_array_equal(a[f"north_up{suffix}"].to_numpy(),
                                      b[f"north_up{suffix}"].to_numpy())


def test_radius_diff_uses_median(north_up_tif):
    pts = _points([(2.5, 5.5)], height=[100.0])
    out = sample_raster(pts, north_up_tif, radius=1.0, diff=True)
    assert out["north_up minus height"].iloc[0] == pytest.approx(
        out["north_up"].iloc[0] - 100.0)


@pytest.mark.parametrize("bad", [0.0, -1.0, np.nan])
def test_radius_must_be_positive(north_up_tif, bad):
    with pytest.raises(ValueError, match="positive"):
        sample_raster(_points([(2.5, 5.5)]), north_up_tif, radius=bad)


def test_radius_mutually_exclusive_with_method(north_up_tif):
    with pytest.raises(ValueError, match="mutually exclusive"):
        sample_raster(_points([(2.5, 5.5)]), north_up_tif, method="nearest", radius=1.0)


def test_radius_errors_name_what_sample_raster_can_do(tmp_path):
    """sample_raster has no frame argument, so a radius-mode refusal never names
    one. A raster with no CRS names a CRS or declared_crs, and declared_crs then
    works. A raster on a non-Greenwich prime meridian names the point modes, and
    they work."""
    arr = _plane(*np.meshgrid(X0 + np.arange(NX) + 0.5, Y0 + NY - np.arange(NY) - 0.5))
    T = Affine(1.0, 0, X0, 0, -1.0, Y0 + NY)
    nocrs = _write_tif(tmp_path / "nocrs.tif", arr, T, crs=None)
    pts = _points([(5.5, 3.5)])
    with pytest.warns(UserWarning, match="check_crs=False"):
        with pytest.raises(ValueError, match="radius= .* needs the raster's CRS.*give the raster "
                                             "a CRS, or pass declared_crs") as err:
            sample_raster(pts, nocrs, radius=1.5, check_crs=False)
    assert "frame" not in str(err.value)
    out = sample_raster(pts, nocrs, radius=1.5, declared_crs=CRS)
    assert np.isfinite(out["nocrs"]).all()
    paris = _write_tif(tmp_path / "paris.tif", arr, T, crs="EPSG:27572")
    ppts = _points([(5.5, 3.5)], crs="EPSG:27572")
    with pytest.raises(NotImplementedError, match="Greenwich.*method='linear' or 'nearest' and "
                                                  "no radius") as err:
        sample_raster(ppts, paris, radius=1.5)
    assert "frame" not in str(err.value)
    assert np.isfinite(sample_raster(ppts, paris)["paris"]).all()


# ---------------------------------------------------------------------------
# vertical datum: a DECLARED conflict refuses, an undeclared side is trusted
# ---------------------------------------------------------------------------
def _da(crs):
    """In-memory plane raster (no source file) carrying ``crs``."""
    import pyproj
    j, i = np.meshgrid(np.arange(NX), np.arange(NY))
    arr = _plane(X0 + j + 0.5, Y0 + NY - i - 0.5)
    da = xr.DataArray(arr, dims=("y", "x"),
                      coords={"y": Y0 + NY - np.arange(NY) - 0.5, "x": X0 + np.arange(NX) + 0.5})
    return da.rio.write_crs(pyproj.CRS.from_user_input(crs).to_wkt())


NAD83_UTM11 = "EPSG:6340"
NAVD88_RASTER = "EPSG:6340+5703"


def test_navd88_raster_refuses_ellipsoidal_points():
    import pyproj
    pts = _points([(2.3, 5.4)], crs=pyproj.CRS(NAD83_UTM11).to_3d())      # 3D: ellipsoidal
    with pytest.raises(ValueError, match="ellipsoidal heights .*, the raster gravity"):
        sample_raster(pts, _da(NAVD88_RASTER))
    pts2d = _points([(2.3, 5.4)], crs=NAD83_UTM11)
    with pytest.raises(ValueError, match="ellipsoidal heights .*, the raster gravity"):
        sample_raster(pts2d, _da(NAVD88_RASTER), height_kind="ellipsoidal")


def test_undeclared_vertical_is_trusted_and_logged(caplog):
    import pyproj
    pts = _points([(2.3, 5.4)], crs=pyproj.CRS(NAD83_UTM11).to_3d())
    with caplog.at_level("INFO", logger="groundcontrol.sample"):
        out = sample_raster(pts, _da(NAD83_UTM11))                          # 2D header
    assert out["sampled"].iloc[0] == pytest.approx(_exp(2.3, 5.4))
    assert "vertical datum not checked" in caplog.text


def test_matching_vertical_passes_and_mismatch_escape_warns():
    pts = _points([(2.3, 5.4)], crs=NAD83_UTM11)
    out = sample_raster(pts, _da(NAVD88_RASTER), height_kind="gravity")
    assert out["sampled"].iloc[0] == pytest.approx(_exp(2.3, 5.4))
    with pytest.warns(UserWarning, match="allow_vertical_mismatch=True"):
        out = sample_raster(pts, _da(NAVD88_RASTER), height_kind="ellipsoidal",
                            allow_vertical_mismatch=True)
    assert out["sampled"].iloc[0] == pytest.approx(_exp(2.3, 5.4))


def test_declared_crs_vertical_is_the_one_checked():
    # header says 2D NAD83(2011); the caller declares the heights are NAVD88 (--vdatum contract)
    import pyproj
    pts = _points([(2.3, 5.4)], crs=pyproj.CRS(NAD83_UTM11).to_3d())
    with pytest.raises(ValueError, match="ellipsoidal heights .*, the raster gravity"):
        sample_raster(pts, _da(NAD83_UTM11), declared_crs=NAVD88_RASTER)


def test_height_kind_contradicting_a_declaring_crs_raises():
    import pyproj
    pts = _points([(2.3, 5.4)], crs=pyproj.CRS(NAD83_UTM11).to_3d())      # declares ellipsoidal
    with pytest.raises(ValueError, match="contradicts the points' own CRS"):
        sample_raster(pts, _da(NAVD88_RASTER), height_kind="gravity")


def test_redundant_height_kind_does_not_skip_the_gravity_datum_check():
    # points declare NAVD88; a consistent height_kind='gravity' must not hide NGVD29 on the raster
    pts = _points([(2.3, 5.4)], crs="EPSG:6340+5703")
    with pytest.raises(ValueError, match="gravity heights .*, the raster gravity"):
        sample_raster(pts, _da("EPSG:6340+7968"), height_kind="gravity")
    with pytest.raises(ValueError, match="gravity heights .*, the raster gravity"):
        sample_raster(pts, _da("EPSG:6340+7968"))


def test_declared_crs_must_describe_this_raster_and_frame():
    # Copilot on PR #35 round 2: with matching horizontals, an unrelated declared_crs (another
    # UTM zone, ellipsoidal) silently suppressed the NAVD88-vs-ellipsoidal conflict
    import pyproj
    pts = _points([(2.3, 5.4)], crs=pyproj.CRS(NAD83_UTM11).to_3d())
    with pytest.raises(ValueError, match="does not describe this raster"):
        sample_raster(pts, _da(NAVD88_RASTER), declared_crs=pyproj.CRS("EPSG:6339").to_3d())
    # a declaration of THIS grid in the points' frame still works, and still checks the vertical
    with pytest.raises(ValueError, match="ellipsoidal heights .*, the raster gravity"):
        sample_raster(pts, _da(NAD83_UTM11), declared_crs=NAVD88_RASTER)
    out = sample_raster(pts, _da(NAD83_UTM11), declared_crs=pyproj.CRS(NAD83_UTM11).to_3d())
    assert out["sampled"].iloc[0] == pytest.approx(_exp(2.3, 5.4))


def test_authority_equivalent_encoding_is_the_same_frame():
    # Copilot on PR #35 pass 3: the sampler used raw .equals, refusing a WKT1_ESRI .prj of the
    # raster's own geographic CRS that compare_frames calls equal
    import pyproj
    esri = pyproj.CRS("EPSG:6318").to_wkt(version="WKT1_ESRI")
    assert not pyproj.CRS(esri).equals(pyproj.CRS("EPSG:6318"))        # the premise
    pts = _points([(2.3, 5.4)], crs=esri)
    out = sample_raster(pts, _da("EPSG:6318"))
    assert out["sampled"].iloc[0] == pytest.approx(_exp(2.3, 5.4))
    out = sample_raster(pts, _da("EPSG:6318"), declared_crs="EPSG:6318")
    assert out["sampled"].iloc[0] == pytest.approx(_exp(2.3, 5.4))


def test_bad_height_kind_rejected(north_up_tif):
    with pytest.raises(ValueError, match="height_kind"):
        sample_raster(_points([(2.3, 5.4)]), north_up_tif, height_kind="orthometric")
