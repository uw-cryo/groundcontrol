"""The reader behind every sampler: input kinds, sidecars, masks, pixel registration.

All offline, synthetic GeoTIFFs and hand-written VRTs in tmp_path.
"""

import logging
import os
import warnings

import numpy as np
import pyproj
import pytest
import rasterio
import rioxarray
import xarray as xr
from rasterio.enums import Resampling
from rasterio.transform import Affine

from groundcontrol import sample as gs
from groundcontrol.sample import sample_gradient, sample_kernel, sample_points

UTM = "EPSG:32611"
X0, Y0 = 560000.0, 4100000.0


def _surface(x, y):
    """A smooth surface with curvature, so that a shifted read changes values."""
    u, v = x - X0, y - Y0
    return 1500.0 + 0.21 * u - 0.13 * v + 3.0 * np.sin(u / 23.0) * np.cos(v / 31.0)


def _grid(n=80, px=1.0, south_up=False, x0=X0, y0=Y0):
    j, i = np.meshgrid(np.arange(n), np.arange(n))
    if south_up:
        T = Affine(px, 0, x0, 0, px, y0)
    else:
        T = Affine(px, 0, x0, 0, -px, y0 + n * px)
    return T, T.c + (j + 0.5) * T.a, T.f + (i + 0.5) * T.e


def _write(path, z, T, crs=UTM, nodata=None, dtype="float64", count=1, tags=None, **kw):
    z = np.asarray(z)
    with rasterio.open(path, "w", driver="GTiff", height=z.shape[-2], width=z.shape[-1],
                       count=count, dtype=dtype, crs=crs, transform=T, nodata=nodata, **kw) as d:
        if tags:
            d.update_tags(**tags)
        d.write(z.astype(dtype) if count > 1 else z.astype(dtype)[None])
    return str(path)


def _tif(tmp_path, name="s.tif", n=80, px=1.0, **kw):
    T, xc, yc = _grid(n, px)
    return _write(tmp_path / name, _surface(xc, yc), T, **kw)


def _pts(n=300, lo=-2.0, hi=82.0, seed=0):
    rng = np.random.default_rng(seed)
    return X0 + rng.uniform(lo, hi, n), Y0 + rng.uniform(lo, hi, n)


def _all(r, x, y, crs=UTM, **kw):
    """Point, gradient and kernel results of one raster, as a dict of arrays."""
    out = {}
    for m in ("nearest", "linear"):
        out[m] = sample_points(r, x, y, points_crs=crs, method=m, **kw)["value"]
    g = sample_gradient(r, x, y, points_crs=crs, k=3, frame="grid", **kw)
    out.update({f"g_{k}": g[k] for k in ("dzdx", "dzdy", "count")})
    kr = sample_kernel(r, x, y, points_crs=crs, shape="rectangle", length=6.0, width=3.0,
                       azimuth=30.0, stats=("mean", "median"), min_valid_fraction=0.0, **kw)
    out.update({f"k_{k}": v for k, v in kr.items()})
    return out


def _assert_same(a, b):
    for key in a:
        np.testing.assert_array_equal(a[key], b[key], err_msg=key)


def _vrt(path, sources, W, H, T, crs=UTM, dtype="Float64"):
    """A hand-written VRT. ``sources``: (file, x_off, y_off, width, height) placed at
    those pixel offsets of the VRT grid."""
    srcs = "".join(
        f"<SimpleSource><SourceFilename relativeToVRT=\"0\">{f}</SourceFilename>"
        f"<SourceBand>1</SourceBand><SrcRect xOff=\"0\" yOff=\"0\" xSize=\"{w}\" ySize=\"{h}\"/>"
        f"<DstRect xOff=\"{xo}\" yOff=\"{yo}\" xSize=\"{w}\" ySize=\"{h}\"/></SimpleSource>"
        for f, xo, yo, w, h in sources)
    xml = (f"<VRTDataset rasterXSize=\"{W}\" rasterYSize=\"{H}\">"
           f"<SRS>{pyproj.CRS(crs).to_wkt()}</SRS>"
           f"<GeoTransform>{T.c!r}, {T.a!r}, 0, {T.f!r}, 0, {T.e!r}</GeoTransform>"
           f"<VRTRasterBand dataType=\"{dtype}\" band=\"1\">{srcs}</VRTRasterBand></VRTDataset>")
    open(path, "w").write(xml)
    return str(path)


# ---------------------------------------------------------------------------
# input kinds (test 27)
# ---------------------------------------------------------------------------

def test_path_dataset_lazy_and_in_memory_inputs_agree(tmp_path):
    """Test 27. Path, open dataset, DataArray with a source and a loaded DataArray
    give identical point and gradient results. The open dataset is still open
    afterward."""
    tif = _tif(tmp_path, nodata=-9999.0)
    x, y = _pts()
    ref = _all(tif, x, y)
    with rasterio.open(tif) as ds:
        _assert_same(ref, _all(ds, x, y))
        assert not ds.closed
        ds.read(1, window=((0, 1), (0, 1)))
    lazy = rioxarray.open_rasterio(tif)
    assert not gs._in_memory(lazy)
    _assert_same(ref, _all(lazy, x, y))
    mem = rioxarray.open_rasterio(tif).squeeze("band", drop=True).load()
    assert gs._in_memory(mem)
    _assert_same(ref, _all(mem, x, y))
    assert np.isfinite(ref["linear"]).sum() > 250


def test_in_memory_flag_helper():
    """The private xarray flag is read in one helper. An object without the flag
    counts as lazy."""
    assert gs._in_memory(xr.DataArray(np.zeros((3, 3)), dims=("y", "x")))

    class NoFlag:
        variable = object()
    assert not gs._in_memory(NoFlag())


def test_dask_without_source_raises(tmp_path):
    pytest.importorskip("dask")
    tif = _tif(tmp_path)
    da = rioxarray.open_rasterio(tif, chunks=True).squeeze("band", drop=True)
    w = da.where(da > 0)
    assert "source" not in w.encoding and not gs._in_memory(w)
    with pytest.raises(ValueError, match="lazy and has no source file.*compute"):
        sample_points(w, [X0 + 5], [Y0 + 5], points_crs=UTM)


def test_dataarray_rule_rows(tmp_path):
    """A DataArray is sampled from its own values unless it is an untouched lazy
    view of one file. Each row: the array's own value, or a ValueError."""
    T, xc, yc = _grid(40, 1.0)
    z1 = _surface(xc, yc)
    two = _write(tmp_path / "two.tif", np.stack([z1, z1 + 500.0]), T, count=2)
    one = _write(tmp_path / "one.tif", z1, T)
    px, py = np.array([X0 + 10.3, X0 + 33.6]), np.array([Y0 + 21.05, Y0 + 30.2])
    truth = sample_points(one, px, py, points_crs=UTM, method="nearest")["value"]

    def nearest(r):
        return sample_points(r, px, py, points_crs=UTM, method="nearest")["value"]

    # band 2 of a two-band file: lazy -> refused; loaded -> band 2's own values
    for sel in (lambda d: d.isel(band=1), lambda d: d.sel(band=2)):
        with pytest.raises(ValueError, match="2 bands.*pass the file path.*compute"):
            nearest(sel(rioxarray.open_rasterio(two)))
        np.testing.assert_array_equal(nearest(sel(rioxarray.open_rasterio(two)).load()),
                                      truth + 500.0)
    with pytest.raises(ValueError, match="2 bands"):
        nearest(rioxarray.open_rasterio(two))
    # a 10 m coordinate shift: lazy -> refused; loaded -> the shifted surface
    lazy = rioxarray.open_rasterio(one).squeeze("band", drop=True)
    with pytest.raises(ValueError, match="coordinates are not the file's.*compute"):
        nearest(lazy.assign_coords(x=lazy.x + 10.0))
    shifted = lazy.load().assign_coords(x=lazy.x + 10.0)
    np.testing.assert_array_equal(
        nearest(shifted),
        sample_points(one, px - 10.0, py, points_crs=UTM, method="nearest")["value"])
    # edited values in memory: the array's values
    base = rioxarray.open_rasterio(one).squeeze("band", drop=True)
    np.testing.assert_array_equal(nearest(base.copy(data=base.values + 100.0)), truth + 100.0)
    loaded = rioxarray.open_rasterio(one).squeeze("band", drop=True).load()
    loaded.values[:] += 100.0
    np.testing.assert_array_equal(nearest(loaded), truth + 100.0)
    # a subset that leaves out point 2: lazy -> refused; loaded -> NaN for point 2
    sub = rioxarray.open_rasterio(one).squeeze("band", drop=True).isel(x=slice(0, 30))
    with pytest.raises(ValueError, match="shape"):
        nearest(sub)
    got = nearest(sub.load())
    assert got[0] == truth[0] and np.isnan(got[1])
    # a reprojection is a new in-memory grid, sampled as such
    rep = rioxarray.open_rasterio(one).squeeze("band", drop=True).rio.reproject("EPSG:32610")
    assert gs._in_memory(rep)
    q = pyproj.Transformer.from_crs(UTM, "EPSG:32610", always_xy=True).transform(px, py)
    assert np.isfinite(sample_points(rep, *q, points_crs="EPSG:32610")["value"]).all()


def test_lazy_array_own_nodata_is_missing(tmp_path):
    """A lazy array read from its file keeps its own nodata: a value the array
    declares as nodata, which the file does not, is missing data in the result,
    with and without dask. The other point keeps its value."""
    T, xc, yc = _grid(40, 1.0)
    z = _surface(xc, yc)
    z[10, 10] = 1234.0
    tif = _write(tmp_path / "own.tif", z, T, nodata=-9999.0)
    x, y = np.array([xc[10, 10], xc[20, 20]]), np.array([yc[10, 10], yc[20, 20]])
    arrays = [rioxarray.open_rasterio(tif).rio.write_nodata(1234.0)]
    try:
        import dask  # noqa: F401
        arrays.append(rioxarray.open_rasterio(tif, chunks=True).rio.write_nodata(1234.0))
    except ImportError:
        pass
    for d in arrays:
        assert not gs._in_memory(d) and d.rio.nodata == 1234.0
        v = sample_points(d, x, y, points_crs=UTM, method="nearest")["value"]
        assert np.isnan(v[0]) and v[1] == z[20, 20]
    assert sample_points(tif, x, y, points_crs=UTM, method="nearest")["value"][0] == 1234.0


def test_in_memory_array_nodata_is_missing(tmp_path):
    """An in-memory array's own nodata is missing data, for a loaded array and for
    a hand-built one, in points and kernels alike."""
    T, xc, yc = _grid(40, 1.0)
    z = _surface(xc, yc)
    z[10, 10] = 1234.0
    loaded = rioxarray.open_rasterio(_write(tmp_path / "m.tif", z, T)).squeeze(
        "band", drop=True).load().rio.write_nodata(1234.0)
    hand = xr.DataArray(z, dims=("y", "x"), coords={"y": yc[:, 0], "x": xc[0]})
    hand = hand.rio.write_crs(UTM).rio.write_nodata(1234.0)
    x, y = np.array([xc[10, 10], xc[20, 20]]), np.array([yc[10, 10], yc[20, 20]])
    for d in (loaded, hand):
        assert gs._in_memory(d)
        v = sample_points(d, x, y, points_crs=UTM, method="nearest")["value"]
        assert np.isnan(v[0]) and v[1] == z[20, 20]
        k = sample_kernel(d, x, y, points_crs=UTM, shape="ellipse", length=1.0, width=1.0,
                          min_valid_fraction=0.0)
        assert k["count"].tolist() == [0, 1] and k["valid_fraction"][0] == 0.0


def test_lazy_array_with_another_crs_raises(tmp_path):
    """A lazy array whose CRS was rewritten after the open is not the file: the
    sampler raises rather than read the file under the array's CRS."""
    tif = _tif(tmp_path)
    for d in (rioxarray.open_rasterio(tif).rio.write_crs("EPSG:32612"),
              rioxarray.open_rasterio(tif).squeeze("band", drop=True).rio.write_crs("EPSG:32612")):
        assert not gs._in_memory(d)
        with pytest.raises(ValueError, match="its CRS EPSG:32612 is not the file's EPSG:32611"):
            sample_points(d, [X0 + 5.5], [Y0 + 5.5], points_crs=UTM)


def _plus_100_assigned(d):
    d = d.copy()
    d.data = d.data + 100.0
    return d


def _loaded_plus_100_rechunked(d):
    d = d.load()
    d.values[:] += 100.0
    return d.chunk()


#: operations after open_rasterio whose result keeps encoding["source"] but whose
#: values the file does not hold (or is not known to hold)
_MODIFIED_LAZY = {
    "copy(data=+100)": lambda d: d.copy(data=d.data + 100.0),
    ".data assigned +100": _plus_100_assigned,
    "roll": lambda d: d.roll(x=5, roll_coords=False),
    "shift": lambda d: d.shift(x=5),
    "values flipped, same coords": lambda d: d.copy(data=d.data[..., ::-1, :]),
    "map_blocks(+100)": lambda d: d.map_blocks(lambda b: b + 100.0, template=d),
    "load, +100, chunk": _loaded_plus_100_rechunked,
    "rechunk": lambda d: d.chunk({"x": 20}),
    "persist": lambda d: d.persist(),
}

#: operations that keep the opener's own read of the file
_KEPT_LAZY = {
    "untouched": lambda d: d,
    "squeeze": lambda d: d.squeeze("band", drop=True),
    "isel(band=0)": lambda d: d.isel(band=0),
    "rename, attrs, nodata": lambda d: d.rename("q").assign_attrs(k=1).rio.write_nodata(-1.0),
}


def _own_values(d, x, y):
    d = d.squeeze("band", drop=True) if "band" in d.dims else d
    return d.sel(x=xr.DataArray(x, dims="z"), y=xr.DataArray(y, dims="z"),
                 method="nearest").values.astype("float64")


def test_modified_dask_arrays_raise(tmp_path):
    """A dask array opened with chunks and then changed keeps encoding["source"],
    its coordinates and its CRS. Every such array raises: the file does not hold
    its values. The opener's own array, with its band selected or with a new name,
    attributes or nodata, is read from the file and gives its own values."""
    pytest.importorskip("dask")
    tif = _tif(tmp_path)
    other = _write(tmp_path / "other.tif", np.zeros((80, 80)), _grid(80)[0])
    x, y = np.array([X0 + 10.3, X0 + 65.6]), np.array([Y0 + 21.05, Y0 + 30.2])
    for name, op in _MODIFIED_LAZY.items():
        d = op(rioxarray.open_rasterio(tif, chunks=True))
        assert d.encoding.get("source") and not gs._in_memory(d), name
        for call in _every_entry_point(d, x, y):
            with pytest.raises(ValueError, match="not provably the array rioxarray.open_rasterio "
                                                 r"returned.*\.compute\(\) or \.load\(\)"):
                call()
    swapped = rioxarray.open_rasterio(tif, chunks=True)
    swapped = swapped.copy(data=rioxarray.open_rasterio(other, chunks=True).data)
    with pytest.raises(ValueError, match="not provably"):
        sample_points(swapped, x, y, points_crs=UTM)
    for name, op in _KEPT_LAZY.items():
        d = op(rioxarray.open_rasterio(tif, chunks=True))
        got = sample_points(d, x, y, points_crs=UTM, method="nearest")["value"]
        np.testing.assert_array_equal(got, _own_values(d, x, y), err_msg=name)


def test_reindexed_lazy_arrays_raise(tmp_path):
    """Without dask: a lazily indexed array reversed and given the file's
    coordinates back, or holding another file's backend, raises. Operations that
    compute values load them, and the array is then sampled from its own values."""
    tif = _tif(tmp_path)
    other = _write(tmp_path / "other.tif", np.zeros((80, 80)), _grid(80)[0])
    x, y = np.array([X0 + 10.3, X0 + 65.6]), np.array([Y0 + 21.05, Y0 + 30.2])
    lazy = rioxarray.open_rasterio(tif)
    rev = lazy.isel(x=slice(None, None, -1)).assign_coords(x=lazy.x)
    swapped = lazy.copy(data=rioxarray.open_rasterio(other).variable._data)
    for d, why in ((rev, "indexed after the file was opened"),
                   (swapped, "read from another file")):
        assert d.encoding.get("source") and not gs._in_memory(d)
        for call in _every_entry_point(d, x, y):
            with pytest.raises(ValueError, match=f"not provably.*{why}"):
                call()
    for name, op in list(_KEPT_LAZY.items()) + [("roll", lambda d: d.roll(x=5, roll_coords=False)),
                                                ("+100", lambda d: d.copy(data=d.data + 100.0))]:
        d = op(rioxarray.open_rasterio(tif))
        got = sample_points(d, x, y, points_crs=UTM, method="nearest")["value"]
        np.testing.assert_array_equal(got, _own_values(d, x, y), err_msg=name)


def _every_entry_point(r, x, y):
    """One call of each entry point and method on ``r``."""
    import geopandas as gpd
    gdf = gpd.GeoDataFrame(geometry=gpd.points_from_xy(x, y), crs=UTM)
    return [lambda: sample_points(r, x, y, points_crs=UTM, method="nearest"),
            lambda: sample_points(r, x, y, points_crs=UTM, method="linear"),
            lambda: gs.sample_raster(gdf, r, method="nearest"),
            lambda: gs.sample_raster(gdf, r, radius=2.0),
            lambda: sample_kernel(r, x, y, points_crs=UTM, shape="ellipse", length=4.0,
                                  width=4.0),
            lambda: sample_gradient(r, x, y, points_crs=UTM, k=1)]


def test_in_memory_array_with_uneven_coordinates_raises(tmp_path):
    """A loaded array with a gap in its coordinates, from a list isel or from
    xr.concat of two tiles, raises for every entry point and method, naming the
    axis and the departure in pixels. So do halves swapped out of order and a
    gap along y. The same array without the gap still samples."""
    tif = _tif(tmp_path)
    base = rioxarray.open_rasterio(tif).squeeze("band", drop=True).load()
    x, y = np.array([X0 + 10.3, X0 + 65.6]), np.array([Y0 + 21.05, Y0 + 30.2])
    gapped = {
        "isel": (base.isel(x=np.r_[0:30, 50:80]), "x"),
        "concat": (xr.concat([base.isel(x=slice(0, 30)), base.isel(x=slice(50, 80))], dim="x"),
                   "x"),
        "swapped": (base.isel(x=np.r_[40:80, 0:40]), "x"),
        "y gap": (base.isel(y=np.r_[0:20, 25:80]), "y"),
    }
    for name, (arr, axis) in gapped.items():
        assert gs._in_memory(arr), name
        for call in _every_entry_point(arr, x, y):
            with pytest.raises(ValueError, match=f"{axis} coordinates are not evenly spaced: "
                                                 r"the largest departure .* [0-9.e+-]+ pixels"):
                call()
    hand = xr.DataArray(np.ones((5, 6)), dims=("y", "x"),
                        coords={"y": [5.5, 4.5, 3.5, 2.5, 1.5],
                                "x": [0.5, 1.5, 2.5, 3.5, 4.5, 9.5]})
    with pytest.raises(ValueError, match="x coordinates are not evenly spaced.*1.77778 pixels"):
        sample_points(hand.rio.write_crs(UTM), [1.0], [2.0], points_crs=UTM)
    for call in _every_entry_point(base, x, y):
        call()
    np.testing.assert_array_equal(sample_points(base, x, y, points_crs=UTM)["value"],
                                  sample_points(tif, x, y, points_crs=UTM)["value"])


def test_float32_coordinates_of_a_regular_grid_are_sampled():
    """Coordinates stored as float32, as many netCDF files hold them, round by a few
    hundredths of a pixel on a 1 arc-second grid. The array is a regular grid and is
    sampled. The same array with one column missing still raises."""
    n, step = 400, 1.0 / 3600.0
    lon = -120.0 + (np.arange(n) + 0.5) * step
    lat = 40.0 - (np.arange(n) + 0.5) * step
    z = 1000.0 + 0.1 * np.arange(n)[None, :] + 0.05 * np.arange(n)[:, None]
    da = xr.DataArray(z, dims=("y", "x"),
                      coords={"y": lat.astype("float32"), "x": lon.astype("float32")})
    da = da.rio.write_crs("EPSG:4326")
    assert float(np.abs(da.x.values.astype("float64") - lon).max()) / step > 1e-3
    cols, rows = np.array([20.3, 200.0, 371.6]), np.array([33.1, 180.5, 350.2])
    x, y = -120.0 + (cols + 0.5) * step, 40.0 - (rows + 0.5) * step
    got = sample_points(da, x, y, points_crs="EPSG:4326", method="linear")["value"]
    np.testing.assert_allclose(got, 1000.0 + 0.1 * cols + 0.05 * rows, atol=0.02)
    gap = da.isel(x=np.r_[0:150, 151:n])
    with pytest.raises(ValueError, match="not evenly spaced"):
        sample_points(gap, x, y, points_crs="EPSG:4326", method="linear")


def test_untouched_open_dataset_array_is_read_from_its_file(tmp_path):
    """A dask array from ``xr.open_dataset(engine="rasterio")`` is the opener's own
    view of the file and gives the path's results. The same array with changed values
    raises."""
    pytest.importorskip("dask")
    tif = _tif(tmp_path, nodata=-9999.0)
    x, y = _pts()
    ref = _all(tif, x, y)
    da = xr.open_dataset(tif, engine="rasterio", chunks={})["band_data"]
    assert not gs._in_memory(da)
    _assert_same(ref, _all(da, x, y))
    with pytest.raises(ValueError, match="lazy view"):
        sample_points(da.copy(data=da.data + 100.0), x, y, points_crs=UTM)


def test_in_memory_array_with_one_row_or_column_raises(tmp_path):
    """A loaded array one pixel tall or wide has no pixel size along that axis:
    every entry point raises instead of placing every point in that pixel."""
    base = rioxarray.open_rasterio(_tif(tmp_path)).squeeze("band", drop=True).load()
    x, y = np.array([X0 + 10.3]), np.array([Y0 + 79.5])
    for arr, axis in ((base.isel(y=[0]), "y"), (base.isel(x=[10]), "x")):
        for call in _every_entry_point(arr, x, y):
            with pytest.raises(ValueError, match=f"single {axis} coordinate.*cannot be determined"):
                call()


def test_scale_and_offset_raw_values_are_refused_decoded_heights_are_sampled(tmp_path):
    """A file band with a scale and an offset stores raw values: a path, an open
    dataset and a lazy array, which is read from the file, all raise. A loaded
    array holding the raw values carries the scale in its attributes and raises.
    The remedy the file's message names, the array decoded with
    mask_and_scale=True and loaded, holds heights and is sampled by every entry
    point."""
    T, xc, yc = _grid(20, 1.0)
    p = tmp_path / "scaled.tif"
    with rasterio.open(p, "w", driver="GTiff", height=20, width=20, count=1, dtype="int16",
                       crs=UTM, transform=T, nodata=-32768) as d:
        d.write(np.full((1, 20, 20), 2105, dtype="int16"))
        d.scales = (0.01,)
        d.offsets = (1000.0,)
    x, y = np.array([X0 + 9.5]), np.array([Y0 + 9.5])
    file_msg = (r"stores raw values, not heights.*"
                r"rioxarray\.open_rasterio\(path, mask_and_scale=True\)\.load\(\)")
    for r in (str(p), rioxarray.open_rasterio(p, mask_and_scale=True)):
        with pytest.raises(ValueError, match=file_msg):
            sample_points(r, x, y, points_crs=UTM)
    with rasterio.open(p) as ds:
        with pytest.raises(ValueError, match=file_msg):
            sample_gradient(ds, x, y, points_crs=UTM, k=1)
    raw = rioxarray.open_rasterio(p).load()
    assert raw.attrs["scale_factor"] == 0.01
    with pytest.raises(ValueError, match="scale_factor 0.01 and add_offset 1000.0 in its "
                                         "attributes.*raw stored values"):
        sample_points(raw, x, y, points_crs=UTM)
    decoded = rioxarray.open_rasterio(p, mask_and_scale=True).load()
    assert "scale_factor" not in decoded.attrs and decoded.encoding["scale_factor"] == 0.01
    for call in _every_entry_point(decoded, x, y):
        call()
    for m in ("nearest", "linear"):
        v = sample_points(decoded, x, y, points_crs=UTM, method=m)["value"]
        np.testing.assert_allclose(v, 1021.05, rtol=0, atol=1e-4)
    k = sample_kernel(decoded, x, y, points_crs=UTM, shape="ellipse", length=3.0, width=3.0,
                      stats=("mean",))
    np.testing.assert_allclose(k["mean"], 1021.05, rtol=0, atol=1e-4)


def test_refused_datasets(tmp_path):
    tif = _tif(tmp_path)
    x, y = [X0 + 5.5], [Y0 + 5.5]
    ds = rasterio.open(tif)
    ds.close()
    with pytest.raises(ValueError, match="is closed"):
        sample_points(ds, x, y, points_crs=UTM)
    with rasterio.open(tif) as src, rasterio.vrt.WarpedVRT(src) as vrt:
        with pytest.raises(ValueError, match="WarpedVRT"):
            sample_points(vrt, x, y, points_crs=UTM)
    with pytest.raises(TypeError, match="raster path, an open rasterio dataset"):
        sample_points(np.zeros((3, 3)), x, y, points_crs=UTM)
    T, xc, yc = _grid(20, 1.0)
    two = _write(tmp_path / "two.tif", np.stack([xc, yc]), T, count=2)
    with pytest.raises(ValueError, match="single-band"):
        sample_gradient(two, x, y, points_crs=UTM, k=1)


# ---------------------------------------------------------------------------
# sidecars, GDAL configuration, masks
# ---------------------------------------------------------------------------

def _pam_srs(path, crs):
    open(str(path) + ".aux.xml", "w").write(
        f"<PAMDataset><SRS dataAxisToSRSAxisMapping=\"1,2\">{pyproj.CRS(crs).to_wkt()}</SRS>"
        "</PAMDataset>")


def test_crs_only_in_a_sidecar_is_read_with_the_callers_pam_off(tmp_path):
    """A CRS that lives only in .aux.xml: the same values inside the caller's
    rasterio.Env(GDAL_PAM_ENABLED="NO") as with PAM on."""
    T, xc, yc = _grid(40, 1.0)
    tif = _write(tmp_path / "pam.tif", _surface(xc, yc), T, crs=None)
    _pam_srs(tif, UTM)
    x, y = _pts(50, 1, 39)
    on = _all(tif, x, y)
    with rasterio.Env(GDAL_PAM_ENABLED="NO"):
        with rasterio.open(tif) as ds:
            assert not ds.crs                      # the caller's own open sees no CRS
        off = _all(tif, x, y)
    _assert_same(on, off)
    assert np.isfinite(on["linear"]).all()


def test_sampling_writes_no_sidecar(tmp_path):
    tif = _tif(tmp_path, nodata=-9999.0)
    x, y = _pts(50)
    _all(tif, x, y)
    with rasterio.open(tif) as ds:
        _all(ds, x, y)
    _all(rioxarray.open_rasterio(tif), x, y)
    assert sorted(os.listdir(tmp_path)) == ["s.tif"]


def test_a_sidecar_is_logged_and_read(tmp_path, caplog):
    """GDAL lets a sidecar override a GeoTIFF's nodata and CRS when PAM is on. The
    sampler reads it and logs that it is there; no log without a sidecar."""
    T, xc, yc = _grid(40, 1.0)
    z = _surface(xc, yc)
    z[10, 10] = 1234.0
    tif = _write(tmp_path / "nd.tif", z, T, nodata=-9999.0)
    x, y = [T.c + 10.5], [T.f - 10.5]
    caplog.set_level(logging.INFO, logger="groundcontrol.sample")
    assert sample_points(tif, x, y, points_crs=UTM, method="nearest")["value"][0] == 1234.0
    assert not [r for r in caplog.records if "sidecar" in r.getMessage()]
    open(tif + ".aux.xml", "w").write(
        "<PAMDataset><PAMRasterBand band=\"1\"><NoDataValue>1234</NoDataValue>"
        "</PAMRasterBand></PAMDataset>")
    caplog.clear()
    assert np.isnan(sample_points(tif, x, y, points_crs=UTM, method="nearest")["value"][0])
    msgs = [r.getMessage() for r in caplog.records if "sidecar" in r.getMessage()]
    assert msgs == ["sidecar nd.tif.aux.xml present; its georeferencing and nodata are read"]
    _pam_srs(tif, "EPSG:32612")                       # now the sidecar's CRS wins
    with pytest.raises(ValueError, match="different CRSs"):
        sample_points(tif, x, y, points_crs=UTM)
    assert np.isfinite(sample_points(tif, x, y, points_crs="EPSG:32612")["value"]).all()


def test_no_sidecar_probe_on_vsi_paths(tmp_path, monkeypatch):
    tif = _tif(tmp_path, n=20)
    seen = []
    real = os.path.exists
    monkeypatch.setattr(gs.os.path, "exists", lambda p: seen.append(p) or real(p))
    with rasterio.io.MemoryFile(open(tif, "rb").read()) as mf:
        sample_points(mf.name, [X0 + 5.5], [Y0 + 5.5], points_crs=UTM)
    assert not [p for p in seen if str(p).startswith("/vsi")]
    sample_points(tif, [X0 + 5.5], [Y0 + 5.5], points_crs=UTM)
    assert tif + ".aux.xml" in seen


def test_per_dataset_mask_band_is_invalid(tmp_path):
    """A pixel under the file's internal mask band, with no nodata value, is
    missing data for points and gradients alike."""
    T, xc, yc = _grid(40, 1.0)
    p = tmp_path / "masked.tif"
    with rasterio.Env(GDAL_TIFF_INTERNAL_MASK=True):
        with rasterio.open(p, "w", driver="GTiff", height=40, width=40, count=1,
                           dtype="float64", crs=UTM, transform=T) as d:
            d.write(_surface(xc, yc)[None])
            m = np.full((40, 40), 255, dtype="uint8")
            m[20, 20] = 0
            d.write_mask(m)
    with rasterio.open(p) as d:
        assert d.nodata is None and d.read(1)[20, 20] == pytest.approx(_surface(xc, yc)[20, 20])
    x, y = np.array([xc[20, 20], xc[20, 25]]), np.array([yc[20, 20], yc[20, 25]])
    v = sample_points(str(p), x, y, points_crs=UTM, method="nearest")["value"]
    assert np.isnan(v[0]) and np.isfinite(v[1])
    g = sample_gradient(str(p), x, y, points_crs=UTM, k=2, frame="grid")
    assert g["count"].tolist() == [24, 25]
    assert np.isnan(g["dzdx"][0]) and np.isfinite(g["dzdx"][1])
    lin = sample_points(str(p), x + 0.3, y + 0.2, points_crs=UTM)["value"]
    assert np.isnan(lin[0]) and np.isfinite(lin[1])
    k = sample_kernel(str(p), x, y, points_crs=UTM, shape="ellipse", length=3.0, width=3.0)
    assert k["count"].tolist() == [8, 9]
    assert k["valid_fraction"][0] < 1.0 and k["valid_fraction"][1] == 1.0
    assert np.isnan(k["mean"][0]) and np.isfinite(k["mean"][1])


def test_declared_crs_stands_in_for_a_missing_one(tmp_path, caplog):
    T, xc, yc = _grid(40, 1.0)
    tif = _write(tmp_path / "nocrs.tif", _surface(xc, yc), T, crs=None)
    x, y = _pts(20, 3, 37)
    with pytest.raises(ValueError, match="cannot verify CRS agreement"):
        sample_points(tif, x, y, points_crs=UTM)
    caplog.set_level(logging.WARNING, logger="groundcontrol.sample")
    v = sample_points(tif, x, y, points_crs=UTM, declared_crs=UTM)["value"]
    assert any("reports no CRS" in r.getMessage() for r in caplog.records)
    ref = _tif(tmp_path, name="withcrs.tif", n=40)
    np.testing.assert_array_equal(v, sample_points(ref, x, y, points_crs=UTM)["value"])
    g = sample_gradient(tif, x, y, points_crs=UTM, declared_crs=UTM, k=2)
    np.testing.assert_array_equal(
        g["dzde"], sample_gradient(ref, x, y, points_crs=UTM, k=2)["dzde"])
    with pytest.raises(ValueError, match="different CRSs"):
        sample_points(tif, x, y, points_crs=UTM, declared_crs="EPSG:32612")


# ---------------------------------------------------------------------------
# pixel registration, overviews, mosaics (tests 21, 22, 23)
# ---------------------------------------------------------------------------

def test_point_tag_area_twin_and_vrt_agree(tmp_path):
    """Test 21. One grid written as AREA_OR_POINT=Point and as Area, and a VRT of
    the Point file: identical point and gradient results. A path sampled inside a
    caller's Env with GTIFF_POINT_GEO_IGNORE on gives the same values."""
    T, xc, yc = _grid(60, 2.0)
    z = _surface(xc, yc)
    point = _write(tmp_path / "point.tif", z, T, tags={"AREA_OR_POINT": "Point"})
    area = _write(tmp_path / "area.tif", z, T)
    with rasterio.open(point) as d:
        assert d.tags()["AREA_OR_POINT"] == "Point" and d.transform == T
    vrt = _vrt(tmp_path / "point.vrt", [(point, 0, 0, 60, 60)], 60, 60, T)
    x, y = _pts(200, -2, 122)
    ref = _all(area, x, y)
    _assert_same(ref, _all(point, x, y))
    _assert_same(ref, _all(vrt, x, y))
    with rasterio.Env(GTIFF_POINT_GEO_IGNORE=True):
        with rasterio.open(point) as d:
            assert d.transform != T                # the option is live for the caller's opens
        _assert_same(ref, _all(point, x, y))


def test_corrupted_overviews_are_never_read(tmp_path):
    """Test 22. A file whose internal overviews hold a constant samples as the
    same file without overviews. A dataset opened at an overview level is
    refused."""
    T, xc, yc = _grid(64, 1.0)
    z = _surface(xc, yc)
    plain = _write(tmp_path / "plain.tif", z, T)
    ovr = _write(tmp_path / "ovr.tif", np.full_like(z, -777.0), T)
    with rasterio.open(ovr, "r+") as d:
        d.build_overviews([2, 4], Resampling.average)
    with rasterio.open(ovr, "r+") as d:
        d.write(z[None])                           # full resolution only
    with rasterio.open(ovr, overview_level=0) as d:
        assert (d.read(1) == -777.0).all()
        with pytest.raises(ValueError, match="overview level"):
            sample_points(d, [X0 + 5.5], [Y0 + 5.5], points_crs=UTM)
    x, y = _pts(200, -2, 66)
    _assert_same(_all(plain, x, y), _all(ovr, x, y))


def test_vrt_seam_matches_one_file(tmp_path):
    """Test 23. Two tiles with a 6-pixel overlap under a VRT and the same data as
    one GeoTIFF: points and gradient windows across the seam match exactly."""
    T, xc, yc = _grid(60, 1.0)
    z = _surface(xc, yc)
    one = _write(tmp_path / "one.tif", z, T)
    left = _write(tmp_path / "left.tif", z[:, :33], T)
    Tr = Affine(T.a, 0, T.c + 27 * T.a, 0, T.e, T.f)
    right = _write(tmp_path / "right.tif", z[:, 27:], Tr)
    vrt = _vrt(tmp_path / "m.vrt", [(left, 0, 0, 33, 60), (right, 27, 0, 33, 60)], 60, 60, T)
    rng = np.random.default_rng(4)
    x = T.c + rng.uniform(22, 38, 300)              # every window reaches the seam
    y = T.f + T.e * rng.uniform(5, 55, 300)
    a, b = _all(one, x, y), _all(vrt, x, y)
    _assert_same(a, b)
    assert np.isfinite(a["g_dzdx"]).sum() > 250


# ---------------------------------------------------------------------------
# lattice phase (borrowed from coregistration tests)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("kind", ["north_up", "south_up", "point_tag", "overviews"])
def test_zero_shift_round_trip(tmp_path, kind):
    """sample_points, nearest and linear, at a raster's own pixel centers returns
    the stored array exactly."""
    T, xc, yc = _grid(30, 0.5, south_up=(kind == "south_up"))
    z = _surface(xc, yc)
    tif = _write(tmp_path / f"{kind}.tif", z, T,
                 tags={"AREA_OR_POINT": "Point"} if kind == "point_tag" else None)
    if kind == "overviews":
        with rasterio.open(tif, "r+") as d:
            d.build_overviews([2, 4], Resampling.nearest)
    for m in ("nearest", "linear"):
        v = sample_points(tif, xc.ravel(), yc.ravel(), points_crs=UTM, method=m)["value"]
        assert v.size == 900
        np.testing.assert_array_equal(v, z.ravel(), err_msg=m)


def test_ramps_show_no_half_pixel(tmp_path):
    """On z = x and z = y in CRS units, linear sampling minus the coordinate is 0
    and the gradient is (1, 0) and (0, 1), to 1e-9. A half-pixel registration
    error would show as half a pixel."""
    T, xc, yc = _grid(40, 0.5)
    x, y = _pts(200, 4, 16, seed=7)
    for z, zx, zy, coord in ((xc, 1.0, 0.0, x), (yc, 0.0, 1.0, y)):
        tif = _write(tmp_path / "ramp.tif", z, T)
        v = sample_points(tif, x, y, points_crs=UTM)["value"]
        np.testing.assert_allclose(v - coord, 0.0, atol=1e-9)
        g = sample_gradient(tif, x, y, points_crs=UTM, k=2, frame="grid")
        np.testing.assert_allclose(g["dzdx"], zx, atol=1e-9)
        np.testing.assert_allclose(g["dzdy"], zy, atol=1e-9)
        k = sample_kernel(tif, x, y, points_crs=UTM, shape="ellipse", length=2.2, width=1.3,
                          azimuth=40.0)
        off = k["off_x"] if zx else k["off_y"]
        np.testing.assert_allclose(k["mean"] - off - coord, 0.0, atol=1e-9)


def test_origin_phase(tmp_path):
    """The same surface written on two lattices offset by half a pixel samples to
    the same values at the same points, within twice the bilinear truncation bound
    (h^2 / 8)(max|z_xx| + max|z_yy|)."""
    T1, xc1, yc1 = _grid(80, 1.0)
    T2, xc2, yc2 = _grid(80, 1.0, x0=X0 + 0.5, y0=Y0 + 0.5)
    print("transforms:", tuple(T1)[:6], tuple(T2)[:6])
    a = _write(tmp_path / "a.tif", _surface(xc1, yc1), T1)
    b = _write(tmp_path / "b.tif", _surface(xc2, yc2), T2)
    x, y = _pts(500, 3, 77, seed=8)
    va = sample_points(a, x, y, points_crs=UTM)["value"]
    vb = sample_points(b, x, y, points_crs=UTM)["value"]
    bound = (1.0 / 8) * (3.0 / 23 ** 2 + 3.0 / 31 ** 2)
    assert np.isfinite(va).all() and np.isfinite(vb).all()
    assert np.abs(va - vb).max() <= 2 * bound
    assert np.abs(va - vb).max() > 0.05 * bound       # the two lattices do differ


# ---------------------------------------------------------------------------
# class rasters at points
# ---------------------------------------------------------------------------

def test_class_raster_seven_points(tmp_path):
    """nearest returns the stored value of the containing pixel as float64 and never
    interpolates. Nodata and off-raster both give NaN, a point exactly on the far
    edge included. A uint32 id above 2^31 comes back exact."""
    n = 100
    T = rasterio.transform.from_origin(500000.0, 4100000.0, 10.0, 10.0)
    cls = (10 * (1 + (np.arange(n)[None, :] // 12 + np.arange(n)[:, None] // 12) % 9))
    cls = cls.astype("uint8")
    cls[40:45, 40:45] = 0
    f = _write(tmp_path / "cls.tif", cls, T, crs=UTM, nodata=0, dtype="uint8")
    x0, y0 = 500000.0, 4100000.0
    px = np.array([x0 + 5.0, x0 + 119.9999, x0 + 120.0, x0 + 425.0, x0 - 3.0, x0 + 1000.0,
                   x0 + 999.999])
    py = np.array([y0 - 5.0, y0 - 5.0, y0 - 5.0, y0 - 425.0, y0 - 5.0, y0 - 5.0, y0 - 999.999])
    v = sample_points(f, px, py, points_crs=UTM, method="nearest")["value"]
    assert v.dtype == np.float64
    np.testing.assert_array_equal(v, [cls[0, 0], cls[0, 11], cls[0, 12], np.nan, np.nan, np.nan,
                                      cls[99, 99]])
    assert (cls[0, 11], cls[0, 12]) == (10, 20)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        lin = sample_points(f, [x0 + 120.0], [y0 - 15.0], points_crs=UTM)["value"]
    assert lin[0] == 15.0                          # the default interpolates between classes
    big = _write(tmp_path / "u32.tif", np.full((n, n), 4_000_000_001, dtype="uint32"), T,
                 dtype="uint32")
    assert sample_points(big, px[:1], py[:1], points_crs=UTM,
                         method="nearest")["value"][0] == 4_000_000_001
