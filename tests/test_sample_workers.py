"""``workers=`` on the point samplers: the values do not depend on it.

The raster here has a 2 m pixel on a whole-number origin, where the values do not depend on
``block`` either, so runs at different ``block`` are compared bit for bit as well. On a pixel
size that is not exact in binary the last bits of a bilinear value follow the read window.
"""
import logging
import threading

import geopandas as gpd
import numpy as np
import pytest
import rasterio
import rioxarray
from rasterio.transform import from_origin

from groundcontrol import sample as S
from groundcontrol.sample import sample_points, sample_raster

CRS = "EPSG:32610"
N = 1500


@pytest.fixture(scope="module")
def dem(tmp_path_factory):
    """A tiled float32 raster with a void, a nodata value and a few NaN pixels."""
    path = tmp_path_factory.mktemp("workers") / "dem.tif"
    rng = np.random.default_rng(7)
    yy, xx = np.mgrid[0:N, 0:N]
    z = (100.0 + 0.05 * xx - 0.03 * yy + 5.0 * np.sin(xx / 40.0) * np.cos(yy / 55.0)
         + rng.normal(0.0, 0.2, (N, N))).astype("float32")
    z[400:520, 900:1100] = -9999.0
    z[rng.integers(0, N, 300), rng.integers(0, N, 300)] = np.nan
    with rasterio.open(path, "w", driver="GTiff", height=N, width=N, count=1, dtype="float32",
                       crs=CRS, transform=from_origin(500000.0, 5300000.0, 2.0, 2.0),
                       nodata=-9999.0, tiled=True, blockxsize=256, blockysize=256,
                       compress="LZW") as d:
        d.write(z, 1)
    return str(path)


@pytest.fixture(scope="module")
def pts():
    """Scattered points, a dense cluster, points off the raster and non-finite ones."""
    rng = np.random.default_rng(11)
    x = np.concatenate([rng.uniform(499900.0, 503100.0, 40000),
                        rng.normal(501500.0, 30.0, 20000), [np.nan, 501000.0, np.inf]])
    y = np.concatenate([rng.uniform(5296900.0, 5300100.0, 40000),
                        rng.normal(5298500.0, 30.0, 20000), [5298000.0, np.nan, 5298000.0]])
    return x, y


def _sources(dem):
    return {"path": lambda: dem,
            "memory": lambda: rioxarray.open_rasterio(dem).load(),
            "lazy": lambda: rioxarray.open_rasterio(dem)}


@pytest.mark.parametrize("source", ["path", "memory", "lazy"])
@pytest.mark.parametrize("method", ["nearest", "linear"])
def test_values_do_not_depend_on_workers_or_block(dem, pts, source, method):
    x, y = pts
    make = _sources(dem)[source]
    ref = sample_points(make(), x, y, points_crs=CRS, method=method)["value"]
    assert 30000 < np.isfinite(ref).sum() < len(x)          # the comparison is not of NaN
    compared = 0
    for workers, block in ((2, 4096), (5, 4096), (3, 256), (4, 64), (1, 64), (64, 128)):
        got = sample_points(make(), x, y, points_crs=CRS, method=method, block=block,
                            workers=workers)["value"]
        assert np.array_equal(got, ref, equal_nan=True), (workers, block)
        compared += 1
    assert compared == 6


def _record_reads(monkeypatch, workers):
    """Record the file handles each thread reads through, as {thread id: handle ids}.

    The first read of a thread waits until ``workers`` threads have started one. A pool
    hands a second task to a thread that is already done, so without the wait the number
    of threads depends on timing.
    """
    seen, barrier, real = {}, threading.Barrier(workers, timeout=60), S._Grid.read

    def read(self, *a):
        if threading.get_ident() not in seen:
            seen[threading.get_ident()] = set()
            barrier.wait()
        seen[threading.get_ident()].add(id(self._ds))
        return real(self, *a)
    monkeypatch.setattr(S._Grid, "read", read)
    return seen


def test_each_thread_reads_through_its_own_handle(dem, pts, monkeypatch):
    x, y = pts
    seen = _record_reads(monkeypatch, 4)
    sample_points(dem, x, y, points_crs=CRS, block=64, workers=4)
    assert len(seen) == 4 and threading.get_ident() not in seen
    handles = [h for hs in seen.values() for h in hs]
    assert len(handles) == 4 and len(set(handles)) == 4      # one handle per thread, not shared


def test_an_open_dataset_is_read_on_one_thread(dem, pts, monkeypatch, caplog):
    x, y = pts
    ref = sample_points(dem, x, y, points_crs=CRS)["value"]
    threads = set()
    real = S._Grid.read

    def read(self, *a):
        threads.add(threading.get_ident())
        return real(self, *a)
    monkeypatch.setattr(S._Grid, "read", read)
    with rasterio.open(dem) as ds, caplog.at_level(logging.INFO, logger=S.logger.name):
        got = sample_points(ds, x, y, points_crs=CRS, block=64, workers=4)["value"]
        assert not ds.closed
    assert np.array_equal(got, ref, equal_nan=True)
    assert threads == {threading.get_ident()}
    assert "read on one thread" in caplog.text


def test_an_error_in_a_thread_is_raised_and_the_first_handle_is_closed(dem, pts, monkeypatch):
    x, y = pts
    grids = []
    real_init = S._Grid.__init__

    def init(self, r):
        real_init(self, r)
        grids.append(self)
    monkeypatch.setattr(S._Grid, "__init__", init)

    def read(self, *a):
        raise OSError("read failed")
    monkeypatch.setattr(S._Grid, "read", read)
    with pytest.raises(OSError, match="read failed"):
        sample_points(dem, x, y, points_crs=CRS, block=64, workers=3)
    assert len(grids) == 1 and grids[0]._ds is None


@pytest.mark.parametrize("bad", [0, -1, 1.5, "2", True, None])
def test_workers_must_be_a_positive_integer(dem, pts, bad):
    with pytest.raises(ValueError, match="workers must be an integer of 1 or more"):
        sample_points(dem, pts[0][:5], pts[1][:5], points_crs=CRS, workers=bad)
    gdf = gpd.GeoDataFrame(geometry=gpd.points_from_xy(pts[0][:5], pts[1][:5]), crs=CRS)
    with pytest.raises(ValueError, match="workers must be an integer of 1 or more"):
        sample_raster(gdf, dem, workers=bad)


def test_sample_raster_passes_workers_and_radius_mode_ignores_it(dem, pts):
    x, y = pts[0][:3000], pts[1][:3000]
    ok = np.isfinite(x) & np.isfinite(y)
    gdf = gpd.GeoDataFrame({"height": np.zeros(ok.sum())},
                           geometry=gpd.points_from_xy(x[ok], y[ok]), crs=CRS)
    a = sample_raster(gdf, dem, block=64)
    b = sample_raster(gdf, dem, block=64, workers=4)
    assert np.array_equal(a["dem"].to_numpy(), b["dem"].to_numpy(), equal_nan=True)
    ra = sample_raster(gdf.iloc[:200], dem, radius=5.0)
    rb = sample_raster(gdf.iloc[:200], dem, radius=5.0, workers=4)
    for c in ("dem", "dem_nmad", "dem_n", "dem_mean", "dem_valid_fraction"):
        assert np.array_equal(ra[c].to_numpy(), rb[c].to_numpy(), equal_nan=True), c


def test_inside_a_callers_env_the_read_stays_on_one_thread(dem, pts, monkeypatch, caplog):
    x, y = pts
    ref = sample_points(dem, x, y, points_crs=CRS, block=64)["value"]
    threads = set()
    real = S._Grid.read

    def read(self, *a):
        threads.add(threading.get_ident())
        return real(self, *a)
    monkeypatch.setattr(S._Grid, "read", read)
    with rasterio.Env(GDAL_CACHEMAX=64), caplog.at_level(logging.INFO, logger=S.logger.name):
        got = sample_points(dem, x, y, points_crs=CRS, block=64, workers=4)["value"]
    assert np.array_equal(got, ref, equal_nan=True)
    assert threads == {threading.get_ident()} and "rasterio.Env" in caplog.text
    monkeypatch.setattr(S._Grid, "read", real)
    seen = _record_reads(monkeypatch, 4)
    sample_points(dem, x, y, points_crs=CRS, block=64, workers=4)    # outside it: threads again
    assert len(seen) == 4 and threading.get_ident() not in seen


def test_a_thread_handle_that_differs_from_the_first_stops_the_read(dem, pts, tmp_path,
                                                                    monkeypatch):
    """Positions are indexed on the first handle; a thread must not read another grid."""
    other = tmp_path / "other.tif"
    with rasterio.open(dem) as d:
        prof, z = d.profile, d.read(1)
    prof["transform"] = from_origin(500010.0, 5300000.0, 2.0, 2.0)      # 10 m east
    with rasterio.open(other, "w", **prof) as d:
        d.write(z, 1)
    real_open, main = rasterio.open, threading.get_ident()

    def open_(path, *a, **k):
        return real_open(str(other) if threading.get_ident() != main else path, *a, **k)
    monkeypatch.setattr(S.rasterio, "open", open_)
    with pytest.raises(RuntimeError, match="does not match the first open"):
        sample_points(dem, pts[0], pts[1], points_crs=CRS, block=64, workers=3)
