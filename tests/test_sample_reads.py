"""Read grouping: how many pixels the samplers read for a point set.

A wrapper around the reader counts every read. Offline and synthetic.
"""

import tracemalloc

import numpy as np
import pytest
import rasterio
import xarray as xr
from rasterio.transform import Affine

from groundcontrol import sample as gs
from groundcontrol.sample import sample_gradient, sample_points

UTM = "EPSG:32611"
X0, Y0 = 560000.0, 4100000.0
N = 3000                                    # raster side, 1 m pixels


@pytest.fixture(scope="module")
def flat(tmp_path_factory):
    """A 3,000 x 3,000 constant raster, tiled and compressed (a few kB on disk)."""
    p = tmp_path_factory.mktemp("reads") / "flat.tif"
    with rasterio.open(p, "w", driver="GTiff", height=N, width=N, count=1, dtype="float32",
                       crs=UTM, transform=Affine(1.0, 0, X0, 0, -1.0, Y0 + N), tiled=True,
                       blockxsize=256, blockysize=256, compress="lzw") as d:
        d.write(np.ones((1, N, N), dtype="float32"))
    return str(p)


def _patterns():
    rng = np.random.default_rng(11)
    scatter = (X0 + rng.uniform(50, N - 50, 500), Y0 + rng.uniform(50, N - 50, 500))
    t = np.linspace(60, N - 60, 550)
    beams = (np.concatenate([X0 + 600 + 90 * b + 0.01 * t for b in range(6)]),
             np.concatenate([Y0 + t for _ in range(6)]))
    d = np.linspace(60, N - 60, 500)
    diagonal = (X0 + d, Y0 + d + 3 * np.sin(d / 40))
    return {"scatter": scatter, "six_beams": beams, "diagonal": diagonal}


class _Counter:
    def __init__(self, monkeypatch):
        self.reads = []
        real = gs._Grid.read

        def read(grid, r0, r1, c0, c1):
            self.reads.append((r1 - r0) * (c1 - c0))
            return real(grid, r0, r1, c0, c1)
        monkeypatch.setattr(gs._Grid, "read", read)


def _needed(x, y, half):
    """Distinct pixels in the union of the per-point windows, clipped to the raster."""
    col = np.floor(x - X0).astype(int)
    row = np.floor(Y0 + N - y).astype(int)
    m = np.zeros((N, N), dtype=bool)
    for r, c in zip(row, col):
        m[max(0, r - half):r + half + 1, max(0, c - half):c + half + 1] = True
    return int(m.sum())


@pytest.mark.parametrize("pattern", ["scatter", "six_beams", "diagonal"])
@pytest.mark.parametrize("block", [4096, 256])
def test_reads_stay_near_what_the_windows_need(flat, monkeypatch, pattern, block):
    """Test 26. For 41 x 41 gradient windows and for bilinear points: no read over
    block^2 pixels, and pixels read at most 4 times the pixels needed plus 4,096
    per point."""
    x, y = _patterns()[pattern]
    for half, run in ((20, lambda: sample_gradient(flat, x, y, points_crs=UTM, k=20,
                                                   frame="grid", block=block)),
                      (2, lambda: sample_points(flat, x, y, points_crs=UTM, block=block))):
        c = _Counter(monkeypatch)
        run()
        read = sum(c.reads)
        need = _needed(x, y, half)
        print(f"{pattern} block {block} window {2 * half + 1}: {len(c.reads)} reads, "
              f"{read} px read, {need} px needed, ratio {read / need:.2f}")
        assert max(c.reads) <= block * block
        assert read <= 4 * need + 4096 * len(x)


def test_numpy_dataarray_is_never_copied_whole():
    """Test 27. A 4,000 x 4,000 float32 array is sampled at scattered points with a
    traced peak under half of its float64 size (64 MB)."""
    n = 4000
    xc = X0 + np.arange(n) + 0.5
    yc = Y0 + n - np.arange(n) - 0.5
    da = xr.DataArray(np.ones((n, n), dtype="float32"), coords={"y": yc, "x": xc},
                      dims=("y", "x")).rio.write_crs(UTM)
    rng = np.random.default_rng(1)
    x, y = X0 + rng.uniform(0, n, 2000), Y0 + rng.uniform(0, n, 2000)
    tracemalloc.start()
    try:
        v = sample_points(da, x, y, points_crs=UTM)["value"]
        g = sample_gradient(da, x[:200], y[:200], points_crs=UTM, k=5, frame="grid")
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert np.isfinite(v).sum() > 1900 and np.isfinite(g["dzdx"]).sum() > 190
    assert peak < n * n * 8 / 2, peak
