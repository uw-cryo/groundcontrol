"""Write ``tests/data/sample_points_607d9fc.npz``: sample_points values at 607d9fc.

The point modes do not move in version 2 of the sampler. Test 29 compares them
with these frozen values. Run this script once with a checkout of commit 607d9fc
first on ``PYTHONPATH``::

    PYTHONPATH=<checkout of 607d9fc>/src python tests/make_sample_points_607d9fc.py

The rasters and points are rebuilt by :func:`case`, which the test imports, so the
file holds values only.
"""

import os
import sys
import tempfile

import numpy as np
import rasterio
from rasterio.transform import Affine

CRS = "EPSG:32611"
PIXELS = (0.5, 1.0, 3.0, 30.0)
N_RANDOM, N_EDGE = 400, 100


def case(px, directory):
    """Write the raster for pixel size ``px`` into ``directory``; return
    ``(path, x, y)``. A 200 x 200 surface, rough at the pixel scale, with a nodata
    patch. 400 random points and 100 points exactly on pixel edges or corners."""
    n = 200
    x0, y0 = 500000.0 + 0.1 * px, 4100000.0 - 0.3 * px
    j, i = np.meshgrid(np.arange(n), np.arange(n))
    u, v = (j + 0.5) * px, (i + 0.5) * px
    rng = np.random.default_rng(int(px * 10))
    z = (1500 + 0.05 * u - 0.03 * v + 2.0 * np.sin(u / (7 * px)) * np.cos(v / (5 * px))
         + rng.normal(0, 0.3, (n, n)))
    z[90:96, 100:107] = -9999.0
    path = os.path.join(directory, f"points_{px:g}m.tif")
    with rasterio.open(path, "w", driver="GTiff", height=n, width=n, count=1,
                       dtype="float64", crs=CRS, transform=Affine(px, 0, x0, 0, -px, y0),
                       nodata=-9999.0) as d:
        d.write(z, 1)
    xr_ = x0 + rng.uniform(-2, n + 2, N_RANDOM) * px
    yr_ = y0 - rng.uniform(-2, n + 2, N_RANDOM) * px
    je = rng.integers(1, n, N_EDGE)
    ie = rng.integers(1, n, N_EDGE)
    kind = np.arange(N_EDGE) % 3            # 0: x on an edge, 1: y on an edge, 2: a corner
    xe = x0 + np.where(kind != 1, je, je + rng.uniform(0.1, 0.9, N_EDGE)) * px
    ye = y0 - np.where(kind != 0, ie, ie + rng.uniform(0.1, 0.9, N_EDGE)) * px
    return path, np.r_[xr_, xe], np.r_[yr_, ye]


def main():
    from groundcontrol.sample import sample_points

    out = {}
    with tempfile.TemporaryDirectory() as d:
        for px in PIXELS:
            path, x, y = case(px, d)
            for method in ("nearest", "linear"):
                v = sample_points(path, x, y, points_crs=CRS, method=method)["value"]
                out[f"{method}_{px:g}m"] = v
    dst = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data",
                       "sample_points_607d9fc.npz")
    np.savez_compressed(dst, **out)
    print("wrote", dst, "from", sys.modules["groundcontrol.sample"].__file__)


if __name__ == "__main__":
    main()
