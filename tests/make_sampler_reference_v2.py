"""Write ``tests/data/sampler_reference_v2.npz``: reference outputs for consumers.

Consumer repos compare their own sampling against these numbers. The sizes are
examples, not recommendations: rectangles of 10 x 11, 20 x 11 and 40 x 11 m, a
disc of 25 m diameter, and gradient windows of 10, 20 and 40 m, on 0.5, 1, 3 and
30 m pixels. The values were frozen after the sampler passed its tests against
independent oracles. Regenerate with::

    python tests/make_sampler_reference_v2.py

:func:`case` rebuilds the rasters, points and azimuths; the file holds outputs.
"""

import os
import tempfile
import warnings

import numpy as np
import rasterio
from rasterio.transform import Affine

CRS = "EPSG:32611"
PIXELS = (0.5, 1.0, 3.0, 30.0)
KERNELS = (("rect_10x11", "rectangle", 10.0, 11.0), ("rect_20x11", "rectangle", 20.0, 11.0),
           ("rect_40x11", "rectangle", 40.0, 11.0), ("disc_25", "ellipse", 25.0, 25.0))
KERNEL_KEYS = ("mean", "median", "count", "valid_fraction", "off_x", "off_y")
LENGTHS = (10.0, 20.0, 40.0)
GRADIENT_KEYS = ("dzde", "dzdn", "slope_true", "aspect_true", "count", "kx", "ky")


def case(px, directory):
    """Write the raster for pixel size ``px``; return ``(path, x, y, azimuth)``. A
    surface with a plane, curvature and 3 m relief, a nodata patch, 120 x 120
    pixels at 2.5 degrees off the UTM central meridian. 200 points, some near the
    patch and the edges."""
    n = 120
    x0, y0 = 724000.0 + 0.1 * px, 4000000.0 - 0.3 * px
    j, i = np.meshgrid(np.arange(n), np.arange(n))
    u, v = (j + 0.5) * px, (i + 0.5) * px
    z = (1500 + 0.21 * u - 0.13 * v + 3e-4 * (u - 30 * px) ** 2 / px
         + 3.0 * np.sin(u / (9 * px)) * np.cos(v / (7 * px)))
    z[50:56, 60:67] = -9999.0
    path = os.path.join(directory, f"reference_v2_{px:g}m.tif")
    with rasterio.open(path, "w", driver="GTiff", height=n, width=n, count=1,
                       dtype="float64", crs=CRS, transform=Affine(px, 0, x0, 0, -px, y0),
                       nodata=-9999.0) as d:
        d.write(z, 1)
    rng = np.random.default_rng(int(px * 10) + 7)
    x = x0 + rng.uniform(-1, n + 1, 200) * px
    y = y0 - rng.uniform(-1, n + 1, 200) * px
    return path, x, y, rng.uniform(0, 360, 200)


def compute(px, directory):
    from groundcontrol.sample import sample_gradient, sample_kernel, sample_points

    path, x, y, az = case(px, directory)
    out = {"x": x, "y": y, "azimuth": az}
    for m in ("nearest", "linear"):
        out[f"points_{m}"] = sample_points(path, x, y, points_crs=CRS, method=m)["value"]
    for tag, shape, L, W in KERNELS:
        k = sample_kernel(path, x, y, points_crs=CRS, shape=shape, length=L, width=W,
                          azimuth=az if shape == "rectangle" else None,
                          stats=("mean", "median"), min_valid_fraction=0.0)
        for key in KERNEL_KEYS:
            out[f"kernel_{tag}_{key}"] = k[key]
    for L in LENGTHS:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            g = sample_gradient(path, x, y, points_crs=CRS, length=L)
        for key in GRADIENT_KEYS:
            out[f"gradient_{L:g}_{key}"] = g[key]
    return {f"{px:g}m_{key}": v for key, v in out.items()}


def main():
    out = {}
    with tempfile.TemporaryDirectory() as d:
        for px in PIXELS:
            out.update(compute(px, d))
    dst = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data",
                       "sampler_reference_v2.npz")
    np.savez_compressed(dst, **out)
    print("wrote", dst, len(out), "arrays")


if __name__ == "__main__":
    main()
