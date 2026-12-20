"""Print the tables of ``docs/sampling.md`` from the sampler on synthetic rasters.

Three tables come from the code on ``PYTHONPATH``::

    python tests/make_sampling_docs_tables.py tables

They are the windows of a 40 m gradient request, the radius-mode median against
the containing pixel ("Radius mode of sample_raster"), and the kernel mean
against bilinear and nearest by pixel size ("Coarse pixels").

The table of changes from version 0.5 compares radius mode of two versions on
the same rasters and points. Save each version's columns, then compare::

    PYTHONPATH=<checkout of v0.5.0>/src python tests/make_sampling_docs_tables.py radius old.npz
    python tests/make_sampling_docs_tables.py radius new.npz
    python tests/make_sampling_docs_tables.py changes old.npz new.npz

The ``radius`` step uses only ``sample_raster(radius=)``, which both versions have.
Every raster, point set and seed is built here, so the numbers repeat exactly.
"""

import os
import sys
import tempfile
import warnings

import numpy as np
import rasterio
from rasterio.transform import Affine

CRS = "EPSG:32611"

#: (pixel m, radius m) of the radius-mode tables
RADIUS_CASES = ((0.5, 3.5), (1.0, 5.0), (3.0, 3.5), (4.0, 3.5), (10.0, 5.0), (30.0, 5.0))

#: (label, CRS, lon, lat, pixel in CRS units) of the 40 m window table
WINDOW_CASES = (
    ("UTM, 1 m pixels", CRS, -117.0, 36.1, 1.0),
    ("UTM, 10 m pixels", CRS, -117.0, 36.1, 10.0),
    ("UTM, 30 m pixels", CRS, -117.0, 36.1, 30.0),
    ("UTM, 90 m pixels", CRS, -117.0, 36.1, 90.0),
    ("EPSG:4326, 1 arc-second, latitude 36.1", "EPSG:4326", 10.0, 36.1, 1 / 3600),
    ("EPSG:4326, 1 arc-second, latitude 70", "EPSG:4326", 10.0, 70.0, 1 / 3600),
    ("EPSG:4326, 3 arc-seconds, latitude 36.1", "EPSG:4326", 10.0, 36.1, 3 / 3600),
)


def nmad(a):
    a = a[np.isfinite(a)]
    return 1.4826 * np.median(np.abs(a - np.median(a)))


def _write(path, z, transform, crs=CRS):
    with rasterio.open(path, "w", driver="GTiff", height=z.shape[0], width=z.shape[1],
                       count=1, dtype="float64", crs=crs, transform=transform) as ds:
        ds.write(z, 1)
    return path


def terrain(u, v, seed=0):
    """Synthetic terrain in meters: 24 sines of wavelength 2 to 400 m with amplitude
    0.02 * wavelength**0.8, random phases and directions."""
    rng = np.random.default_rng(seed)
    z = np.full(np.shape(u), 1500.0)
    for lam in np.geomspace(2.0, 400.0, 24):
        th = rng.uniform(0, np.pi)
        ph = rng.uniform(0, 2 * np.pi)
        z = z + 0.02 * lam ** 0.8 * np.sin(2 * np.pi * (u * np.cos(th) + v * np.sin(th)) / lam
                                           + ph)
    return z


def radius_case(px, R, directory):
    """Write the terrain raster of one radius case; return ``(path, x, y)``: 500
    points in the middle 60 % of the raster."""
    ext = 600.0 if px < 10 else 3000.0
    n = int(ext / px)
    x0, y0 = 500000.0, 4100000.0
    j, i = np.meshgrid(np.arange(n), np.arange(n))
    path = _write(os.path.join(directory, "m.tif"), terrain((j + 0.5) * px, (i + 0.5) * px),
                  Affine(px, 0, x0, 0, -px, y0))
    rng = np.random.default_rng(int(px * 100 + R))
    x = x0 + rng.uniform(0.2, 0.8, 500) * ext
    y = y0 - rng.uniform(0.2, 0.8, 500) * ext
    return path, x, y


def _radius_columns(path, x, y, R):
    import geopandas as gpd

    from groundcontrol.sample import sample_raster
    g = gpd.GeoDataFrame(geometry=gpd.points_from_xy(x, y), crs=CRS)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        return sample_raster(g, path, radius=R)


def windows_table(directory):
    from _sampling_helpers import grid_about, write_tif

    from groundcontrol.sample import sample_gradient
    print("| Raster | `kx`, `ky` | `window_x` x `window_y` |")
    print("|---|---|---|")
    for label, crs, lon, lat, px in WINDOW_CASES:
        T, xc, yc, xm, ym = grid_about(crs, lon, lat, px, px, 41, 41)
        tif = write_tif(os.path.join(directory, "w.tif"), np.ones(xc.shape), T, crs)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            g = sample_gradient(tif, np.array([xm]), np.array([ym]), points_crs=crs,
                                length=40.0)
        print(f"| {label} | {g['kx'][0]}, {g['ky'][0]} | "
              f"{g['window_x'][0]:.1f} x {g['window_y'][0]:.1f} m |")


def radius_median_table(directory):
    from groundcontrol.sample import sample_points
    print("| Pixel | Radius | Median `<name>_n` | Median equals `method=\"nearest\"` |")
    print("|---|---|---|---|")
    for px, R in RADIUS_CASES:
        path, x, y = radius_case(px, R, directory)
        out = _radius_columns(path, x, y, R)
        near = sample_points(path, x, y, points_crs=CRS, method="nearest")["value"]
        med = out["m"].to_numpy()
        print(f"| {px:g} m | {R:g} m | {np.median(out['m_n']):g} | "
              f"{int((med == near).sum())} of 500 |")


#: the coarse-pixel terrain: 24 sines whose pixel and kernel averages are closed forms
_RNG = np.random.default_rng(0)
WAVES = []
for _lam in np.geomspace(2.0, 400.0, 24):
    _th = _RNG.uniform(0, np.pi)
    _ph = _RNG.uniform(0, 2 * np.pi)
    WAVES.append((0.02 * _lam ** 0.8, 2 * np.pi * np.cos(_th) / _lam,
                  2 * np.pi * np.sin(_th) / _lam, _ph))


def _sinc(t):
    return np.sinc(t / np.pi)


def pixel_mean(xc, yc, p):
    """The terrain averaged over a p x p pixel centered at (xc, yc)."""
    z = np.full(np.shape(xc), 1500.0)
    for A, kx, ky, ph in WAVES:
        z = z + A * np.sin(kx * xc + ky * yc + ph) * _sinc(kx * p / 2) * _sinc(ky * p / 2)
    return z


def kernel_mean(x, y, L, W, az):
    """The terrain averaged over an L x W rectangle along azimuth az (degrees from +y)."""
    a = np.radians(az)
    u = (np.sin(a), np.cos(a))
    v = (np.cos(a), -np.sin(a))
    z = np.full(np.shape(x), 1500.0)
    for A, kx, ky, ph in WAVES:
        ku = kx * u[0] + ky * u[1]
        kv = kx * v[0] + ky * v[1]
        z = z + A * np.sin(kx * x + ky * y + ph) * _sinc(ku * L / 2) * _sinc(kv * W / 2)
    return z


def coarse_table(directory):
    from _sampling_helpers import write_tif

    from groundcontrol.sample import sample_kernel, sample_points
    print("| Pixel | `L` | `p / L` | NMAD of the error: kernel mean | bilinear at the point "
          "| nearest |")
    print("|---|---|---|---|---|---|")
    for px in (1.0, 5.0, 10.0, 30.0, 90.0):
        n = int(2400 / px) + 1
        x0, y0 = 0.0, 2400.0
        j, i = np.meshgrid(np.arange(n), np.arange(n))
        z = pixel_mean(x0 + (j + 0.5) * px, y0 - (i + 0.5) * px, px)
        E0, N0 = 500000.0, 4100000.0
        tif = write_tif(os.path.join(directory, "t.tif"), z,
                        Affine(px, 0, E0 + x0, 0, -px, N0 + y0), CRS)
        rng = np.random.default_rng(int(px))
        x = rng.uniform(600, 1800, 500)
        y = rng.uniform(600, 1800, 500)
        az = rng.uniform(0, 360, 500)
        lin = sample_points(tif, E0 + x, N0 + y, points_crs=CRS, method="linear")["value"]
        near = sample_points(tif, E0 + x, N0 + y, points_crs=CRS, method="nearest")["value"]
        for L, W in ((40.0, 11.0), (20.0, 11.0)):
            k = sample_kernel(tif, E0 + x, N0 + y, points_crs=CRS, shape="rectangle", length=L,
                              width=W, azimuth=az, frame="grid")["mean"]
            t = kernel_mean(x, y, L, W, az)
            print(f"| {px:g} m | {L:g} m | {px / L:.3g} | {nmad(k - t):.3f} m | "
                  f"{nmad(lin - t):.3f} m | {nmad(near - t):.3f} m |")


def save_radius(out):
    cols = {}
    with tempfile.TemporaryDirectory() as d:
        for px, R in RADIUS_CASES:
            path, x, y = radius_case(px, R, d)
            cols[f"{px:g}_{R:g}"] = _radius_columns(path, x, y, R)["m"].to_numpy()
    np.savez(out, **cols)


def changes_table(old, new):
    o, n = np.load(old), np.load(new)
    print("| Pixel | Radius | NMAD of the change | Largest change | NaN that became a value |")
    print("|---|---|---|---|---|")
    for px, R in RADIUS_CASES:
        a, b = o[f"{px:g}_{R:g}"], n[f"{px:g}_{R:g}"]
        both = np.isfinite(a) & np.isfinite(b)
        d = b[both] - a[both]
        print(f"| {px:g} m | {R:g} m | {nmad(d):.3f} m | {np.abs(d).max():.3f} m | "
              f"{int((np.isnan(a) & np.isfinite(b)).sum())} of {a.size} |")


def main(argv):
    import groundcontrol
    cmd = argv[1] if len(argv) > 1 else "tables"
    print(f"<!-- groundcontrol from {os.path.dirname(groundcontrol.__file__)} -->")
    if cmd == "tables":
        with tempfile.TemporaryDirectory() as d:
            print("\nFor a 40 m request the windows are:\n")
            windows_table(d)
            print("\nRadius mode on coarse pixels:\n")
            radius_median_table(d)
            print("\nCoarse pixels:\n")
            coarse_table(d)
    elif cmd == "radius" and len(argv) == 3:
        save_radius(argv[2])
    elif cmd == "changes" and len(argv) == 4:
        changes_table(argv[2], argv[3])
    else:
        sys.exit(__doc__)


if __name__ == "__main__":
    main(sys.argv)
