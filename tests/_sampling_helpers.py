"""Shared fixtures for the sampler tests: synthetic rasters and independent oracles.

Nothing here calls the package's own local maps (``grid_jacobian``,
``geographic_jacobian``). True east and north come from PROJ's topocentric
conversion and from ``pyproj.Geod``, so a test that compares the sampler with
these numbers can fail when the sampler's map is wrong.
"""

import numpy as np
import pyproj
import rasterio
from rasterio.transform import Affine


def write_tif(path, arr, transform, crs, nodata=None, dtype="float64", **profile):
    arr = np.asarray(arr)
    with rasterio.open(path, "w", driver="GTiff", height=arr.shape[0], width=arr.shape[1],
                       count=1, dtype=dtype, crs=crs, transform=transform, nodata=nodata,
                       **profile) as d:
        d.write(arr.astype(dtype), 1)
    return str(path)


def topocentric(crs, lon0, lat0):
    """A function ``(x, y) in crs -> (E, N)`` meters in the tangent plane at
    ``(lon0, lat0)``, through PROJ's geodetic -> ECEF -> topocentric pipeline on
    the CRS's own ellipsoid. Independent of the package's Jacobians."""
    crs = pyproj.CRS.from_user_input(crs)
    geod = crs.geodetic_crs
    ell = geod.ellipsoid
    a = ell.semi_major_metre
    rf = ell.inverse_flattening
    shape = f"+a={a!r} +rf={rf!r}" if rf else f"+R={a!r}"
    to_geo = pyproj.Transformer.from_crs(crs, geod.to_2d(), always_xy=True)
    topo = pyproj.Transformer.from_pipeline(
        "+proj=pipeline +step +proj=unitconvert +xy_in=deg +xy_out=rad "
        f"+step +proj=cart {shape} "
        f"+step +proj=topocentric +lon_0={lon0!r} +lat_0={lat0!r} {shape}")

    def enu(x, y):
        lon, lat = to_geo.transform(np.asarray(x, float), np.asarray(y, float))
        e, n, _ = topo.transform(lon, lat, np.zeros_like(lon))
        return e, n

    return enu


def grid_about(crs, lon0, lat0, px, py, n_cols, n_rows, west_left=False, south_up=False):
    """Geotransform of an ``n_rows x n_cols`` grid of ``|px| x |py|`` CRS-unit
    pixels whose middle pixel's center is at ``(lon0, lat0)``. Returns
    ``(transform, xc, yc, x_center, y_center)`` with ``xc``, ``yc`` the 2-D pixel
    center coordinates."""
    crs = pyproj.CRS.from_user_input(crs)
    fwd = pyproj.Transformer.from_crs(crs.geodetic_crs.to_2d(), crs, always_xy=True)
    xm, ym = fwd.transform(lon0, lat0)
    a = -abs(px) if west_left else abs(px)
    e = abs(py) if south_up else -abs(py)
    jc, ic = n_cols // 2, n_rows // 2
    c = xm - (jc + 0.5) * a
    f = ym - (ic + 0.5) * e
    T = Affine(a, 0.0, c, 0.0, e, f)
    j, i = np.meshgrid(np.arange(n_cols), np.arange(n_rows))
    xc = c + (j + 0.5) * a
    yc = f + (i + 0.5) * e
    return T, xc, yc, xm, ym


def enu_plane(path, crs, lon0, lat0, px, py, n_cols, n_rows, b, c, z0=1500.0,
              height_unit=1.0, west_left=False, south_up=False, dtype="float64"):
    """Write ``z = (z0 + b E + c N) / height_unit`` with E, N meters in the tangent
    plane at the raster's middle pixel center. ``height_unit`` is meters per stored
    height unit (0.3048006096012192 for US survey feet). Returns
    ``(path, x_center, y_center, plane)``, ``plane(x, y)`` giving the surface in
    meters at any CRS coordinate."""
    T, xc, yc, xm, ym = grid_about(crs, lon0, lat0, px, py, n_cols, n_rows,
                                   west_left=west_left, south_up=south_up)
    enu = topocentric(crs, lon0, lat0)

    def plane(x, y):
        e, n = enu(x, y)
        return z0 + b * e + c * n

    write_tif(path, plane(xc, yc) / height_unit, T, crs, dtype=dtype)
    return str(path), xm, ym, plane


def geod_kernel_corners(crs, x, y, length, width, azimuth):
    """Corners of an ``length x width`` m rectangle centered on ``(x, y)`` (CRS
    units) with its length axis at ``azimuth`` (deg from true north), built with
    ``pyproj.Geod.fwd`` along the half diagonals and returned in the CRS, in ring
    order. No package map is used."""
    crs = pyproj.CRS.from_user_input(crs)
    geod = crs.get_geod()
    to_geo = pyproj.Transformer.from_crs(crs, crs.geodetic_crs.to_2d(), always_xy=True)
    back = pyproj.Transformer.from_crs(crs.geodetic_crs.to_2d(), crs, always_xy=True)
    lon, lat = to_geo.transform(x, y)
    half = 0.5 * np.hypot(length, width)
    t = np.degrees(np.arctan2(width, length))
    out = []
    for d in (t, 180.0 - t, 180.0 + t, -t):              # ring: +u+v, -u+v, -u-v, +u-v
        lo, la, _ = geod.fwd(lon, lat, azimuth + d, half)
        out.append(back.transform(lo, la))
    return np.array(out)


def geod_ellipse_ring(crs, x, y, length, width, azimuth, n=4096):
    """An ``n``-gon of the ellipse with full axes ``length`` (along ``azimuth``) and
    ``width``, built point by point with ``pyproj.Geod.fwd`` from the center."""
    crs = pyproj.CRS.from_user_input(crs)
    geod = crs.get_geod()
    to_geo = pyproj.Transformer.from_crs(crs, crs.geodetic_crs.to_2d(), always_xy=True)
    back = pyproj.Transformer.from_crs(crs.geodetic_crs.to_2d(), crs, always_xy=True)
    lon, lat = to_geo.transform(x, y)
    th = 2 * np.pi * np.arange(n) / n
    s, t = 0.5 * length * np.cos(th), 0.5 * width * np.sin(th)   # along, across (m)
    # ground offset east, north: s * u + t * v with u = (sin az, cos az), v = (cos az, -sin az)
    az = np.radians(azimuth)
    e = s * np.sin(az) + t * np.cos(az)
    nn = s * np.cos(az) - t * np.sin(az)
    dist = np.hypot(e, nn)
    bearing = np.degrees(np.arctan2(e, nn))
    lo, la, _ = geod.fwd(np.full(n, lon), np.full(n, lat), bearing, dist)
    return np.column_stack(back.transform(lo, la))


def ground_pixel(crs, x, y, a, e):
    """Ground length in meters of one pixel step along grid x and along grid y,
    as the geodesic between the two ends of the step centered on the point."""
    crs = pyproj.CRS.from_user_input(crs)
    to_geo = pyproj.Transformer.from_crs(crs, crs.geodetic_crs.to_2d(), always_xy=True)
    geod = crs.get_geod()
    out = []
    for dx, dy in ((a / 2, 0.0), (0.0, e / 2)):
        lo1, la1 = to_geo.transform(x - dx, y - dy)
        lo2, la2 = to_geo.transform(x + dx, y + dy)
        out.append(geod.inv(lo1, la1, lo2, la2)[2])
    return out
