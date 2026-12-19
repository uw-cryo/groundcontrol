"""Point sampling of rasters — memory-safe block-wise windowed reads.

Port of the ``sample_raster`` snapshot in docs/plan.md Appendix A5 with the
Appendix B sampler fixes applied:

- B3: NaN-nodata float rasters are masked correctly (``arr == nodata`` is
  always ``False`` when nodata is NaN); non-finite values are always masked.
- B4: coordinate monotonicity is normalized before xarray ``sel``/``interp``
  (north-up rasters carry a *descending* y — an interpolation footgun); both
  north-up and south-up rasters are supported.
- B11: methods are restricted to {'nearest', 'linear'} with a per-method tile
  halo ({nearest: 0, linear: 2}); anything else raises (cubic/quintic need a
  larger halo and seam testing before they can be offered).

API differences from the snapshot (Increment-1 port contract): the caller's
GeoDataFrame is never mutated — a copy with the new column(s) is returned;
CRS agreement between points and raster is asserted (the plan's
vertical-datum-reconciliation step 3: never silently mis-sample) with a
loudly-logged ``check_crs=False`` escape hatch; the parallel ThreadPool
variant is deferred.

Beyond the snapshot: ``radius=`` neighborhood sampling (median/NMAD/n/mean over all
pixels whose cell centers fall within a radius of each point) for assessed
products with inherent geolocation uncertainty and for pre/post co-registration
comparisons — see :func:`sample_raster`.

Resampling rule (every repo that measures from a DEM): point samples are
native-resolution windowed reads of the source file — never an overview level
or a decimated ``out_shape`` read. Overviews are a half-cell lattice away from
the source and their content depends on how they were built: ``nearest``
(gdaladdo's default) and ``mode`` shift content half an input pixel per level
toward E and S, ``gauss`` the same amounts toward W and N, cumulative with the
pyramid (measured on a 0.5 m DTM: ±0.25 m at x2, ±0.75 m at x4); only
``average`` and ``cubic`` overviews are shift-free, and a file does not say
which it carries. Any geometry-bearing resample of a DEM (co-registration
input, dh map) is ``gdalwarp -r average -ovr NONE`` from full resolution;
``nearest`` only for classified rasters, and then via ``gdalwarp`` at an ODD
integer ratio (shift-free on classes); at an even ratio ``near`` shifts half a
source pixel toward W and N and ``mode`` toward E and S, and ``gdaladdo -r
nearest`` shifts (ratio-1)/2 source pixels at odd ratios too, so never through
overviews either. A planted-shift test goes through the same read path as the
data. Overview or
averaged reads are confined to footprint masks (``aoi``) and display (``plot``);
nothing here reads them.
"""

from __future__ import annotations

import logging
import warnings
from pathlib import Path

import numpy as np
import pyproj
import rasterio
import rioxarray  # noqa: F401  (registers the .rio accessor on xarray objects)
import xarray as xr
from rasterio.windows import Window

from groundcontrol.accuracy import NMAD_CONSTANT, med_nmad
from groundcontrol.crs import (compare_frames, grid_jacobian, grid_signature, horizontal_2d,
                               vertical_kind)

logger = logging.getLogger(__name__)
logger.addHandler(logging.NullHandler())

#: slack on the closed bounds of a footprint or a radius, as a fraction of its size:
#: a pixel center exactly on the boundary is inside where the coordinates resolve the
#: slack (not for a pixel that is small against the coordinate: see docs/sampling.md)
_BOUNDARY_TOL = 1e-9

#: sampling method -> pixel halo added around each tile read (plan B11).
METHOD_HALO = {"nearest": 0, "linear": 2}


def _open_dataarray(r):
    """Normalize input: a path becomes a rioxarray DataArray named after the file."""
    if isinstance(r, (str, Path)):
        da = rioxarray.open_rasterio(r)
        da.name = Path(r).stem
        return da
    if isinstance(r, xr.DataArray):
        return r
    raise TypeError(f"r must be a rioxarray DataArray or a raster path, got {type(r)!r}")


def _squeeze_band(da: xr.DataArray) -> xr.DataArray:
    if "band" in da.dims:
        if da.sizes["band"] != 1:
            raise ValueError(
                f"sample_raster expects a single-band raster; got {da.sizes['band']} bands "
                "(select one, e.g. r.isel(band=0))"
            )
        da = da.isel(band=0, drop=True)
    return da


# the frame-identity helpers live in crs (one definition for every consumer);
# the private names stay importable for existing callers (assess, tests)
_horizontal_2d = horizontal_2d
_grid_signature = grid_signature


def _check_vertical(points_crs, raster_crs, height_kind, allow_vertical_mismatch) -> None:
    """Refuse a DECLARED vertical conflict between the points' heights and the
    raster's (a NAVD88 compound raster against ellipsoidal points is ~25 m at
    a CONUS site and passed silently before v0.3). ``height_kind`` declares
    the points' heights when their CRS is 2D; an undeclared side (the common
    2D DEM header) is logged, never refused — it cannot be checked, only
    trusted."""
    declared = vertical_kind(points_crs)
    if height_kind is not None and declared not in ("undeclared", height_kind):
        raise ValueError(f"height_kind={height_kind!r} contradicts the points' own CRS, which "
                         f"declares {declared} heights ({pyproj.CRS.from_user_input(points_crs).name!r})")
    # a declaring points CRS wins over a (consistent) height_kind so that two gravity
    # verticals still get compared as datums (NAVD88 vs NGVD29), not just as kinds
    pk = declared if declared != "undeclared" else (height_kind or declared)
    rk = vertical_kind(raster_crs)
    if pk == "depth" or rk == "depth":
        raise ValueError(f"depth-type vertical axis (points {pk}, raster {rk}): heights are "
                         "assumed up everywhere downstream")
    if pk == "undeclared" or rk == "undeclared":
        conflict = False
    elif pk != rk:
        conflict = True
    elif declared != "undeclared":
        # both declared the same kind: two gravity verticals can still differ
        conflict = compare_frames(points_crs, raster_crs).vertical_conflict
    else:
        conflict = False
    if conflict:
        msg = (f"points carry {pk} heights ({pyproj.CRS.from_user_input(points_crs).name!r}), "
               f"the raster {rk} heights ({pyproj.CRS.from_user_input(raster_crs).name!r}): "
               "refusing to difference a vertical-datum separation into dz. Transform the "
               "heights first (groundcontrol.crs), or pass allow_vertical_mismatch=True "
               "(expert use, logged).")
        if not allow_vertical_mismatch:
            raise ValueError(msg)
        warnings.warn("sample_raster(allow_vertical_mismatch=True): " + msg, stacklevel=4)
        logger.warning("sample_raster(allow_vertical_mismatch=True): %s", msg)
        return
    if pk == "undeclared" or rk == "undeclared":
        logger.info("sample_raster: vertical datum not checked (points %s, raster %s); the "
                    "heights are assumed to share one", pk, rk)


def _check_crs(points_crs, da: xr.DataArray, check_crs: bool,
               declared_crs=None, height_kind=None, allow_vertical_mismatch=False) -> None:
    """Fail loud on point/raster frame disagreement (never silently
    mis-sample). ``declared_crs``: the frame the caller DECLARED the
    raster to actually be in (--target-crs / --vdatum semantics — the
    header's datum is overridden, the grid is not): points matching the
    declaration are accepted when the declaration addresses the same
    grid as the header (same projection, datum-blind); a different grid
    still refuses. Then the vertical: see :func:`_check_vertical`."""
    raster_crs = da.rio.crs
    if not check_crs:
        msg = (
            "sample_raster(check_crs=False): skipping CRS agreement check "
            f"(points: {points_crs}; raster: {raster_crs}). Results are only valid if the "
            "coordinates genuinely share a frame — expert use only."
        )
        warnings.warn(msg, stacklevel=3)
        logger.warning(msg)
        return
    if points_crs is None or raster_crs is None:
        raise ValueError(
            f"cannot verify CRS agreement: points CRS is {points_crs!r}, raster CRS is "
            f"{raster_crs!r}. Set both (e.g. r.rio.write_crs(...)) or pass check_crs=False "
            "(expert use) to override."
        )
    # horizontal agreement is the canonical comparison's (authority-equivalent encodings
    # such as a WKT1_ESRI .prj of EPSG:6318 are the same frame; PR #35 review, pass 3)
    if not compare_frames(points_crs, raster_crs).horizontal_equal:
        if (declared_crs is not None
                and compare_frames(points_crs, declared_crs).horizontal_equal
                and _grid_signature(declared_crs) == _grid_signature(raster_crs)):
            logger.warning(
                "sampling under the declared frame %r; the raster header "
                "says %r — same grid, datum reinterpretation (the "
                "--target-crs/--vdatum contract), not a transform",
                pyproj.CRS.from_user_input(declared_crs).name,
                pyproj.CRS.from_user_input(raster_crs).name)
            _check_vertical(points_crs, declared_crs, height_kind, allow_vertical_mismatch)
            return
        raise ValueError(
            "points and raster are in different CRSs — refusing to silently mis-sample. "
            f"points: {pyproj.CRS.from_user_input(points_crs).name!r}; "
            f"raster: {pyproj.CRS.from_user_input(raster_crs).name!r}. "
            "Transform the points into the raster's CRS first (see groundcontrol.crs), "
            "or pass check_crs=False (expert use) to override."
        )
    # the declaration overrides the header's vertical too (--vdatum: "the heights ARE NAVD88"),
    # but only a declaration OF THIS RASTER counts: same grid as the header, same horizontal
    # frame as the points (the mismatch branch above checks the same two things)
    if declared_crs is not None and not (
            compare_frames(declared_crs, points_crs).horizontal_equal
            and grid_signature(declared_crs) == grid_signature(raster_crs)):
        raise ValueError(
            f"declared_crs {pyproj.CRS.from_user_input(declared_crs).name!r} does not describe "
            f"this raster ({pyproj.CRS.from_user_input(raster_crs).name!r}) in the points' frame "
            f"({pyproj.CRS.from_user_input(points_crs).name!r}): a declaration must address the "
            "header's grid and the points' horizontal frame")
    _check_vertical(points_crs, declared_crs if declared_crs is not None else raster_crs,
                    height_kind, allow_vertical_mismatch)


def _ascending(arr: np.ndarray, xc: np.ndarray, yc: np.ndarray):
    """Normalize coordinate monotonicity (plan B4): flip to ascending x and y."""
    if yc.size > 1 and yc[0] > yc[-1]:
        yc = yc[::-1]
        arr = arr[::-1, :]
    if xc.size > 1 and xc[0] > xc[-1]:
        xc = xc[::-1]
        arr = arr[:, ::-1]
    return arr, xc, yc


def _mask_nodata(arr: np.ndarray, nodata) -> np.ndarray:
    """Nodata -> NaN, robust to NaN-nodata float rasters (plan B3)."""
    if nodata is not None and not np.isnan(nodata):
        arr[arr == nodata] = np.nan
    arr[~np.isfinite(arr)] = np.nan  # always: NaN nodata, inf, unmasked sentinels
    return arr


def _radius_stats(arr, xc, yc, xq, yq, radius):
    """Per-point neighborhood stats over pixels whose CELL CENTERS fall within
    ``radius`` of the point: (median, nmad, n, mean) arrays. ``xc``/``yc`` ascending;
    ``arr`` already nodata-masked (non-finite pixels are excluded and not counted).
    """
    npt = len(xq)
    med = np.full(npt, np.nan, dtype="float64")
    nmad = np.full(npt, np.nan, dtype="float64")
    cnt = np.zeros(npt, dtype="int64")
    mean = np.full(npt, np.nan, dtype="float64")
    # closed, with the same slack as a footprint's bounds: 0.6 ** 2 is below
    # 0.3 ** 2 + ... of the centers that sit exactly on the circle
    reach = radius * (1.0 + _BOUNDARY_TOL)        # for the bounding rows and columns too
    r2 = reach ** 2
    for k in range(npt):
        x, y = xq[k], yq[k]
        i0 = np.searchsorted(yc, y - reach, side="left")
        i1 = np.searchsorted(yc, y + reach, side="right")
        j0 = np.searchsorted(xc, x - reach, side="left")
        j1 = np.searchsorted(xc, x + reach, side="right")
        if i0 >= i1 or j0 >= j1:
            continue
        dy = yc[i0:i1] - y
        dx = xc[j0:j1] - x
        within = (dx[None, :] ** 2 + dy[:, None] ** 2) <= r2
        v = arr[i0:i1, j0:j1][within]
        v = v[np.isfinite(v)]
        if v.size:
            med[k], nmad[k] = med_nmad(v)  # single source of the 1.4826 constant
            cnt[k] = v.size
            mean[k] = v.mean()
    return med, nmad, cnt, mean



#: max wasted pixels a group read may spend per point before it is split
#: (owner 2026-08-30, Las Vegas 0.5 m VRT: fixed 4096-px blocks read 1.5 GB
#: — 241 windows up to 13 Mpx — to sample 671 scattered points needing ~6 kpx;
#: ~30 s per product)
_PER_POINT_PX = 256 * 256


def _point_windows(rows, cols, idx, halo_r, halo_c, H, W, block):
    """Yield ``(idx, rr0, rr1, cc0, cc1)`` read groups for the point set.

    Recursive spatial split: a group is read in one window when the tight
    bbox (+halo) fits the ``block``-squared memory cap AND wastes at most
    ``_PER_POINT_PX`` pixels per point; otherwise it splits at the midpoint
    of the longer point-span axis (both halves provably non-empty) and
    recurses. Dense clusters still amortize into one read; isolated points
    read a few-pixel window instead of a multi-megapixel tile. A group
    whose points share one pixel (or a lone point with a big radius halo)
    can no longer split and is yielded regardless of the waste cap.
    """
    sr, sc = rows[idx], cols[idx]
    rr0, rr1 = max(0, int(sr.min()) - halo_r), min(H, int(sr.max()) + halo_r + 1)
    cc0, cc1 = max(0, int(sc.min()) - halo_c), min(W, int(sc.max()) + halo_c + 1)
    area = (rr1 - rr0) * (cc1 - cc0)
    rspan, cspan = int(sr.max() - sr.min()), int(sc.max() - sc.min())
    if (area <= block * block and area <= len(idx) * _PER_POINT_PX) \
            or (rspan == 0 and cspan == 0):
        yield idx, rr0, rr1, cc0, cc1
        return
    v = sr if rspan >= cspan else sc
    cut = (int(v.min()) + int(v.max())) // 2  # span > 0: both halves non-empty
    lo = v <= cut
    yield from _point_windows(rows, cols, idx[lo], halo_r, halo_c, H, W, block)
    yield from _point_windows(rows, cols, idx[~lo], halo_r, halo_c, H, W, block)


def _sample_windowed(src_fn: str, xs_pt, ys_pt, method: str, block: int, radius=None):
    """Block-wise windowed sampling from the raster's source file (memory-safe).

    Returns a values array (interpolation mode), or ``(median, nmad, n, mean)``
    arrays when ``radius`` is given (neighborhood mode).
    """
    n_pt = len(xs_pt)
    vals = np.full(n_pt, np.nan, dtype="float64")
    r_med = np.full(n_pt, np.nan, dtype="float64")
    r_nmad = np.full(n_pt, np.nan, dtype="float64")
    r_cnt = np.zeros(n_pt, dtype="int64")
    r_mean = np.full(n_pt, np.nan, dtype="float64")
    with rasterio.open(src_fn) as ds:
        T = ds.transform
        if T.b or T.d:
            raise NotImplementedError("rotated/sheared rasters are not supported")
        nodata = ds.nodata
        H, W = ds.height, ds.width
        if radius is not None:
            # every cell center within radius of a point inside its containing
            # pixel is <= radius + one pixel away from that pixel's center
            halo_c = int(np.ceil(radius / abs(T.a))) + 1
            halo_r = int(np.ceil(radius / abs(T.e))) + 1
        else:
            halo_c = halo_r = METHOD_HALO[method]
        finite = np.isfinite(xs_pt) & np.isfinite(ys_pt)
        rows = np.full(n_pt, -1, dtype="int64")
        cols = np.full(n_pt, -1, dtype="int64")
        # containing-pixel indices; T.e < 0 (north-up) and T.e > 0 (south-up) both work
        cols[finite] = np.floor((xs_pt[finite] - T.c) / T.a).astype("int64")
        rows[finite] = np.floor((ys_pt[finite] - T.f) / T.e).astype("int64")
        inb = finite & (rows >= 0) & (rows < H) & (cols >= 0) & (cols < W)
        if not inb.any():
            return vals if radius is None else (r_med, r_nmad, r_cnt, r_mean)
        for idx, rr0, rr1, cc0, cc1 in _point_windows(
                rows, cols, np.where(inb)[0], halo_r, halo_c, H, W, block):
                win = Window(cc0, rr0, cc1 - cc0, rr1 - rr0)
                arr = ds.read(1, window=win).astype("float64")
                arr = _mask_nodata(arr, nodata)
                if radius is None and method == "nearest":
                    # the containing pixel by the file's own index rule, read from the
                    # window as stored: no nearest-center search, so a point on a pixel
                    # edge gets one pixel whatever else the window holds
                    vals[idx] = arr[rows[idx] - rr0, cols[idx] - cc0]
                    continue
                wt = ds.window_transform(win)
                ny, nx = arr.shape
                xc = wt.c + (np.arange(nx) + 0.5) * wt.a
                yc = wt.f + (np.arange(ny) + 0.5) * wt.e
                arr, xc, yc = _ascending(arr, xc, yc)
                if radius is not None:
                    r_med[idx], r_nmad[idx], r_cnt[idx], r_mean[idx] = _radius_stats(
                        arr, xc, yc, xs_pt[idx], ys_pt[idx], radius)
                    continue
                da = xr.DataArray(arr, coords={"y": yc, "x": xc}, dims=("y", "x"))
                xq = xr.DataArray(xs_pt[idx], dims="z")
                yq = xr.DataArray(ys_pt[idx], dims="z")
                vals[idx] = da.interp(x=xq, y=yq, method=method).values
    return vals if radius is None else (r_med, r_nmad, r_cnt, r_mean)


def _array_geotransform(da: xr.DataArray):
    """``(a, x0, e, y0)`` of an in-memory ``(y, x)`` array: x step per column and x of
    the first column's outer edge, the same for rows. ``None`` for an axis with a
    single pixel, which has no step to read.

    An array that came from a file usually still carries the file's geotransform
    (rioxarray keeps it on ``spatial_ref``); when that describes these center
    coordinates it is used as is, so pixel edges are the file's to the last bit.
    Otherwise (a hand-built array, a slice whose stored geotransform is stale) the
    grid is rebuilt from the first and last centers, which is only good to rounding:
    on a pixel size that is not exactly representable, a point exactly on a pixel
    edge can then fall on either side of it."""
    xv, yv = da.x.values.astype("float64"), da.y.values.astype("float64")
    try:
        T = da.rio.transform(recalc=False)
    except Exception:                       # no rio accessor state to read
        T = None
    if (T is not None and not T.b and not T.d and T.a and T.e and xv.size > 1 and yv.size > 1
            and abs(T.c + 0.5 * T.a - xv[0]) < 1e-6 * abs(T.a)
            and abs(T.c + (xv.size - 0.5) * T.a - xv[-1]) < 1e-6 * abs(T.a)
            and abs(T.f + 0.5 * T.e - yv[0]) < 1e-6 * abs(T.e)
            and abs(T.f + (yv.size - 0.5) * T.e - yv[-1]) < 1e-6 * abs(T.e)):
        return float(T.a), float(T.c), float(T.e), float(T.f)
    a = (xv[-1] - xv[0]) / (xv.size - 1) if xv.size > 1 else None
    e = (yv[-1] - yv[0]) / (yv.size - 1) if yv.size > 1 else None
    return (a, None if a is None else xv[0] - a / 2.0,
            e, None if e is None else yv[0] - e / 2.0)


def _floor_index(q, step, edge0, n):
    """Index of the pixel containing each ``q`` along one axis: ``floor((q - edge0) /
    step)`` with the signed step, the index rule of a geotransform. Returns ``(index,
    inside)``. With no step (a single-pixel axis) every finite coordinate maps to
    pixel 0."""
    q = np.asarray(q, dtype="float64")
    finite = np.isfinite(q)
    idx = np.zeros(q.shape, dtype="int64")
    if step is None:
        return idx, finite
    idx[finite] = np.floor((q[finite] - edge0) / step).astype("int64")
    return idx, finite & (idx >= 0) & (idx < n)


def _nearest_in_memory(da: xr.DataArray, xs_pt, ys_pt):
    """'nearest' for an array with no source file: the same containing-pixel rule as
    the windowed path, so the two agree on pixel edges and outside the raster."""
    a, x0, e, y0 = _array_geotransform(da)
    col, okx = _floor_index(xs_pt, a, x0, da.sizes["x"])
    row, oky = _floor_index(ys_pt, e, y0, da.sizes["y"])
    ok = okx & oky
    out = np.full(len(col), np.nan, dtype="float64")
    out[ok] = da.values[row[ok], col[ok]]
    return out


def _sample_in_memory(da: xr.DataArray, xs_pt, ys_pt, method: str, radius=None):
    """Fallback for computed arrays with no source file (loads via xarray directly)."""
    da = da.transpose("y", "x")             # .values is indexed [row, col] below
    nodata = da.rio.nodata
    if nodata is not None and not np.isnan(nodata):
        da = da.where(da != nodata)
    da = da.where(np.isfinite(da))
    if radius is None and method == "nearest":
        return _nearest_in_memory(da, xs_pt, ys_pt)
    # B4: normalize to ascending coords before sel/interp
    if da.sizes["y"] > 1 and da.y.values[0] > da.y.values[-1]:
        da = da.isel(y=slice(None, None, -1))
    if da.sizes["x"] > 1 and da.x.values[0] > da.x.values[-1]:
        da = da.isel(x=slice(None, None, -1))
    if radius is not None:
        return _radius_stats(da.values.astype("float64"), da.x.values, da.y.values,
                             xs_pt, ys_pt, radius)
    xq = xr.DataArray(np.asarray(xs_pt, dtype="float64"), dims="z")
    yq = xr.DataArray(np.asarray(ys_pt, dtype="float64"), dims="z")
    return da.interp(x=xq, y=yq, method=method).values.astype("float64")


def _check_mode(method, radius) -> None:
    if radius is not None:
        if not (np.isfinite(radius) and radius > 0):
            raise ValueError(f"radius must be a positive number, got {radius!r}")
        if method != "linear":  # non-default method + radius: ambiguous request
            raise ValueError(
                "radius neighborhood sampling is mutually exclusive with interpolation; "
                f"leave method at its default (got method={method!r})"
            )
    elif method not in METHOD_HALO:
        raise ValueError(
            f"unsupported method {method!r}; supported: {sorted(METHOD_HALO)} (plan B11 — "
            "higher-order methods need a larger tile halo and seam validation)"
        )


def _sample_core(da, xs_pt, ys_pt, method, block, radius):
    """The point modes on a checked raster: a values array, or the
    ``(median, nmad, n, mean)`` tuple in radius mode."""
    src_fn = da.encoding.get("source")
    if src_fn:
        return _sample_windowed(src_fn, xs_pt, ys_pt, method, block, radius=radius)
    return _sample_in_memory(da, xs_pt, ys_pt, method, radius=radius)


def _xy_arrays(x, y):
    x = np.atleast_1d(np.asarray(x, dtype="float64"))
    y = np.atleast_1d(np.asarray(y, dtype="float64"))
    if x.ndim != 1 or x.shape != y.shape:
        raise ValueError(f"x and y must be 1-D arrays of one length, got shapes "
                         f"{x.shape} and {y.shape}")
    return x, y


def _open_for_points(r, points_crs, check_crs, declared_crs, height_kind=None,
                     allow_vertical_mismatch=False):
    """Open ``r`` and check the frame of array coordinates against it."""
    if points_crs is None:
        raise ValueError("points_crs is required: the frame of x, y is never assumed "
                         "to be the raster's")
    da = _squeeze_band(_open_dataarray(r))
    if height_kind is not None and height_kind not in ("ellipsoidal", "gravity"):
        raise ValueError(f"height_kind must be 'ellipsoidal' or 'gravity', got {height_kind!r}")
    _check_crs(pyproj.CRS.from_user_input(points_crs), da, check_crs, declared_crs=declared_crs,
               height_kind=height_kind, allow_vertical_mismatch=allow_vertical_mismatch)
    return da


def sample_points(r, x, y, *, points_crs, method: str = "linear", radius=None,
                  block: int = 4096, check_crs: bool = True, declared_crs=None,
                  height_kind: str | None = None, allow_vertical_mismatch: bool = False) -> dict:
    """:func:`sample_raster` for coordinate arrays: no GeoDataFrame in or out.

    The same modes, checks and numbers as :func:`sample_raster` (it is the
    same code), for callers that hold millions of rows as arrays. ``x``,
    ``y`` are 1-D arrays in ``points_crs``, which is REQUIRED and is checked
    against the raster's CRS exactly as a GeoDataFrame's would be: it is
    never assumed to equal the raster's.

    Returns a dict of arrays, one value per point: ``{"value"}`` for
    ``'nearest'`` and ``'linear'``; in radius mode ``"value"`` is the
    neighborhood median, with ``"nmad"``, ``"n"`` and ``"mean"`` beside it.
    """
    _check_mode(method, radius)
    x, y = _xy_arrays(x, y)
    da = _open_for_points(r, points_crs, check_crs, declared_crs, height_kind,
                          allow_vertical_mismatch)
    res = _sample_core(da, x, y, method, block, radius)
    if radius is None:
        return {"value": res}
    med, nmad, cnt, mean = res
    return {"value": med, "nmad": nmad, "n": cnt, "mean": mean}


def sample_raster(gdf, r, col: str = "height", method: str = "linear", diff: bool = False,
                  block: int = 4096, check_crs: bool = True, radius=None,
                  declared_crs=None, height_kind: str | None = None,
                  allow_vertical_mismatch: bool = False):
    """Sample raster ``r`` at the points of ``gdf``; return a copy with new column(s).

    Parameters
    ----------
    gdf : geopandas.GeoDataFrame
        Point geometries **in the raster's CRS** (asserted; see ``check_crs``).
        Never mutated — the sampled values come back on a copy.
    r : xarray.DataArray or str/Path
        Single-band raster opened with rioxarray, or a path to one. When the
        DataArray carries a source file (``r.encoding['source']``), sampling
        is block-wise via windowed rasterio reads (memory-safe for huge
        rasters) — note the *file contents* are sampled, not any in-memory
        modifications; computed arrays without a source use xarray directly.
    col : str
        Column holding point heights, used only when ``diff=True``.
    method : {'nearest', 'linear'}
        Sampling method (plan B11: other methods are rejected). Mutually
        exclusive with ``radius`` — leave at the default when ``radius`` is set.
        ``'linear'`` is bilinear between the four surrounding cell centers at the
        point's own position: NaN when any of the four is nodata, and in the
        outer half-pixel rim of the raster, where there are not four.
        ``'nearest'`` is the value of the pixel that contains the point, by the
        raster's own index rule ``floor((x - x0) / a), floor((y - y0) / e)`` (the
        rule GDAL uses): a point exactly on a pixel edge belongs to the pixel
        east of it, and to the pixel south of it in a north-up raster (north of
        it in a south-up one). The result does not depend on the other points
        in the call or on whether the raster is a file or an in-memory array.
    diff : bool
        Also add ``'<name> minus <col>'`` (raster minus point heights; the
        neighborhood median in radius mode).
    block : int
        Tile size in pixels for the windowed path.
    check_crs : bool
        Require point/raster CRS agreement (default). ``False`` skips the
        check with a loud warning — expert use only.
    height_kind : {'ellipsoidal', 'gravity'}, optional
        What the points' heights are when their CRS does not say (a 2D
        ``gdf.crs``); a 3D or compound ``gdf.crs`` declares it already. Checked
        against the raster's vertical (``declared_crs`` when given, else the
        header): a declared conflict (NAVD88 raster, ellipsoidal points) refuses;
        an undeclared side (the usual 2D DEM header) is logged and trusted.
    allow_vertical_mismatch : bool
        Accept a declared vertical conflict with a loud warning — expert use.
    radius : float, optional
        Neighborhood sampling radius in raster CRS units (meters for projected
        CRSs). Instead of interpolating at the exact point, gather every pixel
        whose CELL CENTER falls within ``radius`` of the point and report
        robust per-point stats: ``<name>`` = neighborhood median,
        ``<name>_nmad`` (via :func:`groundcontrol.accuracy.med_nmad` — the
        single 1.4826 source) and ``<name>_n`` = count of finite pixels used,
        plus ``<name>_mean``, the plain mean of the same pixels (what a height
        that is itself an average over a footprint should be compared with;
        ``diff`` still uses the median).
        Use case: the assessed product can carry inherent geolocation error
        (e.g. a few meters for satellite-derived DEMs), so the pixel at the
        nominal control-point location may not be the actual point; also for
        before/after co-registration comparisons. Fail-honest: if zero cell
        centers fall within ``radius`` the result is NaN with ``n=0`` — choose
        ``radius >= ~0.71 * resolution`` (half the pixel diagonal) to guarantee
        at least one center. Points outside the raster extent are NaN/0 even
        if the radius overlaps the edge (consistent with interpolation mode).

        Choosing a radius (owner guidance + empirical notes, 2026-07): scale
        it to the ASSESSED product's geolocation class — near-zero (prefer
        bilinear) for accurately-georeferenced lidar, ~3-4 m for ~3 m-class
        satellite DSMs, larger for coarse products (e.g. 30 m global DEMs).
        Empirically (0.5 m lidar DTM and 0.5 m satellite DSM, ~150 px per
        neighborhood): the neighborhood median does NOT tighten checkpoint
        NMAD — a *systematic* geolocation offset shifts the whole neighborhood
        with the product, and only co-registration removes it. What radius
        sampling buys instead: outlier/artifact robustness, comparison
        stability before/after co-registration, and the per-point
        ``<name>_nmad`` as a local roughness/quality flag (useful for
        filtering assessment points).

    Returns
    -------
    geopandas.GeoDataFrame
        Copy of ``gdf`` with a column named after the raster (``r.name`` or
        the file stem; ``'sampled'`` when anonymous), NaN where the raster has
        nodata or the point falls outside it. Radius mode adds ``<name>_nmad``,
        ``<name>_n`` and ``<name>_mean`` alongside.
    """
    _check_mode(method, radius)
    da = _squeeze_band(_open_dataarray(r))
    if height_kind is not None and height_kind not in ("ellipsoidal", "gravity"):
        raise ValueError(f"height_kind must be 'ellipsoidal' or 'gravity', got {height_kind!r}")
    _check_crs(gdf.crs, da, check_crs, declared_crs=declared_crs, height_kind=height_kind,
               allow_vertical_mismatch=allow_vertical_mismatch)
    src_fn = da.encoding.get("source")
    name = da.name or (Path(src_fn).stem if src_fn else "sampled")

    out = gdf.copy()
    xs_pt = out.geometry.x.to_numpy(dtype="float64")
    ys_pt = out.geometry.y.to_numpy(dtype="float64")
    res = _sample_core(da, xs_pt, ys_pt, method, block, radius)
    if radius is None:
        vals = res
        out[name] = vals
    else:
        vals, nmad, cnt, mean = res
        out[name] = vals
        out[f"{name}_nmad"] = nmad
        out[f"{name}_n"] = cnt
        out[f"{name}_mean"] = mean
    logger.info("sampled %s at %d points (%s): %d valid", name, len(out),
                f"radius={radius}" if radius is not None else method,
                int(np.isfinite(vals).sum()))
    if diff:
        if col not in out.columns:
            raise ValueError(f"diff=True needs point-height column {col!r} in gdf")
        out[f"{name} minus {col}"] = out[name] - out[col]
    return out


# ---------------------------------------------------------------------------
# footprint statistics and windowed gradients: fixed windows about the
# containing pixel, gathered for many points at once
# ---------------------------------------------------------------------------

#: frames a footprint's azimuth and lengths can be stated in (see sample_footprint)
FOOTPRINT_FRAMES = ("true", "grid")

#: memory a single stack of per-point windows may take before it is split; the
#: footprint code holds about ten arrays of that size at once
_WINDOW_BYTES = 24e6
#: largest per-point window (pixels) a footprint or gradient may ask for
_MAX_WINDOW_PX = 1_000_000


class _Grid:
    """Geotransform and reader of a checked raster, a file or an in-memory array.
    Pixel (row, col) covers x in ``c + col * a``, y in ``f + row * e`` (``e < 0``
    north-up), the geotransform's own index rule; ``read`` returns float64 with
    nodata and non-finite values as NaN."""

    def __init__(self, da: xr.DataArray):
        self.crs = da.rio.crs
        src = da.encoding.get("source")
        self.ds = None
        if src:
            self.ds = rasterio.open(src)
            T = self.ds.transform
            if T.b or T.d:
                self.ds.close()
                raise NotImplementedError("rotated/sheared rasters are not supported")
            self.a, self.c, self.e, self.f = float(T.a), float(T.c), float(T.e), float(T.f)
            self.H, self.W = self.ds.height, self.ds.width
            self.nodata = self.ds.nodata
        else:
            da = da.transpose("y", "x")
            self.a, self.c, self.e, self.f = _array_geotransform(da)
            if self.a is None or self.e is None:
                raise ValueError("a footprint or gradient needs the pixel size, and an in-memory "
                                 "raster with a single row or column does not carry one")
            self.H, self.W = da.sizes["y"], da.sizes["x"]
            self.arr = _mask_nodata(da.values.astype("float64"), da.rio.nodata)

    def read(self, r0, r1, c0, c1):
        if self.ds is None:
            return self.arr[r0:r1, c0:c1]
        arr = self.ds.read(1, window=Window(c0, r0, c1 - c0, r1 - r0)).astype("float64")
        return _mask_nodata(arr, self.nodata)

    def index(self, x, y):
        """Containing-pixel (row, col), the sub-pixel offset of each point from that
        pixel's center in pixels (``[-0.5, 0.5)`` along +col and +row), and the mask
        of finite points inside the raster."""
        fin = np.isfinite(x) & np.isfinite(y)
        u = np.full(x.shape, np.nan)
        v = np.full(x.shape, np.nan)
        u[fin] = (x[fin] - self.c) / self.a
        v[fin] = (y[fin] - self.f) / self.e
        col = np.full(x.shape, -1, dtype="int64")
        row = np.full(x.shape, -1, dtype="int64")
        col[fin] = np.floor(u[fin]).astype("int64")
        row[fin] = np.floor(v[fin]).astype("int64")
        inb = fin & (row >= 0) & (row < self.H) & (col >= 0) & (col < self.W)
        return row, col, u - col - 0.5, v - row - 0.5, inb

    def close(self):
        if self.ds is not None:
            self.ds.close()


def _gather(grid: _Grid, row, col, inb, k: int, block: int):
    """Yield ``(idx, Z)``: for the points ``idx``, the ``(len(idx), 2k+1, 2k+1)``
    stack of windows centered on their containing pixels, rows and columns in
    stored order, NaN for nodata and for pixels beyond the raster's edge."""
    n = 2 * k + 1
    if n * n > _MAX_WINDOW_PX:
        raise ValueError(f"a {n} x {n} pixel window per point is over the {_MAX_WINDOW_PX} "
                         "pixel limit; the footprint or gradient length is too large for "
                         "this raster's pixel size")
    off = np.arange(-k, k + 1)
    step = max(1, int(_WINDOW_BYTES // (8 * n * n)))
    where = np.where(inb)[0]
    if where.size == 0:
        return
    for idx, rr0, rr1, cc0, cc1 in _point_windows(row, col, where, k, k, grid.H, grid.W, block):
        R0, C0 = int(row[idx].min()) - k, int(col[idx].min()) - k       # unclipped origin
        R1, C1 = int(row[idx].max()) + k + 1, int(col[idx].max()) + k + 1
        P = np.full((R1 - R0, C1 - C0), np.nan)
        P[rr0 - R0:rr1 - R0, cc0 - C0:cc1 - C0] = grid.read(rr0, rr1, cc0, cc1)
        for j in range(0, len(idx), step):
            sub = idx[j:j + step]
            ri = (row[sub] - R0)[:, None, None] + off[None, :, None]
            ci = (col[sub] - C0)[:, None, None] + off[None, None, :]
            yield sub, P[ri, ci]


def horn_weights(k: int) -> np.ndarray:
    """Horn's weights on a ``(2k+1, 2k+1)`` window: 2 on the center row and the
    center column, 1 elsewhere, 0 at the center pixel. At ``k = 1`` these are the
    weights of the classic 3 x 3 Horn (1981) slope, the one ``gdaldem`` uses."""
    k = int(k)
    if k < 1:
        raise ValueError(f"k must be at least 1, got {k}")
    c, r = np.meshgrid(np.arange(-k, k + 1), np.arange(-k, k + 1))
    w = np.where((r == 0) | (c == 0), 2.0, 1.0)
    w[k, k] = 0.0
    return w


def window_gradient(Z, pixel_x: float, pixel_y: float, weights=None):
    """Gradient of the weighted least-squares plane through each window.

    ``Z`` is ``(m, 2k+1, 2k+1)`` (or one ``(2k+1, 2k+1)`` window), rows and
    columns in the raster's stored order, NaN where there is no data.
    ``pixel_x`` is the x step per column and ``pixel_y`` the y step per row,
    signed as in a geotransform (``pixel_y < 0`` for a north-up raster).
    ``weights`` default to :func:`horn_weights`.

    Returns ``(dzdx, dzdy, count)``: the plane's slope along +x and +y, in z
    units per unit of ``pixel_x`` / ``pixel_y``, and the number of valid pixels
    in the window (the center included, though its weight is 0).

    The plane ``z0 + gx x + gy y`` is fitted to the valid pixels with the
    weights. On a window with every pixel valid the fit reduces to the Horn
    formula, ``dzdx = sum(w z c) / (sum(w c^2) pixel_x)`` with ``c`` the column
    offset, and is computed that way. Where pixels are missing those two sums
    no longer describe a plane (the missing pixels break the symmetry that
    separates them), so the three plane parameters are solved together: the
    result stays exact on a plane whatever is missing. A window whose valid
    pixels with a nonzero weight do not determine a plane (fewer than three of
    them, or all in one line; the default Horn weights give the center pixel
    weight 0) returns NaN.
    """
    Z = np.asarray(Z, dtype="float64")
    single = Z.ndim == 2
    if single:
        Z = Z[None]
    if Z.ndim != 3 or Z.shape[1] != Z.shape[2] or Z.shape[1] % 2 != 1 or Z.shape[1] < 3:
        raise ValueError(f"windows must be (m, 2k+1, 2k+1) with k >= 1, got shape {Z.shape}")
    k = (Z.shape[1] - 1) // 2
    w = horn_weights(k) if weights is None else np.asarray(weights, dtype="float64")
    if w.shape != Z.shape[1:]:
        raise ValueError(f"weights shape {w.shape} does not match the window {Z.shape[1:]}")
    c, r = np.meshgrid(np.arange(-k, k + 1, dtype="float64"), np.arange(-k, k + 1, dtype="float64"))
    valid = np.isfinite(Z)
    W = np.where(valid, w[None], 0.0)
    Z0 = np.where(valid, Z, 0.0)
    ax = (1, 2)
    s1, sc, sr = W.sum(axis=ax), (W * c).sum(axis=ax), (W * r).sum(axis=ax)
    scc, srr, scr = (W * c * c).sum(axis=ax), (W * r * r).sum(axis=ax), (W * c * r).sum(axis=ax)
    bz, bc, br = (W * Z0).sum(axis=ax), (W * Z0 * c).sum(axis=ax), (W * Z0 * r).sum(axis=ax)
    m = Z.shape[0]
    gc = np.full(m, np.nan)
    gr = np.full(m, np.nan)
    sep = (sc == 0) & (sr == 0) & (scr == 0) & (scc > 0) & (srr > 0)
    with np.errstate(invalid="ignore", divide="ignore"):
        gc[sep] = bc[sep] / (scc[sep] * pixel_x)
        gr[sep] = br[sep] / (srr[sep] * pixel_y)
        # the general case: how far the normal matrix is from singular, 1 for a
        # separable window and 0 for pixels in one line (Hadamard's bound)
        det = (s1 * (scc * srr - scr * scr) - sc * (sc * srr - scr * sr)
               + sr * (sc * scr - scc * sr))
        full = ~sep & (det > 1e-9 * s1 * scc * srr)
    if full.any():
        S = np.empty((int(full.sum()), 3, 3))
        S[:, 0, 0], S[:, 0, 1], S[:, 0, 2] = s1[full], sc[full], sr[full]
        S[:, 1, 0], S[:, 1, 1], S[:, 1, 2] = sc[full], scc[full], scr[full]
        S[:, 2, 0], S[:, 2, 1], S[:, 2, 2] = sr[full], scr[full], srr[full]
        sol = np.linalg.solve(S, np.stack([bz[full], bc[full], br[full]], axis=-1)[..., None])[..., 0]
        gc[full] = sol[:, 1] / pixel_x
        gr[full] = sol[:, 2] / pixel_y
    count = valid.sum(axis=ax).astype("int64")
    if single:
        return gc[0], gr[0], count[0]
    return gc, gr, count


def _slope_aspect(g_east, g_north):
    """Slope (deg) and aspect (deg clockwise from the north of the frame the
    gradient is in, the downslope direction as ``gdaldem aspect`` reports it; NaN
    on flat ground) from a gradient in z units per unit length."""
    slope = np.degrees(np.arctan(np.hypot(g_east, g_north)))
    aspect = np.degrees(np.arctan2(-g_east, -g_north)) % 360.0
    aspect = np.where((g_east == 0) & (g_north == 0), np.nan, aspect)
    return slope, aspect


def _point_jacobian(crs, x, y):
    """The local map from true east/north meters to grid units at each point
    (:func:`groundcontrol.crs.grid_jacobian`, on the ellipsoid), NaN where the
    point is not finite."""
    if crs is None:
        raise ValueError("true-north footprints and gradients need the raster's CRS, and "
                         "this raster declares none; use frame='grid' or true_north=False")
    hcrs = horizontal_2d(crs)
    geod = hcrs.geodetic_crs
    if geod is None or geod.prime_meridian.longitude != 0:
        raise NotImplementedError(
            f"true-north footprints and gradients need a Greenwich-based projected CRS, got "
            f"{hcrs.name!r}; use frame='grid' or true_north=False")
    A = np.full(x.shape + (2, 2), np.nan)
    ok = np.isfinite(x) & np.isfinite(y)
    if ok.any():
        lon, lat = pyproj.Transformer.from_crs(hcrs, geod.to_2d(), always_xy=True).transform(
            x[ok], y[ok])
        A[ok] = grid_jacobian(hcrs, lon, lat)
    return A


def _mat2_inverse(A):
    det = A[..., 0, 0] * A[..., 1, 1] - A[..., 0, 1] * A[..., 1, 0]
    out = np.empty_like(A)
    out[..., 0, 0], out[..., 1, 1] = A[..., 1, 1] / det, A[..., 0, 0] / det
    out[..., 0, 1], out[..., 1, 0] = -A[..., 0, 1] / det, -A[..., 1, 0] / det
    return out


def _gradient_k(grid: _Grid, length, k) -> int:
    if (length is None) == (k is None):
        raise ValueError("give exactly one of length (in raster CRS units) and k (pixels)")
    if k is not None:
        if int(k) != k or k < 1:
            raise ValueError(f"k must be a whole number of pixels, at least 1, got {k!r}")
        return int(k)
    if not (np.isfinite(length) and length > 0):
        raise ValueError(f"length must be a positive number, got {length!r}")
    pix = max(abs(grid.a), abs(grid.e))
    return max(1, int(round(length / pix / 2.0)))


def sample_gradient(r, x, y, *, points_crs, length=None, k=None, true_north: bool = True,
                    block: int = 4096, check_crs: bool = True, declared_crs=None) -> dict:
    """Terrain gradient, slope and aspect at each point, over a window of a stated size.

    For each point the gradient is that of the plane fitted, with Horn's
    weights, to the ``(2k+1) x (2k+1)`` pixel window centered on the pixel that
    CONTAINS the point (:func:`window_gradient`; the fitted plane has one
    gradient, so the point's position inside its pixel does not enter). Give
    the window as ``k`` pixels, or as ``length`` in raster CRS units, the
    distance the window should span: ``k = max(1, round(length / pixel / 2))``
    with the larger of the two pixel sides and Python's rounding. ``k = 1`` is
    the classic 3 x 3 Horn slope. Native resolution only: nothing is resampled.

    Nodata, and pixels beyond the raster's edge, are left out of the fit, and
    ``count`` says how many pixels were used; a caller that wants only full
    windows keeps ``count == (2k+1)**2``. A point outside the raster gets NaN
    and ``count`` 0.

    Returns a dict of arrays, one value per point:

    - ``dzdx``, ``dzdy``: the gradient along the grid's +x and +y, z units per
      CRS unit.
    - ``slope_grid``, ``aspect_grid``: slope (deg) and aspect (deg clockwise
      from GRID north) from that gradient. The aspect is the direction the
      slope faces, downhill, as ``gdaldem aspect`` reports it; NaN on flat
      ground. Meaningful when z and the grid share a unit.
    - ``dzde``, ``dzdn``, ``slope_true``, ``aspect_true`` (with
      ``true_north=True``, the default): the same on the ground, per meter
      east and north, the aspect from TRUE north, through
      :func:`groundcontrol.crs.grid_to_enu_gradient`. On a grid with a scale
      factor or a meridian convergence these differ from the grid values: the
      aspects by the convergence, the slopes by the scale factor. Needs a
      projected CRS; ``true_north=False`` skips them.
    - ``count`` and ``k``.

    ``x``, ``y`` are 1-D arrays in ``points_crs`` (required, checked against
    the raster's CRS as in :func:`sample_points`).
    """
    x, y = _xy_arrays(x, y)
    da = _open_for_points(r, points_crs, check_crs, declared_crs)
    grid = _Grid(da)
    try:
        k = _gradient_k(grid, length, k)
        row, col, _, _, inb = grid.index(x, y)
        gx = np.full(x.shape, np.nan)
        gy = np.full(x.shape, np.nan)
        count = np.zeros(x.shape, dtype="int64")
        for idx, Z in _gather(grid, row, col, inb, k, block):
            gx[idx], gy[idx], count[idx] = window_gradient(Z, grid.a, grid.e)
    finally:
        grid.close()
    out = {"dzdx": gx, "dzdy": gy}
    out["slope_grid"], out["aspect_grid"] = _slope_aspect(gx, gy)
    if true_north:
        ge = np.full(x.shape, np.nan)
        gn = np.full(x.shape, np.nan)
        if inb.any():
            A = _point_jacobian(grid.crs, x[inb], y[inb])
            # a gradient maps with the transpose of the vector map (as
            # crs.grid_to_enu_gradient does): dz/d(east, north) = A^T (dz/dx, dz/dy)
            ge[inb] = A[:, 0, 0] * gx[inb] + A[:, 1, 0] * gy[inb]
            gn[inb] = A[:, 0, 1] * gx[inb] + A[:, 1, 1] * gy[inb]
        out["dzde"], out["dzdn"] = ge, gn
        out["slope_true"], out["aspect_true"] = _slope_aspect(ge, gn)
    out["count"] = count
    out["k"] = k
    return out


def _per_point(v, n, name):
    v = np.asarray(v, dtype="float64")
    if v.ndim == 0:
        return np.full(n, float(v))
    if v.shape != (n,):
        raise ValueError(f"{name} must be a number or one value per point ({n}), got shape {v.shape}")
    return v


def sample_footprint(r, x, y, *, points_crs, length=None, width=None, azimuth=None, radius=None,
                     frame: str = "true", gradient=None, block: int = 4096,
                     check_crs: bool = True, declared_crs=None) -> dict:
    """Statistics of the raster over a footprint about each point: a rectangle
    with a stated long-axis direction, or a circle.

    The footprint is centered on the point's own position, not on its pixel.
    A pixel belongs to it when its CENTER lies inside or on the boundary (the
    bounds carry a slack of 1e-9 of the footprint's size; a center exactly on
    the boundary is in where the coordinates resolve that slack, see
    docs/sampling.md); each such pixel counts once (no weighting by covered
    area). Native resolution
    only: nothing is resampled.

    - Rectangle: ``length`` along ``azimuth`` (degrees clockwise from north)
      and ``width`` across it, each a number or one value per point.
    - Circle: ``radius``, a number or one value per point.

    ``frame`` says what the lengths and the azimuth refer to, and is returned
    with the result:

    - ``'true'`` (default): lengths are meters on the ground and the azimuth is
      from TRUE north. Each pixel-center offset is mapped to true east and
      north with the grid's local map at the point
      (:func:`groundcontrol.crs.grid_jacobian`, on the ellipsoid), which
      accounts for the scale factor, the meridian convergence and a
      non-conformal grid in one step. Needs a projected CRS.
    - ``'grid'``: lengths are in raster CRS units and the azimuth is from GRID
      north; no map is applied. A circle in this frame selects the same pixels
      as ``sample_raster(radius=...)``, except centers that lie on the circle
      to within the rounding of the coordinates.

    Nodata pixels are left out. A footprint that crosses the raster's edge is
    clipped to the raster, and ``fraction`` says so. A point outside the
    raster, or a footprint that holds no valid pixel center, gets NaN and
    ``n`` 0.

    Returns a dict, arrays of one value per point unless noted:

    - ``mean``, ``median``, ``nmad``: over the valid pixels in the footprint.
    - ``n``: valid pixels in the footprint. ``n_nominal``: pixel centers in
      the footprint, valid or not, beyond the raster's edge included.
      ``fraction = n / n_nominal``.
    - ``off_x``, ``off_y``: where the centroid of the valid pixel centers sits
      relative to the point, along grid +x and +y in CRS units. The mean is
      the surface's average over those pixel centers, so on sloping ground it
      belongs to that centroid, not to the point: the difference is the
      gradient times this offset.
    - ``mean_recentered`` (only with ``gradient=(dzdx, dzdy)``, the grid
      gradient per point as :func:`sample_gradient` returns it):
      ``mean - dzdx * off_x - dzdy * off_y``, the mean moved to the point along
      a plane with that gradient. Exact when the surface is that plane. It is
      never applied to ``mean`` itself.
    - ``frame`` (str) and ``k`` (int, the half-width in pixels of the window
      read per point).

    ``x``, ``y`` are 1-D arrays in ``points_crs`` (required, checked against
    the raster's CRS as in :func:`sample_points`). No default length, width,
    azimuth or radius exists: they describe the measurement being compared,
    which is the caller's knowledge.
    """
    if frame not in FOOTPRINT_FRAMES:
        raise ValueError(f"frame must be one of {FOOTPRINT_FRAMES}, got {frame!r}")
    x, y = _xy_arrays(x, y)
    npt = x.size
    rect = (length is not None, width is not None, azimuth is not None)
    if radius is not None:
        if any(rect):
            raise ValueError("give a circle (radius) or a rectangle (length, width, azimuth), "
                             "not both")
        rad = _per_point(radius, npt, "radius")
        if not (np.isfinite(rad).all() and (rad > 0).all()):
            raise ValueError("radius must be positive and finite")
        reach = rad
    elif all(rect):
        L, Wd = _per_point(length, npt, "length"), _per_point(width, npt, "width")
        az = np.radians(_per_point(azimuth, npt, "azimuth"))
        if not np.isfinite(az).all():
            raise ValueError("azimuth must be finite")
        if not (np.isfinite(L).all() and np.isfinite(Wd).all() and (L > 0).all() and (Wd > 0).all()):
            raise ValueError("length and width must be positive and finite")
        reach = np.hypot(L / 2.0, Wd / 2.0)
    else:
        raise ValueError("a rectangle needs length, width and azimuth; a circle needs radius")
    if gradient is not None:
        gx, gy = (_per_point(g, npt, "gradient") for g in gradient)

    da = _open_for_points(r, points_crs, check_crs, declared_crs)
    grid = _Grid(da)
    out = {key: np.full(npt, np.nan) for key in ("mean", "median", "nmad", "fraction",
                                                 "off_x", "off_y")}
    n_valid = np.zeros(npt, dtype="int64")
    n_nominal = np.zeros(npt, dtype="int64")
    try:
        row, col, px, py, inb = grid.index(x, y)
        k = 1
        Ainv = None
        if inb.any():
            scale = 1.0
            if frame == "true":
                A = _point_jacobian(grid.crs, x[inb], y[inb])
                scale = float(np.linalg.norm(A, 2, axis=(-2, -1)).max())   # grid units per meter
                Ainv = np.full((npt, 2, 2), np.nan)
                Ainv[inb] = _mat2_inverse(A)
            k = int(np.ceil(float(reach[inb].max()) * scale / min(abs(grid.a), abs(grid.e)))) + 1
        off = np.arange(-k, k + 1, dtype="float64")
        for idx, Z in _gather(grid, row, col, inb, k, block):
            # offsets of the pixel centers from the POINT, along grid +x and +y
            X = np.broadcast_to((off[None, None, :] - px[idx, None, None]) * grid.a, Z.shape)
            Y = np.broadcast_to((off[None, :, None] - py[idx, None, None]) * grid.e, Z.shape)
            if frame == "true":
                Ai = Ainv[idx]
                E = Ai[:, 0, 0, None, None] * X + Ai[:, 0, 1, None, None] * Y
                N = Ai[:, 1, 0, None, None] * X + Ai[:, 1, 1, None, None] * Y
            else:
                E, N = X, Y
            if radius is not None:
                inside = E * E + N * N <= ((rad[idx] * (1.0 + _BOUNDARY_TOL)) ** 2)[:, None, None]
            else:
                s, c = np.sin(az[idx])[:, None, None], np.cos(az[idx])[:, None, None]
                along, across = E * s + N * c, E * c - N * s
                # closed bounds, with a slack of 1e-9 of the footprint's size: sin and
                # cos of 90 degrees are not exactly 1 and 0, and without it a rectangle
                # turned a quarter turn would drop boundary pixels its twin keeps
                tol = (_BOUNDARY_TOL * reach[idx])[:, None, None]
                inside = ((np.abs(along) <= (L[idx] / 2.0)[:, None, None] + tol)
                          & (np.abs(across) <= (Wd[idx] / 2.0)[:, None, None] + tol))
            valid = inside & np.isfinite(Z)
            nv = valid.sum(axis=(1, 2))
            n_valid[idx], n_nominal[idx] = nv, inside.sum(axis=(1, 2))
            with np.errstate(invalid="ignore", divide="ignore"):
                out["mean"][idx] = np.where(valid, Z, 0.0).sum(axis=(1, 2)) / nv
                out["off_x"][idx] = np.where(valid, X, 0.0).sum(axis=(1, 2)) / nv
                out["off_y"][idx] = np.where(valid, Y, 0.0).sum(axis=(1, 2)) / nv
            V = np.where(valid, Z, np.nan).reshape(len(idx), -1)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)      # all-NaN rows stay NaN
                med = np.nanmedian(V, axis=1)
                out["median"][idx] = med
                out["nmad"][idx] = NMAD_CONSTANT * np.nanmedian(np.abs(V - med[:, None]), axis=1)
    finally:
        grid.close()
    with np.errstate(invalid="ignore", divide="ignore"):
        out["fraction"] = np.where(n_nominal > 0, n_valid / np.maximum(n_nominal, 1), np.nan)
    out["n"], out["n_nominal"] = n_valid, n_nominal
    if gradient is not None:
        out["mean_recentered"] = out["mean"] - gx * out["off_x"] - gy * out["off_y"]
    out["frame"] = frame
    out["k"] = k
    return out
