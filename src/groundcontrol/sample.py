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
loudly-logged ``check_crs=False`` escape hatch. ``workers=`` reads the point
modes on a thread pool; the neighborhood samplers read on one thread.

Beyond the snapshot: :func:`sample_kernel` returns area-weighted statistics over
a rectangle or an ellipse of stated ground size around each point, and the
``radius=`` mode of :func:`sample_raster` is a disc of it. :func:`sample_gradient`
returns the terrain gradient over a window of stated ground size. One reader
serves paths, open datasets and DataArrays. docs/sampling.md states every
definition.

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

import copy
import logging
import numbers
import os
import warnings
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import pyproj
import rasterio
import rioxarray  # noqa: F401  (registers the .rio accessor on xarray objects)
import xarray as xr
from rasterio.enums import MaskFlags
from rasterio.vrt import WarpedVRT
from rasterio.windows import Window
from rasterio.windows import transform as window_transform
from scipy.interpolate import RegularGridInterpolator

from groundcontrol.accuracy import NMAD_CONSTANT
from groundcontrol.crs import (compare_frames, geographic_jacobian, grid_jacobian, grid_signature,
                               horizontal_2d, vertical_kind)

logger = logging.getLogger(__name__)
logger.addHandler(logging.NullHandler())

#: sampling method -> pixel halo added around each tile read (plan B11).
METHOD_HALO = {"nearest": 0, "linear": 2}


#: GDAL configuration of the sampler's own opens of a path. Sidecar (PAM) files are
#: read whatever the caller's setting, and a pixel-is-point GeoTIFF keeps GDAL's
#: half-pixel origin correction. Nothing else is set.
_PATH_ENV = {"GDAL_PAM_ENABLED": "YES", "GTIFF_POINT_GEO_IGNORE": False}

#: what a caller can do when a DataArray cannot be read without changing its values
_REMEDIES = "pass the file path, or call .compute() or .load() first"


def _in_memory(da: xr.DataArray) -> bool:
    """Whether the values of ``da`` are held in memory, by xarray's private
    ``Variable._in_memory`` flag. An array without the flag is treated as lazy."""
    return bool(getattr(da.variable, "_in_memory", False))


#: xarray's wrappers around a lazily read backend array that change no value
_PASS_THROUGH = ("MemoryCachedArray", "CopyOnWriteArray", "ImplicitToExplicitIndexingAdapter")


def _whole_axis(k, n) -> bool:
    return isinstance(k, slice) and k.indices(n) == (0, n, 1)


def _backend_problem(d, src: str):
    """Why the xarray lazy array ``d`` is not rioxarray's own read of every pixel of
    ``src``, or ``None`` when it is. The read may select band index 0; any other
    indexing, a warped read or another file is a problem."""
    while type(d).__name__ in _PASS_THROUGH:
        d = d.array
    if type(d).__name__ != "LazilyIndexedArray":
        return "its values are not a plain lazy read of a file"
    w = d.array
    if type(w).__name__ != "RasterioArrayWrapper" or getattr(w, "vrt_params", None) is not None:
        return "its values are not rioxarray's plain read of a file"
    key = getattr(d.key, "tuple", None)
    shape = w.shape
    if (key is None or len(key) != 3 or len(shape) != 3
            or not (_whole_axis(key[0], shape[0]) or (isinstance(key[0], (int, np.integer))
                                                      and key[0] == 0))
            or not _whole_axis(key[1], shape[1]) or not _whole_axis(key[2], shape[2])):
        return "it was indexed after the file was opened"
    args = getattr(getattr(w, "manager", None), "_args", None)
    if not args or str(args[0]) != str(src):
        return "its values are read from another file"
    return None


def _band_getitem(layer, base: str, name: str) -> bool:
    """Whether the dask graph layer ``name`` only selects band index 0 of each block
    of the layer ``base``."""
    try:
        for key in layer:
            task = layer[key]
            ref, index = task.args
            if (getattr(task.func, "__name__", None) != "getitem" or key[0] != name
                    or ref.key != (base, 0) + tuple(key[1:])
                    or index != (0, slice(None), slice(None))):
                return False
    except (AttributeError, TypeError, ValueError):
        return False
    return len(layer) > 0


#: dask layer names of the two openers whose untouched arrays are read from their file
_OPENER_PREFIXES = ("open_rasterio-", "open_dataset-")


def _opener_problem(da: xr.DataArray, src: str):
    """Why the lazy ``da`` is not provably the array ``rioxarray.open_rasterio``
    returned for ``src``, or ``None`` when it is.

    Without dask the array's backend must be rioxarray's read of the whole file,
    with at most band index 0 selected. With dask the graph must be the opener's
    own: its two layers ``original-open_rasterio-...`` and ``open_rasterio-...``
    (``open_dataset-`` when the array came from ``xr.open_dataset(engine="rasterio")``),
    and at most one more layer that only selects band index 0 of each block. The
    backend in the original layer is then held to the same rule. Renaming the
    array and editing its attributes keep the backend. Any computation, a shift,
    a roll, a reversed or reassigned index, a rechunk or a persist does not, and
    then the file is not known to hold the array's values. These are private
    structures of xarray, rioxarray and dask; when they change, lazy arrays are
    refused rather than guessed at."""
    data = da.variable._data
    if not type(data).__module__.startswith("dask"):
        return _backend_problem(data, src)
    try:
        graph = data.__dask_graph__()
        layers = dict(graph.layers)
        name = data.name
        base, extra = name, None
        if not name.startswith(_OPENER_PREFIXES):
            deps = graph.dependencies.get(name, set())
            if len(deps) != 1:
                return "its dask graph is not the opener's own"
            base, extra = next(iter(deps)), name
        if (not base.startswith(_OPENER_PREFIXES)
                or set(layers) != {base, "original-" + base} | ({extra} if extra else set())
                or (extra and not _band_getitem(layers[extra], base, extra))):
            return "its dask graph is not the opener's own"
        orig = layers["original-" + base]
        backend = orig["original-" + base]
    except (AttributeError, KeyError, TypeError):
        return "its dask graph is not the opener's own"
    return _backend_problem(backend, src)


def _is_remote(path: str) -> bool:
    return path.startswith("/vsi") or "://" in path


def _scaled(scales, offsets) -> bool:
    return any(float(v) != 1.0 for v in scales) or any(float(v) != 0.0 for v in offsets)


def _refuse_file_scale(ds) -> None:
    """A file band with a scale or an offset stores raw values, not heights. The
    sampler reads files without rescaling, so it refuses them."""
    if _scaled(ds.scales, ds.offsets):
        raise ValueError(
            f"band 1 of {ds.name!r} has scale {list(ds.scales)} and offset {list(ds.offsets)}: "
            "the file stores raw values, not heights, and the sampler reads files without "
            "rescaling. Pass the decoded heights instead, "
            "rioxarray.open_rasterio(path, mask_and_scale=True).load(), or write the heights "
            "to a raster without a scale and an offset.")


def _refuse_array_scale(da: xr.DataArray, name: str) -> None:
    """An in-memory array with ``scale_factor`` or ``add_offset`` in its attributes
    holds raw values: xarray and rioxarray keep them there only when they did not
    decode. A decoded array keeps them in ``encoding``, and its values are heights."""
    scale, offset = da.attrs.get("scale_factor", 1.0), da.attrs.get("add_offset", 0.0)
    if _scaled([scale], [offset]):
        raise ValueError(
            f"the DataArray {name!r} has scale_factor {scale} and add_offset {offset} in its "
            "attributes, so it holds raw stored values, not heights. Decode it first: open the "
            "file with rioxarray.open_rasterio(path, mask_and_scale=True), or compute "
            "da * scale_factor + add_offset and remove the two attributes.")


class _Grid:
    """One reader for every sampler: a path, an open rasterio dataset or an
    xarray DataArray.

    Pixel (row, col) covers x in ``c + col * a`` and y in ``f + row * e`` (``e <
    0`` north-up), the geotransform's own index rule. :meth:`read` returns float64
    with every invalid pixel as NaN: the nodata value, non-finite values, pixels
    under the file's per-dataset mask band, and a DataArray's own nodata.

    - A path is opened here, inside :data:`_PATH_ENV`, and closed by :meth:`close`.
    - An open dataset is used as the caller opened it and is never closed here.
    - A DataArray whose values are in memory is read by window slices, with its
      own coordinates, CRS and nodata. No whole-array copy is made. Its x and y
      coordinates must each be evenly spaced, with at least two of them.
    - A lazy DataArray is read from its source file only when it is provably
      the array ``rioxarray.open_rasterio`` returned for that file
      (:func:`_opener_problem`), the file has one band, and the array holds the
      file's pixel centers to 1e-6 of a pixel and the file's CRS. Anything else
      raises ``ValueError``.
    """

    def __init__(self, r):
        self._ds = None
        self._own = False
        self._env = None
        self._path = None
        self._caller_env = False
        self._arr = None
        self._xc = self._yc = None
        self.extra_nodata = []
        self.mask_band = False
        try:
            if isinstance(r, (str, Path)):
                self.name = Path(r).stem
                self._set_dataset(self._open_path(str(r)))
            elif isinstance(r, WarpedVRT):
                raise ValueError("a WarpedVRT resamples the source; sample the source raster "
                                 "itself, warped beforehand with an exact transform if needed")
            elif isinstance(r, rasterio.io.DatasetReaderBase):
                self.name = Path(str(r.name)).stem
                self._set_dataset(r)
            elif isinstance(r, xr.DataArray):
                self._set_dataarray(r)
            else:
                raise TypeError(f"r must be a raster path, an open rasterio dataset or an xarray "
                                f"DataArray, got {type(r)!r}")
        except BaseException:
            self.close()
            raise

    def _open_path(self, path: str):
        if not _is_remote(path) and os.path.exists(path + ".aux.xml"):
            logger.info("sidecar %s present; its georeferencing and nodata are read",
                        os.path.basename(path + ".aux.xml"))
        # rasterio keeps an Env's options per thread (process-wide only from the main
        # thread), so a caller's Env cannot be relied on to reach other threads
        self._caller_env = rasterio.env.hasenv()
        self._env = rasterio.Env(**_PATH_ENV)
        self._env.__enter__()
        ds = rasterio.open(path)
        self._own = True
        self._path = path
        return ds

    def _set_dataset(self, ds):
        if ds.closed:
            raise ValueError(f"the rasterio dataset {ds.name!r} is closed")
        if "overview_level" in (getattr(ds, "options", None) or {}):
            raise ValueError(f"{ds.name!r} is open at an overview level; the sampler reads "
                             "native resolution only: open it without overview_level")
        self._ds = ds
        if ds.count != 1:
            raise ValueError(f"the sampler expects a single-band raster; got {ds.count} bands in "
                             f"{ds.name!r}")
        T = ds.transform
        if T.b or T.d:
            raise NotImplementedError("rotated/sheared rasters are not supported")
        _refuse_file_scale(ds)
        self.a, self.c, self.e, self.f = float(T.a), float(T.c), float(T.e), float(T.f)
        self.H, self.W = ds.height, ds.width
        self.crs = ds.crs if ds.crs else None
        self.nodata = ds.nodata
        flags = ds.mask_flag_enums[0]
        # A float nodata value is matched by GDAL's own mask as well as by equality: GDAL
        # matches within a tolerance, which catches a float32 file tagged with the short
        # decimal form -3.40282e+38 whose voids hold -FLT_MAX. Integer nodata is exact.
        self.mask_band = MaskFlags.per_dataset in flags or (
            MaskFlags.nodata in flags and np.dtype(ds.dtypes[0]).kind == "f")

    def _set_dataarray(self, da: xr.DataArray):
        src = da.encoding.get("source")
        self.name = da.name or (Path(src).stem if src else "sampled")
        orig = da
        if "band" in da.dims:
            if da.sizes["band"] != 1:
                raise ValueError(f"the sampler expects a single-band raster; got "
                                 f"{da.sizes['band']} bands (select one, e.g. r.isel(band=0))")
            da = da.isel(band=0, drop=True)
        if _in_memory(da):
            _refuse_array_scale(da, self.name)
            da = da.transpose("y", "x")             # rows and columns, as a geotransform reads
            self.a, self.c, self.e, self.f = _array_geotransform(da)
            self.H, self.W = da.sizes["y"], da.sizes["x"]
            self.crs = da.rio.crs if da.rio.crs else None
            self.nodata = da.rio.nodata
            self._arr = da.values                   # a view for a numpy-backed array
            self._xc = da.x.values.astype("float64")
            self._yc = da.y.values.astype("float64")
            return
        if not src:
            raise ValueError(f"the DataArray {self.name!r} is lazy and has no source file, so it "
                             f"cannot be read within bounded memory: {_REMEDIES}")
        ds = self._open_path(src)
        self._ds = ds
        if ds.count != 1:
            raise ValueError(f"the DataArray {self.name!r} is a lazy view of {src!r}, which has "
                             f"{ds.count} bands; the file would not give the array's values: "
                             f"{_REMEDIES}")
        self._set_dataset(ds)
        if da.dims != ("y", "x") and set(da.dims) == {"y", "x"}:
            da = da.transpose("y", "x")
        xc = self.c + (np.arange(self.W) + 0.5) * self.a
        yc = self.f + (np.arange(self.H) + 0.5) * self.e
        failed = None
        if da.sizes.get("x") != self.W or da.sizes.get("y") != self.H:
            failed = f"its shape {dict(da.sizes)} is not the file's ({self.H}, {self.W})"
        elif not (np.abs(da.x.values.astype("float64") - xc).max() <= 1e-6 * abs(self.a)
                  and np.abs(da.y.values.astype("float64") - yc).max() <= 1e-6 * abs(self.e)):
            failed = "its coordinates are not the file's pixel centers"   # NaN fails too
        elif (da.rio.crs or None) != self.crs:
            failed = f"its CRS {da.rio.crs} is not the file's {self.crs}"
        why = None if failed else _opener_problem(orig, src)
        if why:
            raise ValueError(f"the DataArray {self.name!r} is a lazy view of {src!r}, but it is "
                             f"not provably the array rioxarray.open_rasterio returned for that "
                             f"file ({why}); the file is not known to hold the array's values: "
                             f"{_REMEDIES}")
        if failed:
            raise ValueError(f"the DataArray {self.name!r} is a lazy view of {src!r}, but "
                             f"{failed}; the file would not give the array's values: {_REMEDIES}")
        for v in (da.rio.nodata, da.rio.encoded_nodata):
            if v is not None and not np.isnan(v) and v != self.nodata:
                self.extra_nodata.append(float(v))

    def read(self, r0, r1, c0, c1):
        """Float64 window ``[r0:r1, c0:c1]`` (in bounds) with invalid pixels as NaN."""
        if self._ds is None:
            return _mask_nodata(self._arr[r0:r1, c0:c1].astype("float64"), self.nodata)
        win = Window(c0, r0, c1 - c0, r1 - r0)
        arr = _mask_nodata(self._ds.read(1, window=win).astype("float64"), self.nodata)
        for v in self.extra_nodata:
            arr[arr == v] = np.nan
        if self.mask_band:
            arr[self._ds.read_masks(1, window=win) == 0] = np.nan
        return arr

    def centers(self, r0, r1, c0, c1):
        """Pixel-center coordinates of the window: the array's own for an in-memory
        array, from the geotransform otherwise."""
        if self._ds is None:
            return self._xc[c0:c1], self._yc[r0:r1]
        wt = window_transform(Window(c0, r0, c1 - c0, r1 - r0), self._ds.transform)
        return (wt.c + (np.arange(c1 - c0) + 0.5) * wt.a,
                wt.f + (np.arange(r1 - r0) + 0.5) * wt.e)

    def index(self, x, y):
        """Containing-pixel ``(row, col)``, the point's position inside that pixel
        from its low-index corner (``du``, ``dv`` in ``[0, 1)`` pixels along +col
        and +row), and the mask of finite points inside the raster."""
        col, okx = _floor_index(x, self.a, self.c, self.W)
        row, oky = _floor_index(y, self.e, self.f, self.H)
        inb = okx & oky
        with np.errstate(invalid="ignore"):
            du = (x - self.c) / self.a - col
            dv = (y - self.f) / self.e - row
        return row, col, du, dv, inb

    @property
    def threadable(self) -> bool:
        """Whether several threads may read at once: an in-memory array, or a file
        this reader opened by path with no ``rasterio.Env`` of the caller's active.

        A dataset the caller opened is one GDAL handle, which is not safe to read
        from two threads, and it is not reopened here because the caller's open
        options are not known. Under a caller's ``rasterio.Env`` the options and
        credentials in force do not reach other threads, so a thread could open
        the file differently, or fail to."""
        return self._ds is None or (self._path is not None and not self._caller_env)

    @contextmanager
    def thread_reader(self):
        """A reader for the calling thread, to be used and closed in that thread.

        A file is opened again from its path, under the same GDAL configuration
        as the first handle, so each thread has its own. The new handle must
        report the first handle's size, geotransform, CRS and nodata, or the read
        stops: point positions were indexed on the first. An in-memory array is
        shared: its window slices are reads of one numpy array."""
        if self._ds is None:
            yield self
            return
        if not self.threadable:
            raise RuntimeError("this raster source cannot be read from several threads")
        with rasterio.Env(**_PATH_ENV), rasterio.open(self._path) as ds:
            first = self._ds
            same_nodata = ds.nodata == first.nodata or (
                ds.nodata is not None and first.nodata is not None
                and np.isnan(ds.nodata) and np.isnan(first.nodata))
            if (ds.shape != first.shape or ds.transform != first.transform
                    or ds.crs != first.crs or not same_nodata or ds.count != first.count):
                raise RuntimeError(
                    f"{self._path!r} opened in a worker thread does not match the first open "
                    f"(size {ds.shape} / {first.shape}, geotransform {tuple(ds.transform)[:6]} / "
                    f"{tuple(first.transform)[:6]}, nodata {ds.nodata} / {first.nodata}); "
                    "use workers=1")
            g = copy.copy(self)
            g._ds, g._own, g._env = ds, False, None
            yield g

    def close(self):
        if self._own and self._ds is not None:
            self._ds.close()
        self._ds = None if self._own else self._ds
        if self._env is not None:
            self._env.__exit__(None, None, None)
            self._env = None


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


def _check_crs(points_crs, raster_crs, check_crs: bool,
               declared_crs=None, height_kind=None, allow_vertical_mismatch=False):
    """Fail loud on point/raster frame disagreement (never silently
    mis-sample). ``declared_crs``: the frame the caller DECLARED the
    raster to actually be in (--target-crs / --vdatum semantics — the
    header's datum is overridden, the grid is not): points matching the
    declaration are accepted when the declaration addresses the same
    grid as the header (same projection, datum-blind); a different grid
    still refuses. Then the vertical: see :func:`_check_vertical`.

    When the raster reports no CRS, ``declared_crs`` IS the raster's CRS for every
    check and for the local map, and that is logged. Returns the raster CRS in
    force: the header's, or the declaration standing in for a missing one."""
    if raster_crs is None and declared_crs is not None:
        logger.warning("the raster reports no CRS; the declared CRS %r is taken as its CRS",
                       pyproj.CRS.from_user_input(declared_crs).name)
        raster_crs = pyproj.CRS.from_user_input(declared_crs)
    if not check_crs:
        msg = (
            "sample_raster(check_crs=False): skipping CRS agreement check "
            f"(points: {points_crs}; raster: {raster_crs}). Results are only valid if the "
            "coordinates genuinely share a frame — expert use only."
        )
        warnings.warn(msg, stacklevel=3)
        logger.warning(msg)
        return raster_crs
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
            return raster_crs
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
    return raster_crs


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



#: a group read may take this many times the per-point window, per point, before it is
#: split, and at least _MIN_CAP_PX pixels per point. A cap that does not scale with the
#: window reads many times the pixels the windows need for scattered points or a track,
#: in one read; a cap of a few windows per point reads a small multiple of them
#: (docs/sampling.md, "Reads and memory", gives measured ratios).
_CAP_FACTOR = 4
_MIN_CAP_PX = 4096


def _point_windows(rows, cols, idx, halo_r, halo_c, H, W, block):
    """Yield ``(idx, rr0, rr1, cc0, cc1)`` read groups for the point set.

    Recursive spatial split: a group is read in one window when the tight
    bbox (+halo) fits the ``block``-squared memory cap AND reads at most
    ``max(_CAP_FACTOR * window, _MIN_CAP_PX)`` pixels per point, with
    ``window = (2 halo_r + 1) (2 halo_c + 1)`` the per-point window of the call;
    otherwise it splits at the midpoint of the longer point-span axis (both
    halves provably non-empty) and recurses. Dense clusters still amortize into
    one read; isolated points read about their own window. A group whose points
    share one pixel can no longer split and is yielded regardless of the cap.
    """
    cap = max(_CAP_FACTOR * (2 * halo_r + 1) * (2 * halo_c + 1), _MIN_CAP_PX)
    yield from _split_windows(rows, cols, idx, halo_r, halo_c, H, W, block, cap)


def _split_windows(rows, cols, idx, halo_r, halo_c, H, W, block, cap):
    sr, sc = rows[idx], cols[idx]
    rr0, rr1 = max(0, int(sr.min()) - halo_r), min(H, int(sr.max()) + halo_r + 1)
    cc0, cc1 = max(0, int(sc.min()) - halo_c), min(W, int(sc.max()) + halo_c + 1)
    area = (rr1 - rr0) * (cc1 - cc0)
    rspan, cspan = int(sr.max() - sr.min()), int(sc.max() - sc.min())
    if (area <= block * block and area <= len(idx) * cap) or (rspan == 0 and cspan == 0):
        yield idx, rr0, rr1, cc0, cc1
        return
    v = sr if rspan >= cspan else sc
    cut = (int(v.min()) + int(v.max())) // 2  # span > 0: both halves non-empty
    lo = v <= cut
    yield from _split_windows(rows, cols, idx[lo], halo_r, halo_c, H, W, block, cap)
    yield from _split_windows(rows, cols, idx[~lo], halo_r, halo_c, H, W, block, cap)


#: largest departure, in pixels, of an in-memory array's coordinates from a regular grid
_REGULAR_TOL_PX = 1e-6


def _check_regular(v: np.ndarray, axis: str, dtype=np.float64) -> None:
    """Raise ``ValueError`` unless the coordinates ``v`` of one axis are evenly spaced:
    each within a tolerance of ``linspace(v[0], v[-1], n)``. The tolerance is 1e-6 of
    a pixel, or four rounding steps of the coordinates' stored ``dtype`` when that is
    larger, so float32 coordinates of a regular grid pass. The tolerance never exceeds
    a quarter of a pixel: a missing row or column departs by half a pixel or more and
    raises. A single coordinate has no spacing to read and raises too."""
    n = v.size
    if n < 2:
        raise ValueError(f"the DataArray has a single {axis} coordinate, so its pixel size "
                         f"along {axis} cannot be determined; keep at least two pixels along "
                         "each axis, or pass the raster file")
    step = (v[-1] - v[0]) / (n - 1)
    with np.errstate(invalid="ignore", divide="ignore"):
        dev = float(np.abs(v - np.linspace(v[0], v[-1], n)).max() / abs(step))
    tol = _REGULAR_TOL_PX
    if np.issubdtype(dtype, np.floating) and np.isfinite(step) and step != 0:
        with np.errstate(invalid="ignore"):
            rounding = 4 * np.finfo(dtype).eps * float(np.abs(v).max()) / abs(step)
        if np.isfinite(rounding):
            tol = min(max(tol, rounding), 0.25)
    if not (np.isfinite(step) and step != 0 and dev <= tol):
        raise ValueError(f"the DataArray's {axis} coordinates are not evenly spaced: the largest "
                         f"departure from a regular grid is {dev:.6g} pixels. The sampler reads "
                         "a regular grid only. Reindex the array onto a regular grid, or write "
                         "it to a raster file and pass the path.")


def _array_geotransform(da: xr.DataArray):
    """``(a, x0, e, y0)`` of an in-memory ``(y, x)`` array: x step per column and x of
    the first column's outer edge, the same for rows. Each axis must hold at least
    two evenly spaced coordinates (:func:`_check_regular`).

    An array that came from a file usually still carries the file's geotransform
    (rioxarray keeps it on ``spatial_ref``); when that describes these center
    coordinates it is used as is, so pixel edges are the file's to the last bit.
    Otherwise (a hand-built array, a slice whose stored geotransform is stale) the
    grid is rebuilt from the first and last centers, which is only good to rounding:
    on a pixel size that is not exactly representable, a point exactly on a pixel
    edge can then fall on either side of it."""
    xv, yv = da.x.values.astype("float64"), da.y.values.astype("float64")
    _check_regular(xv, "x", da.x.dtype)
    _check_regular(yv, "y", da.y.dtype)
    try:
        T = da.rio.transform(recalc=False)
    except Exception:                       # no rio accessor state to read
        T = None
    if T is not None and (T.b or T.d):
        raise NotImplementedError("rotated/sheared rasters are not supported")
    if (T is not None and T.a and T.e
            and abs(T.c + 0.5 * T.a - xv[0]) < 1e-6 * abs(T.a)
            and abs(T.c + (xv.size - 0.5) * T.a - xv[-1]) < 1e-6 * abs(T.a)
            and abs(T.f + 0.5 * T.e - yv[0]) < 1e-6 * abs(T.e)
            and abs(T.f + (yv.size - 0.5) * T.e - yv[-1]) < 1e-6 * abs(T.e)):
        return float(T.a), float(T.c), float(T.e), float(T.f)
    a = (xv[-1] - xv[0]) / (xv.size - 1)
    e = (yv[-1] - yv[0]) / (yv.size - 1)
    return a, xv[0] - a / 2.0, e, yv[0] - e / 2.0


def _floor_index(q, step, edge0, n):
    """Index of the pixel containing each ``q`` along one axis: ``floor((q - edge0) /
    step)`` with the signed step, the index rule of a geotransform. Returns ``(index,
    inside)``."""
    q = np.asarray(q, dtype="float64")
    finite = np.isfinite(q)
    idx = np.zeros(q.shape, dtype="int64")
    idx[finite] = np.floor((q[finite] - edge0) / step).astype("int64")
    return idx, finite & (idx >= 0) & (idx < n)


#: the statistics of radius mode, and the median pixel count under which it warns
_RADIUS_STATS = ("median", "nmad", "mean")
_RADIUS_MIN_PIXELS = 10


def _real(v) -> bool:
    """Whether ``v`` is one real number: not a string, an array, a bool or None."""
    return isinstance(v, numbers.Real) and not isinstance(v, (bool, np.bool_))


def _check_mode(method, radius) -> None:
    if radius is not None:
        if not (_real(radius) and np.isfinite(radius) and radius > 0):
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


def _xy_arrays(x, y):
    x = np.atleast_1d(np.asarray(x, dtype="float64"))
    y = np.atleast_1d(np.asarray(y, dtype="float64"))
    if x.ndim != 1 or x.shape != y.shape:
        raise ValueError(f"x and y must be 1-D arrays of one length, got shapes "
                         f"{x.shape} and {y.shape}")
    return x, y


def _open_checked(r, points_crs, check_crs, declared_crs, height_kind=None,
                  allow_vertical_mismatch=False, require_points_crs=True) -> _Grid:
    """Open ``r`` and check the points' frame against it; the grid carries the
    raster CRS in force (see :func:`_check_crs`)."""
    if require_points_crs and points_crs is None and check_crs:
        raise ValueError("points_crs is required: the frame of x, y is never assumed "
                         "to be the raster's unless check_crs=False is passed (expert use)")
    if height_kind is not None and height_kind not in ("ellipsoidal", "gravity"):
        raise ValueError(f"height_kind must be 'ellipsoidal' or 'gravity', got {height_kind!r}")
    grid = _Grid(r)
    try:
        pc = None if points_crs is None else pyproj.CRS.from_user_input(points_crs)
        grid.crs = _check_crs(pc, grid.crs, check_crs, declared_crs=declared_crs,
                              height_kind=height_kind,
                              allow_vertical_mismatch=allow_vertical_mismatch)
    except BaseException:
        grid.close()
        raise
    return grid


def _check_workers(workers) -> int:
    if isinstance(workers, bool) or not isinstance(workers, numbers.Integral) or workers < 1:
        raise ValueError(f"workers must be an integer of 1 or more, got {workers!r}")
    return int(workers)


def _points_core(grid: _Grid, xs_pt, ys_pt, method: str, block: int, workers: int = 1):
    """The point modes on a checked grid: one value per point.

    The read groups do not depend on ``workers``, and each point's value comes
    from its own group's window alone, so the values are the same for any
    ``workers``. With more than one worker the groups are dealt out to that many
    threads, each with its own file handle.
    """
    workers = _check_workers(workers)
    n_pt = len(xs_pt)
    vals = np.full(n_pt, np.nan, dtype="float64")
    halo_c = halo_r = METHOD_HALO[method]
    rows, cols, _, _, inb = grid.index(xs_pt, ys_pt)
    if not inb.any():
        return vals
    groups = _point_windows(rows, cols, np.where(inb)[0], halo_r, halo_c, grid.H, grid.W, block)

    def run(reader, some):
        for idx, rr0, rr1, cc0, cc1 in some:
            arr = reader.read(rr0, rr1, cc0, cc1)
            if method == "nearest":
                # the containing pixel by the raster's own index rule, read from the
                # window as stored: no nearest-center search, so a point on a pixel
                # edge gets one pixel whatever else the window holds
                vals[idx] = arr[rows[idx] - rr0, cols[idx] - cc0]
                continue
            xc, yc = reader.centers(rr0, rr1, cc0, cc1)
            arr, xc, yc = _ascending(arr, xc, yc)
            vals[idx] = _bilinear(arr, xc, yc, xs_pt[idx], ys_pt[idx])

    if workers > 1 and not grid.threadable:
        logger.info("workers=%d: read on one thread, because the raster is an open dataset or "
                    "a rasterio.Env of the caller's is active; pass the path, outside any Env, "
                    "to read on several", workers)
        workers = 1
    if workers == 1:
        run(grid, groups)
        return vals
    groups = list(groups)
    # largest reads first, dealt round the threads, so no thread gets all the big ones
    groups.sort(key=lambda g: -((g[2] - g[1]) * (g[4] - g[3])))
    shares = [groups[i::workers] for i in range(min(workers, len(groups)))]

    def thread(some):
        with grid.thread_reader() as reader:      # opened and closed in this thread
            run(reader, some)

    with ThreadPoolExecutor(max_workers=len(shares)) as pool:
        for f in [pool.submit(thread, some) for some in shares]:
            f.result()                            # re-raises a thread's error here
    return vals


def _bilinear(arr, xc, yc, xq, yq):
    """Bilinear value of ``arr`` at each query point, on ascending pixel-center
    coordinates ``xc``, ``yc``.

    The four centers around the point carry the weights; a NaN among them gives
    NaN, also where its weight is zero, and a point outside the outer centers
    gives NaN. This is scipy's regular-grid linear interpolator, called the way
    ``xarray.DataArray.interp`` calls it (x axis first), so the values are the
    same bit for bit; going through xarray cost about 2.5 ms per read group.
    """
    if xc.size < 2 or yc.size < 2:      # one pixel wide: leave the rule to xarray
        da = xr.DataArray(arr, coords={"y": yc, "x": xc}, dims=("y", "x"))
        return da.interp(x=xr.DataArray(xq, dims="z"), y=xr.DataArray(yq, dims="z"),
                         method="linear").values
    f = RegularGridInterpolator((xc, yc), arr.T, method="linear", bounds_error=False,
                                fill_value=np.nan)
    return f(np.column_stack([xq, yq]))


def sample_points(r, x, y, *, points_crs, method: str = "linear",
                  block: int = 4096, check_crs: bool = True, declared_crs=None,
                  height_kind: str | None = None, allow_vertical_mismatch: bool = False,
                  workers: int = 1) -> dict:
    """:func:`sample_raster` for coordinate arrays: no GeoDataFrame in or out.

    The same modes, checks and numbers as :func:`sample_raster` (it is the
    same code), for callers that hold millions of rows as arrays. ``x``,
    ``y`` are 1-D arrays in ``points_crs``, which is checked against the
    raster's CRS exactly as a GeoDataFrame's would be: it is never assumed to
    equal the raster's. ``points_crs`` is a required argument. It may be
    ``None`` only with ``check_crs=False``, which then takes the points to be
    in the raster's CRS, with the same loud warning as any unchecked call.

    Returns ``{"value": array}``, one value per point, for ``'nearest'`` and
    ``'linear'``. Statistics over a neighborhood are :func:`sample_kernel`.

    ``r`` is one of these, single band, for every sampler in this module:

    - A path. It is opened and closed inside the call, with GDAL's sidecar
      (PAM) files read and the pixel-is-point origin correction kept, whatever
      the caller's GDAL configuration. A local ``.aux.xml`` beside it is logged,
      because GDAL lets it override the file's CRS, geotransform and nodata.
    - An open rasterio dataset. It is used as the caller opened it and is left
      open, so one handle serves many calls. Its CRS and origin are then the
      caller's responsibility. A dataset opened at an overview level and a
      ``WarpedVRT`` are refused.
    - An xarray DataArray. An array whose values are in memory is sampled from
      those values, with its own coordinates, CRS and nodata, and is never
      copied whole. Its x and y coordinates must each be evenly spaced, with at
      least two of them; any other array raises ``ValueError``. A lazy array,
      with or without dask, is read from its source file only when it is
      provably the array ``rioxarray.open_rasterio`` returned for that file. The
      array may have its one band selected, a new name, new attributes or a new
      nodata. Any other operation after the open that leaves the array lazy,
      such as a dask computation, shift, roll, reindexing, rechunk or persist,
      makes it unprovable. The file must have one band, and the array
      must hold the file's pixel centers and CRS. Any other lazy array raises
      ``ValueError``; pass the path, or call ``.compute()`` or ``.load()`` first.

    A file band with a scale other than 1 or an offset other than 0 raises
    ``ValueError``: the file stores raw values, not heights, and nothing here
    rescales. This covers a path, an open dataset and a lazy DataArray, which
    is read from its file. An in-memory DataArray raises when its attributes
    carry such a ``scale_factor`` or ``add_offset``, because it then holds raw
    values. An array decoded with ``mask_and_scale=True`` keeps them in its
    encoding instead, holds heights, and is sampled. Missing data is the union of the nodata value, non-finite
    values, the file's per-dataset mask band and a DataArray's own nodata.
    When the raster reports no CRS, ``declared_crs`` is taken as its CRS, and
    that is logged.

    ``workers`` is the number of threads that read and interpolate. The values
    do not depend on it. Each thread opens the file itself, so it applies to a
    path, to a lazy DataArray and to an in-memory array. An open dataset is read
    on one thread, and so is any source while a ``rasterio.Env`` of the caller's
    is active, because its options and credentials do not reach other threads.
    Each thread holds its own window, so peak memory grows with ``workers``.
    Keep ``workers`` times GDAL's own threads within the cores that are free:
    nothing here sizes it for you.
    """
    _check_mode(method, None)
    workers = _check_workers(workers)
    x, y = _xy_arrays(x, y)
    grid = _open_checked(r, points_crs, check_crs, declared_crs, height_kind,
                         allow_vertical_mismatch)
    try:
        res = _points_core(grid, x, y, method, block, workers)
    finally:
        grid.close()
    return {"value": res}


def sample_raster(gdf, r, col: str = "height", method: str = "linear", diff: bool = False,
                  block: int = 4096, check_crs: bool = True, radius=None,
                  declared_crs=None, height_kind: str | None = None,
                  allow_vertical_mismatch: bool = False, workers: int = 1):
    """Sample raster ``r`` at the points of ``gdf``; return a copy with new column(s).

    Parameters
    ----------
    gdf : geopandas.GeoDataFrame
        Point geometries **in the raster's CRS** (asserted; see ``check_crs``).
        Never mutated — the sampled values come back on a copy.
    r : str/Path, rasterio dataset or xarray.DataArray
        Single-band raster; see :func:`sample_points` for what each kind means.
        A DataArray is sampled from its own values when they are in memory, and
        from its source file only when it is provably the array
        ``rioxarray.open_rasterio`` returned for that file.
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
    workers : int
        Threads that read the point modes, as in :func:`sample_points`. The
        values do not depend on it. Radius mode reads on one thread.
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
        Radius in meters on the ground of a disc around each point. Instead of
        interpolating at the point, the column is the area-weighted median of
        the pixels under the disc: :func:`sample_kernel` with
        ``shape="ellipse"``, ``length = width = 2 radius``, ``frame="true"``,
        ``stats=("median", "nmad", "mean")`` and ``min_valid_fraction=0.0``.
        ``<name>`` is that median, ``<name>_nmad`` the weighted normalized
        median absolute deviation, ``<name>_n`` the valid pixels with nonzero
        weight, ``<name>_mean`` the area-weighted mean and
        ``<name>_valid_fraction`` the share of the disc's weight on valid
        pixels (exactly 1.0 when none is missing). ``diff`` uses the median.
        The raster needs a CRS. A point outside the raster gets NaN, ``n`` 0
        and ``valid_fraction`` 0.0.

        The median and NMAD need tens of pixels. Over a few pixels the median is
        one pixel's value and jumps as the point moves, so a ``UserWarning`` is
        raised once per call when the median ``<name>_n`` over the valid points
        is under 10. On pixels larger than the radius use ``method="linear"``,
        or a larger radius. The mean is the right comparison for a height that
        is itself an average over a footprint.

        Use case: the assessed product can carry geolocation error (a few
        meters for satellite-derived DEMs), so the pixel at the nominal point
        may not be the right one; also for comparisons before and after
        co-registration. Scale the radius to the assessed product's
        geolocation class: near zero (prefer bilinear) for accurately
        georeferenced lidar, about 3 to 4 m for 3 m-class satellite DSMs,
        larger for coarse products. A systematic geolocation offset shifts the
        whole neighborhood with the product, so the neighborhood median does
        not tighten checkpoint NMAD; only co-registration removes the offset.
        What radius sampling buys instead is robustness to outliers and
        artifacts, and the per-point ``<name>_nmad`` as a local roughness flag.

    Returns
    -------
    geopandas.GeoDataFrame
        Copy of ``gdf`` with a column named after the raster (``r.name`` or
        the file stem; ``'sampled'`` when anonymous), NaN where the raster has
        nodata or the point falls outside it. Radius mode adds ``<name>_nmad``,
        ``<name>_n``, ``<name>_mean`` and ``<name>_valid_fraction`` alongside.
    """
    _check_mode(method, radius)
    workers = _check_workers(workers)
    grid = _open_checked(r, gdf.crs, check_crs, declared_crs, height_kind,
                         allow_vertical_mismatch, require_points_crs=False)
    try:
        name = grid.name
        out = gdf.copy()
        xs_pt = out.geometry.x.to_numpy(dtype="float64")
        ys_pt = out.geometry.y.to_numpy(dtype="float64")
        if radius is None:
            vals = _points_core(grid, xs_pt, ys_pt, method, block, workers)
        else:
            n_pt = len(xs_pt)
            k = _kernel_core(grid, xs_pt, ys_pt, "ellipse", np.full(n_pt, 2.0 * radius),
                             np.full(n_pt, 2.0 * radius), np.zeros(n_pt), _RADIUS_STATS, 0.0,
                             "true", block, radius=True)
    finally:
        grid.close()
    if radius is None:
        out[name] = vals
    else:
        vals = k["median"]
        out[name] = vals
        out[f"{name}_nmad"] = k["nmad"]
        out[f"{name}_n"] = k["count"]
        out[f"{name}_mean"] = k["mean"]
        out[f"{name}_valid_fraction"] = k["valid_fraction"]
        n_used = k["count"][np.isfinite(vals)]
        if n_used.size and np.median(n_used) < _RADIUS_MIN_PIXELS:
            warnings.warn(
                f"sample_raster(radius={radius:g}): the median {name}_n is "
                f"{np.median(n_used):g}; the neighborhood median of fewer than "
                f"{_RADIUS_MIN_PIXELS} pixels is one pixel's value; use method=\"linear\" at "
                "this pixel size, or a larger radius", UserWarning, stacklevel=2)
    logger.info("sampled %s at %d points (%s): %d valid", name, len(out),
                f"radius={radius}" if radius is not None else method,
                int(np.isfinite(vals).sum()))
    if diff:
        if col not in out.columns:
            raise ValueError(f"diff=True needs point-height column {col!r} in gdf")
        out[f"{name} minus {col}"] = out[name] - out[col]
    return out


# ---------------------------------------------------------------------------
# kernel statistics: weighted, over the valid pixels of each kernel
# ---------------------------------------------------------------------------

#: the statistics a kernel can return. "pNN" is reserved: a percentile would follow
#: the rule of the median with q W in place of W / 2.
KERNEL_STATS = ("mean", "median", "stdev", "nmad", "min", "max")

#: tie tolerance of the weighted median, relative to the total weight
_MEDIAN_TIE = 1e-9


def _check_stats(stats) -> tuple:
    if isinstance(stats, str) or not hasattr(stats, "__iter__"):
        raise ValueError(f"stats must be a sequence of names from {KERNEL_STATS}, got {stats!r}")
    stats = tuple(stats)
    if not stats:
        raise ValueError(f"stats is empty; give one or more of {KERNEL_STATS}")
    bad = [n for n in stats if n not in KERNEL_STATS]
    if bad:
        raise ValueError(f"unknown statistic(s) {bad}; the valid names are {KERNEL_STATS}")
    return stats


def _weighted_median(z, w):
    """Row-wise weighted median of ``z`` (m, n) with weights ``w`` (m, n), where a
    weight of 0 leaves a value out. Sort by ``z`` and form the cumulative weights
    ``c`` with total ``W``. ``lo`` is the first ``z`` with ``c >= W/2 - t`` and ``hi``
    the first with ``c > W/2 + t``, ``t = 1e-9 W``; the median is ``(lo + hi) / 2``.
    NaN for a row with no weight."""
    zz = np.where(w > 0, z, np.inf)
    order = np.argsort(zz, axis=1, kind="stable")
    zs = np.take_along_axis(zz, order, axis=1)
    c = np.cumsum(np.take_along_axis(w, order, axis=1), axis=1)
    W = c[:, -1]
    t = _MEDIAN_TIE * W
    rows = np.arange(z.shape[0])
    lo = zs[rows, np.argmax(c >= (W / 2 - t)[:, None], axis=1)]
    hi = zs[rows, np.argmax(c > (W / 2 + t)[:, None], axis=1)]
    with np.errstate(invalid="ignore"):
        out = (lo + hi) / 2
    return np.where(W > 0, out, np.nan)


def _kernel_stats(Z, w, stats, min_valid_fraction, dx=None, dy=None):
    """Statistics of each kernel from its pixels.

    ``Z`` (m, n): pixel values, NaN where invalid. ``w`` (m, n): weights after the
    floor, 0 for a pixel outside the kernel. ``dx``, ``dy`` (m, n): pixel center
    minus the point, for the offsets. Returns a dict with ``count``,
    ``valid_fraction``, ``off_x``, ``off_y`` (NaN without ``dx``) and one array per
    statistic.

    A pixel counts when its weight is positive. The kernel is full when no
    counted pixel is invalid, and its ``valid_fraction`` is then exactly 1.0.
    Otherwise ``valid_fraction`` is the weight of the valid counted pixels over
    the weight of all counted pixels, capped below 1, and 0.0 with no valid
    pixel. Statistics are NaN unless ``count >= 1`` and ``valid_fraction >=
    min_valid_fraction``. With ``W`` the weight of the valid pixels: ``mean`` is
    ``sum(w z) / W``; ``stdev`` is ``sqrt(sum(w (z - mean)^2) / W)``, the population
    form; ``min`` and ``max`` are unweighted; ``median`` follows
    :func:`_weighted_median`; ``nmad`` is 1.4826 times the weighted median of
    ``|z - median|``. ``stdev`` and ``nmad`` are 0.0 for one pixel."""
    Z = np.asarray(Z, dtype="float64")
    w = np.asarray(w, dtype="float64")
    counted = w > 0
    valid = counted & np.isfinite(Z)
    wv = np.where(valid, w, 0.0)
    count = valid.sum(axis=1).astype("int64")
    full = ~(counted & ~valid).any(axis=1)
    W = wv.sum(axis=1)
    W_all = np.where(counted, w, 0.0).sum(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        frac = np.minimum(W / W_all, np.nextafter(1.0, 0.0))
        vf = np.where(count == 0, 0.0, np.where(full, 1.0, frac))
        out = {"count": count, "valid_fraction": vf}
        if dx is not None:
            out["off_x"] = np.where(count > 0, (wv * dx).sum(axis=1) / W, np.nan)
            out["off_y"] = np.where(count > 0, (wv * dy).sum(axis=1) / W, np.nan)
        else:
            out["off_x"] = out["off_y"] = np.full(Z.shape[0], np.nan)
        keep = (count >= 1) & (vf >= min_valid_fraction)
        # the mean is formed about the kernel's least value, so a constant kernel
        # returns that value exactly and a spread of exactly 0
        zmin = np.where(valid, Z, np.inf).min(axis=1)
        ref = np.where(count > 0, zmin, 0.0)[:, None]
        dev = (wv * np.where(valid, Z - ref, 0.0)).sum(axis=1) / W
        mean = ref[:, 0] + dev
        res = {}
        if "mean" in stats or "stdev" in stats:
            res["mean"] = mean
        if "stdev" in stats:
            d = np.where(valid, Z - ref - dev[:, None], 0.0)
            res["stdev"] = np.sqrt((wv * d ** 2).sum(axis=1) / W)
        if "min" in stats:
            res["min"] = zmin
        if "max" in stats:
            res["max"] = np.where(valid, Z, -np.inf).max(axis=1)
        if "median" in stats or "nmad" in stats:
            med = _weighted_median(Z, wv)
            res["median"] = med
            if "nmad" in stats:
                res["nmad"] = NMAD_CONSTANT * _weighted_median(np.abs(Z - med[:, None]), wv)
    for name in stats:
        out[name] = np.where(keep, res[name], np.nan)
    return out


# ---------------------------------------------------------------------------
# kernel weights: the exact fraction of each pixel inside the kernel
# ---------------------------------------------------------------------------

KERNEL_SHAPES = ("rectangle", "ellipse")

#: a weight under this fraction of the kernel's largest weight is set to 0. It removes
#: floating-point slivers on the pixel lattice (up to 5.3e-8 measured) and keeps every
#: pixel of a kernel far smaller than a pixel.
_WEIGHT_FLOOR = 1e-6


def _kernel_frame(G, length, width, azimuth):
    """Pixels per normalized kernel unit, ``(n, 2, 2)``.

    ``G`` (n, 2, 2) maps a ground offset (east, north) to pixel offsets (col, row).
    The kernel's length axis is ``u = (sin az, cos az)`` and its width axis
    ``v = (cos az, -sin az)``, in the ground frame. Column 0 of the result is the
    pixel offset of the point ``length / 2`` along ``u``, column 1 that of
    ``width / 2`` along ``v``. The azimuth is reduced modulo 180 degrees: both
    shapes are symmetric under a half turn."""
    n = G.shape[0]
    az = np.radians(np.mod(np.broadcast_to(np.asarray(azimuth, dtype="float64"), (n,)), 180.0))
    R = np.empty((n, 2, 2))
    R[:, 0, 0] = np.sin(az)
    R[:, 1, 0] = np.cos(az)
    R[:, 0, 1] = np.cos(az)
    R[:, 1, 1] = -np.sin(az)
    B = G @ R
    B[:, :, 0] *= (np.broadcast_to(np.asarray(length, dtype="float64"), (n,)) / 2)[:, None]
    B[:, :, 1] *= (np.broadcast_to(np.asarray(width, dtype="float64"), (n,)) / 2)[:, None]
    return B


def _kernel_reach(B, shape):
    """Half-widths ``(kc, kr)`` in pixels of a window, centered on the containing
    pixel, that holds the whole kernel: the ceiling of the kernel's half-extent
    along each pixel axis."""
    if shape == "rectangle":
        hc = np.abs(B[:, 0, 0]) + np.abs(B[:, 0, 1])
        hr = np.abs(B[:, 1, 0]) + np.abs(B[:, 1, 1])
    else:
        hc = np.hypot(B[:, 0, 0], B[:, 0, 1])
        hr = np.hypot(B[:, 1, 0], B[:, 1, 1])
    return np.ceil(hc).astype("int64"), np.ceil(hr).astype("int64")


def _clip_halfplane(V, n, axis, sign):
    """Sutherland-Hodgman clip of polygons ``V`` (P, m, 2) with ``n`` vertices each
    against ``sign * V[..., axis] <= 1``."""
    P, m, _ = V.shape
    out = np.zeros((P, m + 1, 2))
    cnt = np.zeros(P, dtype="int64")
    rows = np.arange(P)
    for j in range(m):
        act = j < n
        nxt = np.where(j + 1 < n, j + 1, 0)
        a = V[rows, j]
        b = V[rows, nxt]
        da = sign * a[:, axis] - 1.0
        db = sign * b[:, axis] - 1.0
        ina = da <= 0
        inb = db <= 0
        e1 = act & ina
        out[rows[e1], cnt[e1]] = a[e1]
        cnt[e1] += 1
        e2 = act & (ina != inb)
        t = da[e2] / (da[e2] - db[e2])
        out[rows[e2], cnt[e2]] = a[e2] + t[:, None] * (b[e2] - a[e2])
        cnt[e2] += 1
    return out, cnt


def _polygon_area(V, n):
    P, m, _ = V.shape
    rows = np.arange(P)
    s = np.zeros(P)
    for j in range(m):
        nxt = np.where(j + 1 < n, j + 1, 0)
        a = V[rows, j]
        b = V[rows, nxt]
        s += np.where(j < n, a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0], 0.0)
    return 0.5 * np.abs(s)


def _square_area(Q):
    """Area of each quadrilateral ``Q`` (P, 4, 2) inside the square ``[-1, 1]^2``."""
    V, n = Q, np.full(len(Q), 4)
    for axis in (0, 1):
        for sign in (1.0, -1.0):
            V, n = _clip_halfplane(V, n, axis, sign)
    return _polygon_area(V, n)


def _angle(a, b):
    return np.arctan2(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0], a[:, 0] * b[:, 0] + a[:, 1] * b[:, 1])


def _circle_area(Q):
    """Area of each polygon ``Q`` (P, m, 2) inside the unit circle: the sum over its
    edges of the signed area of the circle within the triangle from the origin to
    the edge. Each term is a sector, a triangle and a sector, split where the edge
    crosses the circle."""
    P, m, _ = Q.shape
    tot = np.zeros(P)
    for j in range(m):
        p = Q[:, j]
        q = Q[:, (j + 1) % m]
        d = q - p
        A = (d * d).sum(1)
        Bq = 2 * (p * d).sum(1)
        C = (p * p).sum(1) - 1.0
        disc = Bq * Bq - 4 * A * C
        ok = (disc > 0) & (A > 0)
        sq = np.sqrt(np.where(ok, disc, 0.0))
        A2 = np.where(ok, 2 * A, 1.0)
        t1 = np.clip(np.where(ok, (-Bq - sq) / A2, 0.0), 0, 1)
        t2 = np.clip(np.where(ok, (-Bq + sq) / A2, 0.0), 0, 1)
        a = p + t1[:, None] * d
        b = p + t2[:, None] * d
        tot += 0.5 * (_angle(p, a) + (a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]) + _angle(b, q))
    return np.abs(tot)


def _kernel_weights(du, dv, B, shape, kc, kr):
    """Exact weight of each pixel of a ``(2 kr + 1) x (2 kc + 1)`` window: the area of
    the pixel inside the kernel over the pixel's area, before the floor.

    ``du``, ``dv`` (n,): the point's position in its containing pixel, in pixels
    from the low-index corner. ``B`` (n, 2, 2): from :func:`_kernel_frame`. Window
    element ``[i, j]`` is the pixel at row offset ``i - kr`` and column offset
    ``j - kc`` from the containing pixel. Each pixel maps to a parallelogram in
    normalized kernel coordinates, where the kernel is the square ``[-1, 1]^2`` or
    the unit circle. A rectangle's weight is the area of the parallelogram clipped
    to the square (Sutherland-Hodgman). An ellipse's weight is the exact area of the
    parallelogram inside the circle. Both are multiplied by ``|det B|``, the
    pixel's area in normalized units inverted, and capped at 1."""
    if shape not in KERNEL_SHAPES:
        raise ValueError(f"shape must be one of {KERNEL_SHAPES}, got {shape!r}")
    n = len(du)
    det = B[:, 0, 0] * B[:, 1, 1] - B[:, 0, 1] * B[:, 1, 0]
    Bi = np.empty_like(B)
    Bi[:, 0, 0] = B[:, 1, 1] / det
    Bi[:, 1, 1] = B[:, 0, 0] / det
    Bi[:, 0, 1] = -B[:, 0, 1] / det
    Bi[:, 1, 0] = -B[:, 1, 0] / det
    cc = np.arange(-kc, kc + 2, dtype="float64")[None, None, :] - np.asarray(du)[:, None, None]
    rr = np.arange(-kr, kr + 2, dtype="float64")[None, :, None] - np.asarray(dv)[:, None, None]
    S = Bi[:, 0, 0, None, None] * cc + Bi[:, 0, 1, None, None] * rr
    T = Bi[:, 1, 0, None, None] * cc + Bi[:, 1, 1, None, None] * rr

    def corners(X):
        return np.stack([X[:, :-1, :-1], X[:, :-1, 1:], X[:, 1:, 1:], X[:, 1:, :-1]], -1)

    Sc, Tc = corners(S), corners(T)
    if shape == "rectangle":
        inside = ((np.abs(Sc) <= 1) & (np.abs(Tc) <= 1)).all(-1)
    else:
        inside = (Sc * Sc + Tc * Tc <= 1).all(-1)
    outside = (Sc > 1).all(-1) | (Sc < -1).all(-1) | (Tc > 1).all(-1) | (Tc < -1).all(-1)
    w = np.where(inside, 1.0, 0.0)
    part = ~inside & ~outside
    if part.any():
        Q = np.stack([Sc[part], Tc[part]], -1)
        area = _square_area(Q) if shape == "rectangle" else _circle_area(Q)
        ii = np.nonzero(part)[0]
        w[part] = np.minimum(1.0, area * np.abs(det[ii]))
    return w.reshape(n, 2 * kr + 1, 2 * kc + 1)


def _floor_weights(w):
    """Set every weight under ``_WEIGHT_FLOOR`` times its kernel's largest weight to 0.
    ``w`` is (n, ...) with one kernel per row."""
    flat = w.reshape(len(w), -1)
    wmax = flat.max(axis=1) if flat.shape[1] else np.zeros(len(w))
    return np.where(flat < (_WEIGHT_FLOOR * wmax)[:, None], 0.0, flat).reshape(w.shape)


# ---------------------------------------------------------------------------
# windowed gradients: fixed windows about the
# containing pixel, gathered for many points at once
# ---------------------------------------------------------------------------

#: memory a single stack of per-point windows may take before it is split
_WINDOW_BYTES = 24e6
#: largest per-point window (pixels) a gradient may ask for
_MAX_WINDOW_PX = 1_000_000


def _gather(grid: _Grid, row, col, pts, kx: int, ky: int, block: int, px_bytes: int = 8):
    """Yield ``(idx, Z)``: for the points ``idx`` (a subset of the indices ``pts``),
    the ``(len(idx), 2ky+1, 2kx+1)`` stack of windows centered on their containing
    pixels, rows and columns in stored order, NaN for invalid pixels and for pixels
    beyond the raster's edge. ``px_bytes`` is the memory the caller's work on a
    stack takes per pixel; a stack is kept under ``_WINDOW_BYTES`` by it."""
    ny, nx = 2 * ky + 1, 2 * kx + 1
    if ny * nx > _MAX_WINDOW_PX:
        raise ValueError(f"a {ny} x {nx} pixel window per point is over the {_MAX_WINDOW_PX} "
                         "pixel limit; the requested size is too large for this raster's "
                         "pixel size")
    offr = np.arange(-ky, ky + 1)
    offc = np.arange(-kx, kx + 1)
    step = max(1, int(_WINDOW_BYTES // (px_bytes * ny * nx)))
    if len(pts) == 0:
        return
    for idx, rr0, rr1, cc0, cc1 in _point_windows(row, col, np.asarray(pts), ky, kx,
                                                   grid.H, grid.W, block):
        # Only the pixels read are held. A window pixel beyond the raster's edge is
        # NaN in the stack; no array spans the box the windows would cover off the
        # raster, which on a long narrow raster is far larger than the read.
        P = grid.read(rr0, rr1, cc0, cc1)
        h, w = P.shape
        for j in range(0, len(idx), step):
            sub = idx[j:j + step]
            ri = (row[sub] - rr0)[:, None, None] + offr[None, :, None]
            ci = (col[sub] - cc0)[:, None, None] + offc[None, None, :]
            inside = (ri >= 0) & (ri < h) & (ci >= 0) & (ci < w)
            Z = P[np.clip(ri, 0, h - 1), np.clip(ci, 0, w - 1)]
            Z[~inside] = np.nan
            yield sub, Z


def horn_weights(k: int, ky: int | None = None) -> np.ndarray:
    """Horn's weights on a ``(2ky+1, 2k+1)`` window, ``ky = k`` by default: 2 on the
    center row and the center column, 1 elsewhere, 0 at the center pixel. ``k`` is
    the half-width along the columns and ``ky`` along the rows. At ``k = ky = 1``
    these are the weights of the classic 3 x 3 Horn (1981) slope, the one
    ``gdaldem`` uses."""
    kx = int(k)
    ky = kx if ky is None else int(ky)
    if kx < 1 or ky < 1:
        raise ValueError(f"half-widths must be at least 1, got k={kx}, ky={ky}")
    c, r = np.meshgrid(np.arange(-kx, kx + 1), np.arange(-ky, ky + 1))
    w = np.where((r == 0) | (c == 0), 2.0, 1.0)
    w[ky, kx] = 0.0
    return w


def _constant_windows(Z, valid=None):
    """For each window of ``Z`` (m, rows, cols): True where it has a valid pixel and
    every valid pixel holds the same value. ``valid`` is ``np.isfinite(Z)`` where the
    caller already has it. ``Z`` is float64, as every reader here returns it, so 64-bit
    integers beyond 2**53 that float64 cannot tell apart compare as equal."""
    if valid is None:
        valid = np.isfinite(Z)
    ax = (1, 2)
    return (valid.any(axis=ax)
            & (np.where(valid, Z, -np.inf).max(axis=ax) == np.where(valid, Z, np.inf).min(axis=ax)))


def window_gradient(Z, pixel_x: float, pixel_y: float, weights=None):
    """Gradient of the weighted least-squares plane through each window.

    ``Z`` is ``(m, 2ky+1, 2kx+1)`` (or one ``(2ky+1, 2kx+1)`` window), rows and
    columns in the raster's stored order, NaN where there is no data. The
    window may be rectangular.
    ``pixel_x`` is the x step per column and ``pixel_y`` the y step per row,
    signed as in a geotransform (``pixel_y < 0`` for a north-up raster).
    ``weights`` default to :func:`horn_weights` of ``(kx, ky)``.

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
    weight 0) returns NaN. A window whose valid pixels all hold one value returns
    exactly 0 for both, whatever the height dtype. This function fits partial windows;
    :func:`sample_gradient` applies its ``min_valid_fraction`` rule on top of it.
    """
    return _window_gradient(Z, pixel_x, pixel_y, weights)[:3]


def _window_gradient(Z, pixel_x, pixel_y, weights=None):
    """:func:`window_gradient`, and as a fourth value which windows are constant
    (:func:`_constant_windows`), so that the stack is scanned for that once."""
    Z = np.asarray(Z, dtype="float64")
    single = Z.ndim == 2
    if single:
        Z = Z[None]
    if (Z.ndim != 3 or Z.shape[1] % 2 != 1 or Z.shape[2] % 2 != 1
            or Z.shape[1] < 3 or Z.shape[2] < 3):
        raise ValueError(f"windows must be (m, 2ky+1, 2kx+1) with kx, ky >= 1, got shape "
                         f"{Z.shape}")
    ky, kx = (Z.shape[1] - 1) // 2, (Z.shape[2] - 1) // 2
    w = horn_weights(kx, ky) if weights is None else np.asarray(weights, dtype="float64")
    if w.shape != Z.shape[1:]:
        raise ValueError(f"weights shape {w.shape} does not match the window {Z.shape[1:]}")
    c, r = np.meshgrid(np.arange(-kx, kx + 1, dtype="float64"),
                       np.arange(-ky, ky + 1, dtype="float64"))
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
    # A window whose valid pixels all hold one value is flat: its gradient is exactly
    # 0. The sums above give that only when they are exact (Float32 or integer
    # heights); with Float64 heights they leave about 1e-15, which a caller reads as
    # a slope with an aspect. Set only where a gradient was determined.
    const = _constant_windows(Z, valid)
    flat = const & np.isfinite(gc) & np.isfinite(gr)
    gc[flat] = 0.0
    gr[flat] = 0.0
    count = valid.sum(axis=ax).astype("int64")
    if single:
        return gc[0], gr[0], count[0], const[0]
    return gc, gr, count, const


def _slope_aspect(g_east, g_north):
    """Slope (deg) and aspect (deg clockwise from the north of the frame the
    gradient is in, the downslope direction as ``gdaldem aspect`` reports it; NaN
    on flat ground) from a gradient in z units per unit length."""
    slope = np.degrees(np.arctan(np.hypot(g_east, g_north)))
    aspect = np.degrees(np.arctan2(-g_east, -g_north)) % 360.0
    aspect = np.where((g_east == 0) & (g_north == 0), np.nan, aspect)
    return slope, aspect


_FRAMES = ("true", "grid")


def _crs_kind(crs) -> str:
    """'none', 'projected' or 'geographic' for the raster's horizontal CRS."""
    if crs is None:
        return "none"
    h = horizontal_2d(crs)
    if h.is_geographic:
        return "geographic"
    if h.is_projected:
        return "projected"
    raise ValueError(f"the raster's CRS {h.name!r} is neither projected nor geographic")


def _check_frame(frame, crs, radius: bool = False) -> str:
    """Validate ``frame`` against the raster's CRS; return the CRS kind. ``radius``:
    the caller is the radius mode of :func:`sample_raster`, which has no ``frame``
    argument, so its message names what that caller can do."""
    if frame not in _FRAMES:
        raise ValueError(f"frame must be one of {_FRAMES}, got {frame!r}")
    kind = _crs_kind(crs)
    if frame == "true" and kind == "none" and radius:
        raise ValueError("radius= is a length in meters on the ground and needs the raster's "
                         "CRS, and this raster declares none: give the raster a CRS, or pass "
                         "declared_crs (--target-crs in groundcontrol-assess)")
    if frame == "true" and kind == "none":
        raise ValueError("frame='true' needs the raster's CRS, and this raster declares none; "
                         "use frame='grid' for lengths and directions in raster units")
    if frame == "grid" and kind == "geographic":
        raise ValueError("frame='grid' is not defined on a geographic raster, whose axes are "
                         "angles; use frame='true'")
    return kind


def _point_jacobian(crs, x, y, radius: bool = False):
    """The local map from true east/north meters to grid units at each point
    (:func:`groundcontrol.crs.grid_jacobian`, on the ellipsoid), NaN where the
    point is not finite. ``radius`` as in :func:`_check_frame`."""
    hcrs = horizontal_2d(crs)
    geod = hcrs.geodetic_crs
    if (geod is None or geod.prime_meridian.longitude != 0) and radius:
        raise NotImplementedError(
            f"radius= maps a disc of meters on the ground into the grid, which needs a "
            f"Greenwich-based CRS, got {hcrs.name!r}: sample this raster with "
            "method='linear' or 'nearest' and no radius, or warp it with an exact transform "
            "to a Greenwich-based CRS")
    if geod is None or geod.prime_meridian.longitude != 0:
        raise NotImplementedError(
            f"frame='true' needs a Greenwich-based CRS, got {hcrs.name!r}; use frame='grid'")
    A = np.full(x.shape + (2, 2), np.nan)
    ok = np.isfinite(x) & np.isfinite(y)
    if ok.any():
        lon, lat = pyproj.Transformer.from_crs(hcrs, geod.to_2d(), always_xy=True).transform(
            x[ok], y[ok])
        lon, lat = np.asarray(lon, dtype="float64"), np.asarray(lat, dtype="float64")
        # grid coordinates that are no place on the ellipsoid: PROJ inverts them to inf,
        # or to a longitude/latitude its forward projection then refuses with its own
        # exception type. Both are one refusal here, a ValueError naming the point
        off = ~(np.isfinite(lon) & np.isfinite(lat))
        if off.any():
            i = int(np.flatnonzero(off)[0])
            where = f"at x={x[ok][i]}, y={y[ok][i]}"
        else:
            try:
                A[ok] = grid_jacobian(hcrs, lon, lat)
                return A
            except pyproj.exceptions.ProjError as err:
                where = f"at one of {lon.size} points ({err})"
        raise ValueError(
            f"{hcrs.name!r} has no local map {where}: outside the projection's domain. "
            "Mask such points first, or use frame='grid'")
    return A


def _local_map(crs, kind, x, y, radius: bool = False):
    """The map ``A`` from true east/north meters to CRS units at each point:
    :func:`groundcontrol.crs.grid_jacobian` on a projected raster and
    :func:`groundcontrol.crs.geographic_jacobian` on a geographic one. On a
    geographic raster ``x`` is longitude and ``y`` latitude, in the CRS's angular
    unit, as GDAL's geotransform gives them. ``radius`` as in :func:`_check_frame`."""
    if kind == "projected":
        return _point_jacobian(crs, x, y, radius)
    h = horizontal_2d(crs)
    deg_per_unit = np.degrees(h.axis_info[0].unit_conversion_factor)
    return geographic_jacobian(h, x * deg_per_unit, y * deg_per_unit)


def _map_where_defined(crs, x, y):
    """The local map of :func:`_local_map` at each point of a projected raster, NaN
    where the package has none: for every point when the CRS itself is refused,
    and for each point the map refuses (one near a pole, or outside the
    projection's domain). For the window extents of ``frame="grid"``, which need
    no map to compute the gradient."""
    nan = np.full(x.shape + (2, 2), np.nan)
    try:
        return _local_map(crs, "projected", x, y)
    except NotImplementedError as err:
        logger.info("sample_gradient(frame='grid'): window_x, window_y are NaN: %s", err)
        return nan
    except ValueError:
        pass
    # a refusal of the CRS itself is the same at every point: test the point nearest
    # the equator alone before splitting the points into halves
    h = horizontal_2d(crs)
    with np.errstate(invalid="ignore"):
        lat = np.abs(np.asarray(pyproj.Transformer.from_crs(
            h, h.geodetic_crs.to_2d(), always_xy=True).transform(x, y)[1], dtype="float64"))
    lat[~np.isfinite(lat)] = np.inf
    i = int(np.argmin(lat))
    try:
        _local_map(crs, "projected", x[i:i + 1], y[i:i + 1])
    except ValueError as err:
        logger.info("sample_gradient(frame='grid'): window_x, window_y are NaN: %s", err)
        return nan
    return _map_by_halves(crs, x, y)


def _map_by_halves(crs, x, y):
    try:
        return _local_map(crs, "projected", x, y)
    except ValueError:
        if x.size == 1:
            return np.full((1, 2, 2), np.nan)
    m = x.size // 2
    return np.concatenate([_map_by_halves(crs, x[:m], y[:m]), _map_by_halves(crs, x[m:], y[m:])])


def _height_factor(crs) -> float:
    """Meters per unit of the raster's heights (:func:`groundcontrol.assess.height_unit_factor`).
    A CRS with no height axis is taken as meters, and that is logged."""
    from groundcontrol.assess import height_unit_factor

    if crs is None or not any(a.direction.lower() in ("up", "down")
                              for a in pyproj.CRS.from_user_input(crs).axis_info):
        logger.info("sample_gradient: the raster's CRS has no height axis; heights are taken "
                    "as meters")
    return height_unit_factor(crs)


#: margin of the half-width rule. A window length that is nominally a half-integer
#: number of pixels then rounds up everywhere in a grid whose scale factor is within
#: 0.2 % of 1, as a rule in CRS units would.
EPS_K = 2e-3


def _ground_pixel(A, a, e):
    """Ground size in meters of one pixel along grid x and along grid y, from the
    map ``A`` (CRS units per ground meter): ``|a| |B[:, 0]|`` and ``|e| |B[:, 1]|``
    with ``B`` the inverse of ``A``."""
    Bi = np.linalg.inv(A)
    return abs(a) * np.hypot(Bi[:, 0, 0], Bi[:, 1, 0]), abs(e) * np.hypot(Bi[:, 0, 1], Bi[:, 1, 1])


def _half_width(length, g):
    """``max(1, floor(length / (2 g) (1 + EPS_K) + 0.5))``: half away from zero."""
    return np.maximum(1, np.floor(length / (2.0 * g) * (1.0 + EPS_K) + 0.5)).astype("int64")


def _gradient_size(length, k):
    if (length is None) == (k is None):
        raise ValueError("give exactly one of length and k")
    if k is not None:
        if not _real(k) or not np.isfinite(k) or int(k) != k or k < 1:
            raise ValueError(f"k must be one whole number of pixels, at least 1, got {k!r}")
        return None, int(k)
    if not _real(length) or not (np.isfinite(length) and length > 0):
        raise ValueError(f"length must be one positive finite number, got {length!r}")
    return float(length), None


def sample_gradient(r, x, y, *, points_crs, length=None, k=None, frame: str = "true",
                    min_valid_fraction: float = 1.0, block: int = 4096,
                    check_crs: bool = True, declared_crs=None) -> dict:
    """Terrain gradient, slope and aspect at each point, over a window of a stated size.

    For each point the gradient is that of the plane fitted, with Horn's
    weights, to a ``(2 ky + 1) x (2 kx + 1)`` pixel window centered on the pixel
    that CONTAINS the point (:func:`window_gradient`). The fitted plane has one
    gradient, so the point's position inside its pixel does not enter. Native
    resolution only: nothing is resampled.

    Give the window as ``length`` or as ``k``, never both. ``k`` is one whole
    number of pixels and sets ``kx = ky = k``. ``length`` is the distance the
    window should span. With ``frame="true"`` it is in ground meters and each
    axis gets its own half-width from the ground size of a pixel at the point,
    ``gx`` and ``gy``:
    ``kx = max(1, floor(length / (2 gx) * (1 + EPS_K) + 0.5))``, and the same
    for ``ky``. With ``frame="grid"`` the length and the pixel sizes are in CRS
    units. The rounding is half away from zero. ``EPS_K`` is 2e-3: a length
    that is nominally a half-integer number of pixels then rounds up anywhere
    in a grid whose scale factor is within 0.2 % of 1. The smallest window is
    3 x 3.

    By default the gradient is NaN unless every pixel of the window is valid.
    Nodata and pixels beyond the raster's edge are invalid. A point outside the
    raster gets NaN, ``count`` 0, ``kx = ky = 0``, and NaN window extents.

    ``min_valid_fraction`` in [0, 1] is the share of the window's pixels that
    must be valid; the default 1.0 is the full-window rule. Below 1, a window
    with missing pixels is fitted on the pixels present: the plane's three
    parameters are solved together, so the result is still exact on a plane,
    but on real terrain it is the gradient of the valid part of the window,
    which is no longer centered on the point. The gradient stays NaN where the
    valid pixels do not determine a plane. ``valid_fraction`` is returned, so a
    caller can see which gradients came from a partial window. Two things
    follow from the fit. The point's own pixel has weight 0, so below 1 a
    point on a void pixel can get a gradient from its neighbors. And there is
    no minimum count: at 0, three valid pixels that are not in one line are
    enough, and a gradient from so few pixels is as noisy as they are.

    ``frame="true"`` (the default) needs the raster's CRS. It returns the
    gradient on the ground, per meter toward true east and true north.
    ``frame="grid"`` returns the grid components only.

    Returns a dict of arrays, one value per point:

    - ``dzdx``, ``dzdy``: the gradient along the grid's +x and +y, in height
      units per CRS unit.
    - ``slope_grid``, ``aspect_grid``: slope and aspect in degrees from that
      gradient, with the height unit and the CRS linear unit both converted
      to meters. The aspect is the downhill direction, clockwise from GRID
      north, as ``gdaldem aspect`` reports it, and NaN on flat ground. On a
      raster with no CRS the gradient is used as it is, so the heights and the
      grid are taken to share a unit. They are left out on a geographic raster.
    - ``dzde``, ``dzdn``, ``slope_true``, ``aspect_true`` (``frame="true"``
      only): the gradient toward true east and north in meters per meter, and
      the slope and aspect from it. The aspect is measured from TRUE north.
      The map from the grid is :func:`groundcontrol.crs.grid_jacobian` at each
      point on a projected raster and :func:`groundcontrol.crs.geographic_jacobian`
      on a geographic one, so degree and foot rasters give the same ground
      gradient as meter rasters. On a grid with a scale factor or a meridian convergence the true
      and grid values differ: the aspects by the convergence, the slopes by
      the scale factor.
    - ``count``, ``valid_fraction``: the valid pixels in the window, and their
      share of its ``(2 ky + 1) (2 kx + 1)`` pixels.
    - ``constant``: True where the window has a valid pixel and every valid pixel
      holds the same value, whatever ``min_valid_fraction`` is. Such a window has
      gradient and slope exactly 0 and aspect NaN wherever a gradient is
      returned. In a lidar DEM it usually marks a hydro-flattened surface, an
      assigned level and not a measured one. A slope of exactly 0 is not the
      same test: on integer heights a window that is not constant can also sum
      to exactly 0.
    - ``kx``, ``ky``: the half-widths used.
    - ``window_x``, ``window_y``: the ground extent in meters of the pixels
      used, ``(2 kx + 1) gx`` and ``(2 ky + 1) gy``. They are always returned,
      and are NaN at a point where the package has no local map: on a raster
      with no CRS, and with ``frame="grid"`` where the CRS or the point has no
      map, such as a point very near a pole.

    With ``length``, a ``UserWarning`` is raised once per call where a window
    exceeds ``1.5 * (1 + EPS_K)`` times the request, compared in the units of
    the request. The window then spans more ground than asked, and
    ``window_x``, ``window_y`` say how much.

    ``x``, ``y`` are 1-D arrays in ``points_crs``, checked against the
    raster's CRS as in :func:`sample_points`.
    """
    x, y = _xy_arrays(x, y)
    length, k = _gradient_size(length, k)
    mvf = float(min_valid_fraction)
    if not 0.0 <= mvf <= 1.0:
        raise ValueError(f"min_valid_fraction must be in [0, 1], got {min_valid_fraction!r}")
    grid = _open_checked(r, points_crs, check_crs, declared_crs)
    n = x.size
    vfo = np.zeros(n)
    const = np.zeros(n, dtype=bool)
    gxo = np.full(n, np.nan)
    gyo = np.full(n, np.nan)
    count = np.zeros(n, dtype="int64")
    kx = np.zeros(n, dtype="int64")
    ky = np.zeros(n, dtype="int64")
    wx = np.full(n, np.nan)
    wy = np.full(n, np.nan)
    try:
        kind = _check_frame(frame, grid.crs)
        row, col, _, _, inb = grid.index(x, y)
        pin = np.where(inb)[0]
        A = None
        if pin.size and kind != "none":
            if frame == "true":
                A = _local_map(grid.crs, kind, x[pin], y[pin])
            else:
                A = _map_where_defined(grid.crs, x[pin], y[pin])
        if A is not None:
            gpx, gpy = _ground_pixel(A, grid.a, grid.e)
        if k is not None:
            kx[pin] = k
            ky[pin] = k
        elif frame == "true":
            if pin.size:                    # gpx, gpy exist only with a point inside
                kx[pin] = _half_width(length, gpx)
                ky[pin] = _half_width(length, gpy)
        else:
            kx[pin] = _half_width(length, abs(grid.a))
            ky[pin] = _half_width(length, abs(grid.e))
        if A is not None:
            wx[pin] = (2 * kx[pin] + 1) * gpx
            wy[pin] = (2 * ky[pin] + 1) * gpy
        if length is not None and pin.size:
            limit = 1.5 * (1.0 + EPS_K) * length
            if frame == "true":
                ext = np.maximum(wx[pin], wy[pin])
            else:
                ext = np.maximum((2 * kx[pin] + 1) * abs(grid.a), (2 * ky[pin] + 1) * abs(grid.e))
            over = ext > limit
            if over.any():
                unit = "m" if frame == "true" else "CRS units"
                warnings.warn(
                    f"sample_gradient: at {int(over.sum())} of {pin.size} points the window "
                    f"spans up to {ext.max():.6g} {unit}, more than 1.5 times the requested "
                    f"length {length:g} {unit}; the gradient is over the window_x, window_y "
                    "returned", UserWarning, stacklevel=2)
        for kxv, kyv in sorted(set(zip(kx[pin].tolist(), ky[pin].tolist()))):
            sel = pin[(kx[pin] == kxv) & (ky[pin] == kyv)]
            for idx, Z in _gather(grid, row, col, sel, kxv, kyv, block):
                g_x, g_y, c, flat = _window_gradient(Z, grid.a, grid.e)
                npx = Z.shape[1] * Z.shape[2]
                # the fraction itself against the threshold, as sample_kernel does; c / npx
                # is exactly 1.0 only for a full window, so the default keeps exactly those
                keep = c / npx >= mvf
                gxo[idx] = np.where(keep, g_x, np.nan)
                gyo[idx] = np.where(keep, g_y, np.nan)
                count[idx] = c
                vfo[idx] = c / npx
                const[idx] = flat
    finally:
        grid.close()
    out = {"dzdx": gxo, "dzdy": gyo}
    hf = 1.0 if kind == "none" else _height_factor(
        declared_crs if declared_crs is not None else grid.crs)
    if kind != "geographic":
        m_per_unit = (1.0 if kind == "none"
                      else float(horizontal_2d(grid.crs).axis_info[0].unit_conversion_factor))
        out["slope_grid"], out["aspect_grid"] = _slope_aspect(gxo * hf / m_per_unit,
                                                              gyo * hf / m_per_unit)
    if frame == "true":
        ge = np.full(n, np.nan)
        gn = np.full(n, np.nan)
        if pin.size:
            # a gradient maps with the transpose of the vector map (as
            # crs.grid_to_enu_gradient does): dz/d(east, north) = A^T (dz/dx, dz/dy)
            ge[pin] = (A[:, 0, 0] * gxo[pin] + A[:, 1, 0] * gyo[pin]) * hf
            gn[pin] = (A[:, 0, 1] * gxo[pin] + A[:, 1, 1] * gyo[pin]) * hf
        out["dzde"], out["dzdn"] = ge, gn
        out["slope_true"], out["aspect_true"] = _slope_aspect(ge, gn)
    out["count"] = count
    out["valid_fraction"] = vfo
    out["constant"] = const
    out["kx"] = kx
    out["ky"] = ky
    out["window_x"] = wx
    out["window_y"] = wy
    return out


# ---------------------------------------------------------------------------
# sample_kernel: statistics over a rectangle or an ellipse of stated size
# ---------------------------------------------------------------------------

#: memory per window pixel of the kernel weights and statistics (corner arrays,
#: clipping and the sort of the median)
_KERNEL_PX_BYTES = 320


def _per_point(name, v, n):
    a = np.asarray(v, dtype="float64")
    if a.ndim == 0:
        return np.full(n, float(a))
    if a.shape != (n,):
        raise ValueError(f"{name} must be a scalar or one value per point ({n}), got shape "
                         f"{a.shape}")
    return a.copy()


def _kernel_args(n, finite, shape, length, width, azimuth, min_valid_fraction):
    if shape not in KERNEL_SHAPES:
        raise ValueError(f"shape must be one of {KERNEL_SHAPES}, got {shape!r}")
    L = _per_point("length", length, n)
    W = _per_point("width", width, n)
    # like the azimuth, the sizes are read only at points with finite coordinates
    for name, v in (("length", L), ("width", W)):
        if not (np.isfinite(v[finite]) & (v[finite] > 0)).all():
            raise ValueError(f"{name} must be finite and > 0 at every point with finite "
                             "coordinates")
    disc = (shape == "ellipse") & (L == W)
    if azimuth is None:
        if not disc[finite].all():
            raise ValueError("azimuth is required for a rectangle and for an ellipse whose "
                             "length and width differ")
        az = np.zeros(n)
    else:
        az = _per_point("azimuth", azimuth, n)
        if not np.isfinite(az[finite]).all():
            raise ValueError("azimuth must be finite at every point with finite coordinates")
    # a disc has no direction: its weights do not depend on the azimuth given
    az = np.where(disc, 0.0, az)
    mvf = float(min_valid_fraction)
    if not 0.0 <= mvf <= 1.0:
        raise ValueError(f"min_valid_fraction must be in [0, 1], got {min_valid_fraction!r}")
    return L, W, az, mvf


def sample_kernel(r, x, y, *, points_crs, shape, length, width, azimuth=None,
                  stats=("mean",), min_valid_fraction: float = 1.0, frame: str = "true",
                  block: int = 4096, check_crs: bool = True, declared_crs=None,
                  height_kind=None, allow_vertical_mismatch: bool = False) -> dict:
    """Statistics of the raster over a rectangle or an ellipse centered on each point.

    ``shape`` is ``"rectangle"`` (``length`` x ``width``) or ``"ellipse"`` (full
    axes ``length`` and ``width``); a disc is an ellipse with ``length == width``.
    ``length`` lies along ``azimuth``, in degrees clockwise from true north with
    ``frame="true"`` and from grid +y with ``frame="grid"``. The azimuth is
    required except for a disc, and is reduced modulo 180 degrees. ``length``,
    ``width`` and ``azimuth`` are scalars or one value per point. They must be
    valid at every point with finite coordinates, and are not read at the
    other points. With ``frame="true"`` (the default) lengths are ground meters and the kernel is
    mapped into the grid at each point by :func:`groundcontrol.crs.grid_jacobian`
    or :func:`groundcontrol.crs.geographic_jacobian`; this needs the raster's CRS.
    With ``frame="grid"`` lengths are CRS units; it is refused on a geographic
    raster.

    Each pixel's weight is the exact fraction of its area inside the kernel. A
    weight under 1e-6 of the kernel's largest is set to 0. The kernel never
    grows to reach a pixel center, so a kernel smaller than a pixel takes the 1
    to 4 pixels it overlaps. Native resolution only: nothing is resampled.

    Returns a dict of arrays, one value per point:

    - ``count``: valid pixels with positive weight.
    - ``valid_fraction``: exactly 1.0 when no pixel with positive weight is
      invalid. Otherwise the weight of the valid pixels over the weight of all,
      below 1, and 0.0 with no valid pixel. Nodata, non-finite values, a
      file's mask band and pixels beyond the raster's edge are invalid.
    - ``off_x``, ``off_y``: the weighted mean of the valid pixel centers minus
      the point, along grid +x and +y in CRS units. ``mean - dzdx off_x - dzdy
      off_y`` corrects a mean to the point on a plane, with ``dzdx``, ``dzdy``
      from :func:`sample_gradient`. The offsets are never applied here.
    - one array per name in ``stats``, from ``"mean"``, ``"median"``,
      ``"stdev"``, ``"nmad"``, ``"min"``, ``"max"``: weighted, with ``stdev``
      the population form, ``nmad`` 1.4826 times the weighted median absolute
      deviation, and ``min``, ``max`` unweighted. A statistic is NaN unless
      ``count >= 1`` and ``valid_fraction >= min_valid_fraction``. The default
      1.0 returns full kernels only.

    A point outside the raster, or with non-finite coordinates, gets ``count``
    0, ``valid_fraction`` 0.0 and NaN. ``x``, ``y`` are 1-D arrays in
    ``points_crs``, checked against the raster's CRS as in :func:`sample_points`.
    """
    x, y = _xy_arrays(x, y)
    n = x.size
    stats = _check_stats(stats)
    L, Wd, az, mvf = _kernel_args(n, np.isfinite(x) & np.isfinite(y), shape, length, width,
                                  azimuth, min_valid_fraction)
    grid = _open_checked(r, points_crs, check_crs, declared_crs, height_kind,
                         allow_vertical_mismatch)
    try:
        return _kernel_core(grid, x, y, shape, L, Wd, az, stats, mvf, frame, block)
    finally:
        grid.close()


def _kernel_core(grid, x, y, shape, L, Wd, az, stats, mvf, frame, block, radius=False):
    """:func:`sample_kernel` on an open, checked grid with validated arguments.
    ``radius``: called by the radius mode of :func:`sample_raster`."""
    n = x.size
    out = {"count": np.zeros(n, dtype="int64"), "valid_fraction": np.zeros(n),
           "off_x": np.full(n, np.nan), "off_y": np.full(n, np.nan)}
    for name in stats:
        out[name] = np.full(n, np.nan)
    kind = _check_frame(frame, grid.crs, radius)
    row, col, du, dv, inb = grid.index(x, y)
    pin = np.where(inb)[0]
    if not pin.size:
        return out
    if frame == "true":
        A = _local_map(grid.crs, kind, x[pin], y[pin], radius)
    else:
        A = np.broadcast_to(np.eye(2), (pin.size, 2, 2))
    G = A / np.array([grid.a, grid.e])[None, :, None]
    Bk = _kernel_frame(G, L[pin], Wd[pin], az[pin])
    kc, kr = _kernel_reach(Bk, shape)
    pos = np.full(n, -1)
    pos[pin] = np.arange(pin.size)
    for kcv, krv in sorted(set(zip(kc.tolist(), kr.tolist()))):
        sel = pin[(kc == kcv) & (kr == krv)]
        for idx, Z in _gather(grid, row, col, sel, kcv, krv, block, _KERNEL_PX_BYTES):
            w = _floor_weights(_kernel_weights(du[idx], dv[idx], Bk[pos[idx]], shape,
                                               kcv, krv))
            m = len(idx)
            jc = np.arange(-kcv, kcv + 1)[None, None, :] + 0.5 - du[idx][:, None, None]
            ir = np.arange(-krv, krv + 1)[None, :, None] + 0.5 - dv[idx][:, None, None]
            dx = np.broadcast_to(jc * grid.a, w.shape).reshape(m, -1)
            dy = np.broadcast_to(ir * grid.e, w.shape).reshape(m, -1)
            res = _kernel_stats(Z.reshape(m, -1), w.reshape(m, -1), stats, mvf, dx, dy)
            for key, v in res.items():
                out[key][idx] = v
    return out
