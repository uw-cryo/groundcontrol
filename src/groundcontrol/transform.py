"""Coordinate conversion with one route selection rule and one record.

This module converts heights between vertical references, and positions
between reference frames, for arrays of coordinates. It selects one PROJ
operation by a stated rule, refuses where the rule cannot be met, and returns
a record of what it did with every result.

Helpers shared with the rest of the package (operation names, the dynamic
frame test, ellipsoid and ENU arithmetic) come from :mod:`groundcontrol.crs`.

Public functions:

``select_route``
    Pick one operation between two CRSs over an area, or raise.
``height_offset``
    Meters to add to heights to take them from one vertical reference to
    another, at fixed horizontal positions.
``frame_shift``
    East, north and up displacement of points between two reference frames
    at a coordinate epoch.
``transform_xyz``
    Convert coordinate arrays between two CRSs.
``transform_record``
    Build the record of one conversion.
``vertical_of``, ``height_crs``
    Read the vertical reference a CRS declares, and build the CRS of a
    horizontal CRS with a stated vertical reference.
``frame_kind``, ``on_frame``, ``ellipsoid_difference``
    Say whether a CRS names a realization, an ensemble or a generic datum,
    and label coordinates on another frame without converting them.

Rules. A requested conversion raises :class:`TransformRefused` (a subclass
names the reason) and returns nothing when:

1. No operation exists without a ballpark step.
2. A grid file is missing and may not be fetched, or the fetch fails.
3. PROJ states no accuracy for an operation that changes a datum.
4. The stated accuracy of the selected operation is worse than
   ``max_accuracy_m``, or equals it for an operation that changes the datum
   and no coordinate.
5. Operations of similar stated accuracy disagree at the probe point.
6. The area of the coordinates is outside the operation's area of use.
7. A height conversion would move positions.
8. A coordinate is outside a grid, or a result is not finite.
9. Two different vertical references produce no height change anywhere.
10. A time-dependent operation is given no coordinate epoch.
11. Heights are not in meters, positive up.
12. A vertical datum is paired with a frame other than the one its height
    grid is defined on, in a height offset or in a compound CRS. PROJ's
    route for that case leaves out the difference in ellipsoidal height
    between the two frames.

Grid files. A grid that a needed operation lacks is fetched whole over HTTP
into the PROJ user data directory, and its size and SHA-256 are recorded. The
fetch is refused when the environment variable ``PROJ_NETWORK`` is set to a
value that turns the PROJ network off, and when ``fetch="never"`` is passed.
When the PROJ network is already enabled in the process, PROJ reads grids
remotely and the record says so, with no size or checksum. ``fetch="never"``
refuses a route whose grid is not a local file.
"""
from __future__ import annotations

import hashlib
import logging
import math
import os
import re
import tempfile
import urllib.request
import warnings
from importlib import metadata as _metadata

import numpy as np
import pyproj
from pyproj import CRS, Transformer

from .crs import (_AXIS_SUFFIX, _LEG_SEP, _ellipsoid_params, _geodetic_to_ecef, _has_operations,
                  _required_names, _vertical_member, ecef_to_enu, is_dynamic_frame)
from pyproj.aoi import AreaOfInterest
from pyproj.crs import CompoundCRS
from pyproj.exceptions import ProjError
from pyproj.transformer import TransformerGroup

logger = logging.getLogger(__name__)
logger.addHandler(logging.NullHandler())

__all__ = [
    "AmbiguousRouteError", "EpochRequiredError", "FrameMismatchError", "MissingGridError",
    "MovesPositionsError",
    "NoRouteError", "NotConvertedError", "OutsideAreaError", "OutsideGridError",
    "TransformRefused", "UnknownAccuracyError", "UnvalidatedRouteWarning", "WeakRouteError",
    "anchor_epoch", "ellipsoid_difference", "epoch_array", "frame_kind", "frame_shift", "height_crs", "height_offset",
    "on_frame", "select_route", "transform_record", "transform_xyz", "vertical_of",
]

#: a route whose stated accuracy (m) is worse than this is refused
MAX_ACCURACY_M = 1.0
#: routes whose stated accuracy is within this of the best are compared (m)
ACCURACY_TOLERANCE_M = 0.05
#: largest disagreement at the probe point between compared routes (m)
AMBIGUITY_THRESHOLD_M = 0.01
#: largest horizontal movement a height conversion may cause (m)
MAX_POSITION_SHIFT_M = 1e-3

_NOT_CONVERTED = " The coordinates were not converted."


def anchor_epoch(crs) -> float | None:
    """The anchor epoch of a static datum, as a decimal year, or None.

    A static datum tied to a global frame at one date states that date as
    its anchor epoch (2010.0 for NAD83(2011) in EPSG). It is a property of
    the datum definition, not a statement about a dataset: published
    coordinates may be at another epoch (NAD83(CSRS) products carry epochs
    that differ by province). None means the CRS definition states
    no anchor epoch (WGS 84, NAD83(CORS96) and many others, and any PROJ
    database too old to carry the field); it is never guessed. A CRS read
    back from a file often names the datum without the epoch; the epoch is
    then taken from the EPSG registry entry for that datum, found by its
    code or its exact name. The frame
    reference epoch of a dynamic frame (2010.0 for ITRF2014) is not an anchor
    epoch and is not returned: coordinates in a dynamic frame carry their own
    epoch.
    """
    geod = _crs(crs).geodetic_crs
    if geod is None:
        return None
    datum = geod.to_json_dict().get("datum") or {}
    value = datum.get("anchor_epoch")
    if value is None:
        value = _registry_anchor_epoch(datum)
    return None if value is None else float(value)


def _registry_anchor_epoch(datum: dict):
    """The anchor epoch the EPSG registry holds for a datum that does not state one."""
    found = _registry_datum(datum)
    return None if found is None else found.to_json_dict().get("anchor_epoch")


def _registry_datum(datum: dict):
    """The EPSG registry entry of a datum given as PROJJSON, or None.

    A CRS read back from a file (GeoTIFF keys, older WKT) names its datum
    but drops properties of it (the anchor epoch, the dynamic flag). The
    datum is found by its EPSG code when the definition carries one, else by
    its exact registry name on the same ellipsoid. A name that only
    resembles a registry name finds nothing.
    """
    from pyproj.crs import Datum
    from pyproj.exceptions import CRSError

    found = None
    ident = datum.get("id") or {}
    raw = str(datum.get("name") or "")
    name = raw.strip()
    try:
        if str(ident.get("authority", "")).upper() == "EPSG" and ident.get("code") is not None:
            found = Datum.from_authority("EPSG", ident["code"])
        elif name:
            # a registry name may end in a space, and the lookup then needs it as written
            for query in dict.fromkeys((raw, name)):
                try:
                    found = Datum.from_name(query, auth_name="EPSG")
                    break
                except CRSError:
                    continue
            if found is None:
                return None
            if found.name.strip().lower() != name.lower():      # the lookup is approximate
                return None
    except CRSError:
        return None
    if found is None:
        return None
    mine = (datum.get("ellipsoid") or {}).get("name")
    theirs = found.ellipsoid.name if found.ellipsoid is not None else None
    if mine is not None and theirs is not None and str(mine).strip().lower() != theirs.lower():
        return None
    return found


def _is_dynamic(crs: CRS) -> bool:
    """True when the frame of ``crs`` is dynamic: its coordinates need an epoch.

    The datum's own frame reference epoch decides when the definition states
    one. A CRS read back from a file loses it, and
    :func:`groundcontrol.crs.is_dynamic_frame` then decides by the datum's
    identity. Where that rests on the name alone (ITRF, ETRF in the name),
    the EPSG registry entry of the same exact name has the last word: a
    static datum named after the frame it is tied to (``CSRN epoch 2025.0
    (ITRF2020)``, ``ETRS89-IRE [ETRF2000]``) is static.
    """
    geod = crs.geodetic_crs
    if geod is None:
        return False
    try:
        datum = geod.datum.to_json_dict()
    except Exception:  # a datum pyproj cannot serialize is treated as static
        return False
    if "frame_reference_epoch" in datum:
        return True
    if not is_dynamic_frame(crs):
        return False
    found = _registry_datum(datum)
    return True if found is None else "frame_reference_epoch" in found.to_json_dict()


class TransformRefused(RuntimeError):
    """A requested conversion was not done. ``diag`` holds the selection details."""

    def __init__(self, message: str, diag: dict | None = None):
        super().__init__(message + _NOT_CONVERTED)
        self.diag = diag or {}


class NoRouteError(TransformRefused):
    """No operation without a ballpark step, or none that meets the request."""


class MissingGridError(TransformRefused):
    """A grid file is missing and was not fetched."""


class UnknownAccuracyError(TransformRefused):
    """PROJ states no accuracy for an operation that changes a datum."""


class WeakRouteError(TransformRefused):
    """The selected operation's stated accuracy is worse than the limit."""


class AmbiguousRouteError(TransformRefused):
    """Operations of similar stated accuracy disagree."""


class OutsideAreaError(TransformRefused):
    """The coordinates are outside the operation's area of use."""


class MovesPositionsError(TransformRefused):
    """A height conversion would move horizontal positions."""


class OutsideGridError(TransformRefused):
    """A coordinate is outside a grid."""


class NotConvertedError(TransformRefused):
    """A result is not finite, or two different vertical references gave no change."""


class FrameMismatchError(TransformRefused):
    """A height offset was asked on a frame other than the height grid's own."""


class EpochRequiredError(TransformRefused):
    """A time-dependent operation was given no coordinate epoch."""


# ---------------------------------------------------------------------------
# CRS helpers
# ---------------------------------------------------------------------------

class UnvalidatedRouteWarning(UserWarning):
    """The selected route is not one of the checked routes of the lookup.

    The conversion is still done. ``warnings.simplefilter("error",
    UnvalidatedRouteWarning)`` turns the warning into an error for a caller
    that accepts checked routes only.
    """


def _crs(x) -> CRS:
    return x if isinstance(x, CRS) else CRS.from_user_input(x)


def _horizontal(crs: CRS) -> CRS:
    """The horizontal 2D part of a CRS. A vertical or geocentric CRS has none and raises."""
    if crs.is_geocentric:
        raise ValueError(f"{crs.name!r} is geocentric (X, Y, Z) and has no horizontal part")
    if crs.is_compound:
        return crs.sub_crs_list[0].to_2d()
    if crs.is_vertical:
        raise ValueError(f"{crs.name!r} is a vertical CRS and has no horizontal part")
    return crs.to_2d()


def _datum_name(crs: CRS) -> str:
    g = crs.geodetic_crs
    return g.datum.name if g is not None else ""


def _same_datum(a: CRS, b: CRS) -> bool:
    """One geodetic datum on both sides, by name. An unknown datum is never the same.

    A datum ensemble read back from a file loses the word "ensemble" in its
    name, so that word is not compared.
    """
    na, nb = (_datum_name(c).removesuffix(" ensemble").strip().lower() for c in (a, b))
    return bool(na) and na == nb and "unknown" not in na


#: datums that name no single realization, by name with " ensemble" removed. A file
#: header drops the word "ensemble", so the names are matched without it.
_ENSEMBLE_NAMES = ("world geodetic system 1984", "european terrestrial reference system 1989")
#: bare NAD83 (EPSG datum 6269): the label covers NAD83(1986) through NAD83(2011) in use
_GENERIC_NAMES = ("north american datum 1983", "nad83")


def frame_kind(crs) -> str:
    """Whether the horizontal datum of a CRS names one realization.

    Returns ``"realization"``, ``"ensemble"`` or ``"generic"``. A compound,
    3D or projected CRS is classified by its horizontal datum.

    - ``"ensemble"``: a datum ensemble, such as WGS 84 (EPSG:4326) or ETRS89
      (EPSG:4258). Its members differ by up to meters.
    - ``"generic"``: bare NAD83 (EPSG:4269 and the projections on it), whose
      label is used for every realization from NAD83(1986) to NAD83(2011),
      and a datum with no name of its own (a PROJ string with an ellipsoid
      only).
    - ``"realization"``: anything else, such as NAD83(2011), ITRF2014 or
      WGS 84 (G2139).

    A conversion from an ensemble or a generic datum is between frames that
    the CRS does not pin down, so a caller may prefer to treat such a side as
    undeclared.
    """
    c = _crs(crs)
    g = c.geodetic_crs
    if g is None:
        raise ValueError(f"{c.name!r} has no geodetic datum")
    try:
        ensemble = "datum_ensemble" in g.to_json_dict()
    except Exception:
        ensemble = False
    name = _datum_name(c).strip().lower()
    if ensemble or name.removesuffix(" ensemble") in _ENSEMBLE_NAMES:
        return "ensemble"
    if not name or "unknown" in name or name in _GENERIC_NAMES:
        return "generic"
    return "realization"


def ellipsoid_difference(a, b) -> dict:
    """How the ellipsoids of two CRSs differ.

    Returns ``{"a", "b", "semi_major_m", "inverse_flattening", "semi_minor_m",
    "same_for_labels"}``: the two ellipsoid names, ``b`` minus ``a`` for each
    parameter, and whether :func:`on_frame` accepts the pair. GRS 1980 and
    WGS 84 share a semi-major axis and differ by 0.1 mm in the semi-minor
    axis.
    """
    ea, eb = _crs(a).ellipsoid, _crs(b).ellipsoid
    if ea is None or eb is None:
        raise ValueError("both CRSs must have an ellipsoid")
    da = float(eb.semi_major_metre - ea.semi_major_metre)
    dinv = float((eb.inverse_flattening or 0.0) - (ea.inverse_flattening or 0.0))
    db = float(eb.semi_minor_metre - ea.semi_minor_metre)
    return {"a": ea.name, "b": eb.name, "semi_major_m": da, "inverse_flattening": dinv,
            "semi_minor_m": db, "same_for_labels": da == 0.0 and abs(db) <= 1e-3}


def on_frame(crs, frame_crs) -> CRS:
    """The horizontal CRS of ``crs`` with its datum replaced by that of ``frame_crs``.

    The projection and axes of ``crs`` are kept, so coordinate values keep
    their meaning as a map position; a geographic ``crs`` gives the 2D
    geographic CRS of the frame. Nothing is converted: this is the label for
    coordinates that the caller states are already in that frame, for example
    after applying :func:`frame_shift` to them.

    The two ellipsoids must share a semi-major axis and agree in the
    semi-minor axis to 1 mm (GRS 1980 against WGS 84 differs by 0.1 mm).
    Otherwise the same projected numbers mean different positions and
    ``ValueError`` is raised. :func:`ellipsoid_difference` gives the
    difference that was accepted.
    """
    h, f = _horizontal(_crs(crs)), _horizontal(_crs(frame_crs))
    g = f.geodetic_crs.to_2d()
    diff = ellipsoid_difference(h, g)
    if not diff["same_for_labels"]:
        raise ValueError(
            f"{h.name!r} is on the {diff['a']} ellipsoid and {g.name!r} on {diff['b']} "
            f"(semi-major axis differs by {diff['semi_major_m']:g} m, semi-minor by "
            f"{diff['semi_minor_m']:g} m): the same projected coordinates would be different "
            "positions. Convert the coordinates; they cannot be relabeled.")
    if h.is_geographic:
        return g
    from pyproj.crs import ProjectedCRS
    return ProjectedCRS(conversion=h.coordinate_operation, geodetic_crs=g,
                        cartesian_cs=h.coordinate_system,
                        name=f"{g.name} / {h.coordinate_operation.name}")


def _vertical_name(crs: CRS) -> str | None:
    v = _vertical_member(crs)
    return v.datum.name if v is not None else None


def _changes_datum(src: CRS, dst: CRS) -> bool:
    return _datum_name(src) != _datum_name(dst) or _vertical_name(src) != _vertical_name(dst)


def _check_height_axis(crs: CRS, label: str) -> None:
    """Heights must be meters, positive up (rule 11)."""
    v = _vertical_member(crs)
    axes = v.axis_info if v is not None else [a for a in crs.axis_info if a.direction in
                                               ("up", "down")]
    for a in axes:
        if a.direction != "up" or abs(a.unit_conversion_factor - 1.0) > 1e-12:
            raise TransformRefused(
                f"{label} heights are in {a.unit_name!r}, direction {a.direction!r}. This module "
                "converts heights in meters, positive up. Convert the unit first.")


def _require_3d(crs: CRS, label: str) -> None:
    """A CRS for point conversion carries a height axis and is not geocentric."""
    if crs.is_geocentric:
        raise ValueError(
            f"{label} {crs.name!r} is geocentric (X, Y, Z). Give a geographic or projected 3D "
            "CRS, or a compound CRS.")
    if len(crs.axis_info) != 3:
        raise ValueError(
            f"{label} {crs.name!r} has no height axis, so PROJ would pass heights through "
            "unconverted. State the vertical reference: a compound CRS for a vertical datum, or "
            "the 3D form of the CRS (CRS.to_3d()) for heights above its ellipsoid.")
    _check_height_axis(crs, label)


#: PROJ steps that change the reference frame of a position. ``geogoffset``
#: is left out: PROJ also writes a constant height offset with it. The
#: registered longitude and latitude offsets are stated at 12 m or worse.
_FRAME_STEPS = ("helmert", "cart", "xyzgridshift", "molodensky", "molobadekas", "deformation",
                "defmodel", "tinshift", "affine", "topocentric")


#: PROJ steps that shift coordinates by a grid or a constant
_SHIFT_STEPS = ("gridshift", "hgridshift", "vgridshift", "geogoffset", "vertoffset")


def _grid_step_is_horizontal(words: list[str], probe) -> bool:
    """Whether one ``gridshift`` step leaves the height alone at the probe point.

    PROJ writes ``no_z_transform`` where it uses a 3D grid for longitude and
    latitude only. A grid with no height band carries no such word, so the
    step is run alone at the probe point: a height that comes back exactly
    unchanged is taken as a horizontal grid. With no probe point the step is
    counted as one that may change heights.
    """
    if "no_z_transform" in words:
        return True
    if probe is None:
        return False
    pipe = ("proj=pipeline step proj=unitconvert xy_in=deg xy_out=rad step " + " ".join(words)
            + " step proj=unitconvert xy_in=rad xy_out=deg")
    try:
        z = Transformer.from_pipeline(pipe).transform(probe[0], probe[1], 0.0)[2]
    except Exception:       # a step that cannot be run alone is not shown to be horizontal
        return False
    return z == 0.0


def _frame_steps(definition: str, probe=None) -> tuple[list[str], list[str]]:
    """Frame-changing steps of a pipeline, by PROJ step name.

    Returns ``(with_height, horizontal)``. The first list holds steps that
    can change a height (a Helmert, a 3D grid). The second holds steps that
    move longitude and latitude only (``hgridshift``, and ``gridshift`` used
    without its height band): a height passes through them unchanged.
    ``probe`` is a (longitude, latitude) at which a ``gridshift`` is tried.
    """
    with_height, horizontal = set(), set()
    for step in (definition or "").replace("+", " ").split(" step "):
        words = step.split()
        name = next((w[5:] for w in words if w.startswith("proj=")), None)
        if name in _FRAME_STEPS:
            with_height.add(name)
        elif name == "hgridshift":
            horizontal.add(name)
        elif name == "gridshift":
            (horizontal if _grid_step_is_horizontal(words, probe) else with_height).add(name)
    return sorted(with_height), sorted(horizontal)


def _transformer_group(src: CRS, dst: CRS, bounds, **kwargs):
    """PROJ's candidate operations over an area, ballpark operations excluded.

    pyproj raises a bare ``IndexError`` for some pairs PROJ cannot relate
    (SIRGAS 2000 to ITRF2014 is one). That is a refusal with a reason here.
    """
    try:
        return TransformerGroup(src, dst, area_of_interest=AreaOfInterest(*bounds),
                                allow_ballpark=False, always_xy=True, **kwargs)
    except (IndexError, ProjError) as exc:
        raise NoRouteError(
            f"PROJ could not build the list of candidate operations {src.name!r} -> "
            f"{dst.name!r} over {tuple(bounds)} ({type(exc).__name__}: {exc}). Convert through "
            "a frame that PROJ relates to both.",
            {"source_crs": src.name, "target_crs": dst.name,
             "aoi_bounds_4326": list(bounds)}) from exc


def _check_own_frame(crs: CRS, bounds, label: str,
                     allow_unknown_accuracy: bool = False) -> bool:
    """A compound CRS must pair its vertical datum with the frame of the height grid.

    The test: of PROJ's operations from the compound CRS to ellipsoidal
    heights on the CRS's own frame, one with the best stated accuracy has no
    frame-changing step. Where the best operation changes frame and changes
    back, the vertical datum is realized on another frame, and PROJ's routes
    from this CRS can drop the height difference between the two frames. A
    weaker frame-free operation does not count: PROJ relates a frame to the
    WGS 84 ensemble by a null step stated at meters. The test does not
    depend on the caller's accuracy limit.

    A step that moves longitude and latitude only is allowed: NAVD88 on
    NAD83(1986) reaches its geoid through horizontal grids to a later NAD83
    realization, and the height passes through them unchanged. The return
    value is True in that case. The ellipsoidal height is then that of the
    grid's frame, not of the CRS's own, which the caller must not ask for.
    """
    if not crs.is_compound or _vertical_member(crs) is None:
        return False
    h = _horizontal(crs)
    tg = _transformer_group(crs, h.to_3d(), bounds)
    known = [a for a in (_accuracy(t) for t in tg.transformers) if a is not None]
    probe = (0.5 * (bounds[0] + bounds[2]), 0.5 * (bounds[1] + bounds[3]))
    for t in tg.transformers:
        acc = _accuracy(t)
        good = (acc <= min(known) + 1e-9) if acc is not None else (
            allow_unknown_accuracy and not known)
        if good:
            with_height, horizontal = _frame_steps(t.definition, probe)
            if not with_height:
                return bool(horizontal)
    diag = {"source_crs": crs.name, "aoi_bounds_4326": list(bounds)}
    missing = sorted({g.short_name for op in tg.unavailable_operations for g in op.grids
                      if not g.available})
    if not tg.transformers and missing:
        raise MissingGridError(
            f"{label} {crs.name!r}: whether {_vertical_member(crs).name!r} belongs with the "
            f"frame {h.name!r} cannot be checked, because grid file(s) {missing} are not "
            "installed. " + _remedy(missing), diag)
    names = [(t.description, _accuracy(t)) for t in tg.transformers][:3]
    raise FrameMismatchError(
        f"{label} {crs.name!r} pairs {_vertical_member(crs).name!r} with the frame {h.name!r}. "
        "PROJ's most accurate operation from that vertical datum to ellipsoidal heights on that "
        "frame goes through a change of frame, or states no accuracy. Operations here, with "
        f"stated accuracy: {names}; not installed: "
        f"{missing}. Where the height grid is defined on another frame, PROJ's routes from this "
        "CRS can leave out the difference in ellipsoidal height between the two frames, so the "
        "conversion is refused. Declare the compound CRS on the grid's own frame (NAVD88 with "
        "NAD83(2011), EGM2008 with WGS 84), with the positions converted to that frame.", diag)


def _unit_m(crs2d: CRS) -> float | None:
    """Meters per unit of a projected CRS's axes, None for a geographic CRS."""
    if crs2d.is_geographic:
        return None
    return float(crs2d.axis_info[0].unit_conversion_factor)


def _horizontal_distance_m(crs2d: CRS, x0, y0, x1, y1):
    """Distance in meters between positions of one 2D CRS."""
    f = _unit_m(crs2d)
    if f is None:
        _, _, d = crs2d.get_geod().inv(x0, y0, x1, y1)
        return np.abs(np.asarray(d, dtype="float64"))
    return f * np.hypot(np.asarray(x1, dtype="float64") - x0, np.asarray(y1, dtype="float64") - y0)


def _bounds_4326(x, y, crs2d: CRS) -> tuple[float, float, float, float]:
    """(west, south, east, north) in degrees of the finite positions.

    Longitude and latitude are those of the CRS's own geodetic datum. The
    difference from WGS 84 is meters, which does not matter for selecting an
    operation by area. A longitude outside -180 to 180 (the 0 to 360 branch)
    is wrapped into it for the area only.
    """
    x = np.asarray(x, dtype="float64").ravel()
    y = np.asarray(y, dtype="float64").ravel()
    ok = np.isfinite(x) & np.isfinite(y)
    if not ok.any():
        raise ValueError("no finite position to convert")
    if crs2d.is_geographic:
        lon, lat = x[ok], y[ok]
    else:
        to_ll = Transformer.from_crs(crs2d, crs2d.geodetic_crs, always_xy=True)
        lon, lat = to_ll.transform(x[ok], y[ok])
        lon, lat = np.asarray(lon), np.asarray(lat)
    good = np.isfinite(lon) & np.isfinite(lat)
    if not good.any():
        raise ValueError(f"no position has a longitude and latitude in {crs2d.name!r}")
    lon, lat = lon[good], lat[good]
    # a projected point on the 180 degree meridian comes back a rounding step past it
    lon = np.where(np.abs(np.abs(lon) - 180.0) < 1e-9, np.sign(lon) * 180.0, lon)
    if (np.abs(lon) > 180.0).any():
        # the 0 to 360 branch (or another turn): every longitude is wrapped, so that 180
        # itself lands beside 190 and not half a turn away from it
        lon = (lon + 180.0) % 360.0 - 180.0
    w, e, s, n = float(lon.min()), float(lon.max()), float(lat.min()), float(lat.max())
    if e - w > 180.0:
        raise ValueError(
            f"the positions span {e - w:.1f} degrees of longitude. An area across the 180 degree "
            "meridian, or wider than a hemisphere, is not supported: convert it in parts.")
    pad = 1e-5
    return (max(w - pad, -180.0), max(s - pad, -90.0), min(e + pad, 180.0), min(n + pad, 90.0))


def _bounds_of_rows(x, y, ok, crs2d: CRS) -> tuple[float, float, float, float]:
    """:func:`_bounds_4326` of the rows a function converts (``ok``), or of all when none is."""
    return _bounds_4326(x[ok], y[ok], crs2d) if ok.any() else _bounds_4326(x, y, crs2d)


# ---------------------------------------------------------------------------
# grid files
# ---------------------------------------------------------------------------

_SHA_CACHE: dict = {}


def _sha256(path: str) -> str:
    st = os.stat(path)
    key = (os.path.abspath(path), st.st_size, st.st_mtime_ns)
    if key not in _SHA_CACHE:
        h = hashlib.sha256()
        with open(path, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
        _SHA_CACHE[key] = h.hexdigest()
    return _SHA_CACHE[key]


def _network_env_off() -> bool:
    """True when ``PROJ_NETWORK`` is set to a value that turns the network off."""
    v = os.environ.get("PROJ_NETWORK")
    return v is not None and v.strip() != "" and v.strip().upper() not in ("ON", "YES", "TRUE")


def _download(url: str, dest: str, timeout: float = 120.0) -> None:
    """Fetch ``url`` to ``dest`` whole. Tests replace this function."""
    if not url.lower().startswith(("https://", "http://")):
        raise ValueError(f"refusing to fetch a grid from {url!r}: not an http(s) URL")
    d = os.path.dirname(dest)
    fd, tmp = tempfile.mkstemp(prefix=".fetch_", dir=d)
    try:
        got = 0
        with os.fdopen(fd, "wb") as out, urllib.request.urlopen(url, timeout=timeout) as r:
            declared = r.headers.get("Content-Length") if r.headers is not None else None
            while True:
                chunk = r.read(1 << 20)
                if not chunk:
                    break
                out.write(chunk)
                got += len(chunk)
        if got == 0:
            raise OSError(f"{url} returned no bytes")
        if declared is not None and declared.strip().isdigit() and int(declared) != got:
            raise OSError(f"{url} sent {got} of {int(declared)} bytes")
        os.chmod(tmp, 0o644)
        os.replace(tmp, dest)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)


def _grid_dict(g) -> dict:
    return {"name": g.short_name, "path": g.full_name or None, "url": g.url or None,
            "available": bool(g.available), "direct_download": bool(g.direct_download),
            "open_license": bool(g.open_license)}


def _remedy(names) -> str:
    cmds = "; ".join(f"projsync --file {n}" for n in names)
    return (f"Remedy: fetch the grid ({cmds}), or install the PROJ data package, or allow the "
            f"fetch. PROJ user data directory: {pyproj.datadir.get_user_data_dir()}.")


def _refresh_proj() -> None:
    """Make PROJ look for grid files again.

    PROJ remembers in a process that a file was not found. Setting the data
    directory to its present value clears that memory, so a grid fetched a
    moment ago is seen.
    """
    pyproj.datadir.set_data_dir(pyproj.datadir.get_data_dir())


def _fetch_grids(grids: list[dict], fetch: str, diag: dict) -> list[dict]:
    """Fetch each missing grid whole. Returns one record per fetched file."""
    names = [g["name"] for g in grids]
    if fetch == "never":
        raise MissingGridError(
            f"grid file(s) {names} are not installed and fetch='never' was passed. "
            + _remedy(names), diag)
    if _network_env_off():
        raise MissingGridError(
            f"grid file(s) {names} are not installed and PROJ_NETWORK="
            f"{os.environ.get('PROJ_NETWORK')!r} forbids fetching them. " + _remedy(names), diag)
    out = []
    dest_dir = pyproj.datadir.get_user_data_dir(create=True)
    for g in grids:
        if not g["url"] or not g["direct_download"] or not g["open_license"]:
            raise MissingGridError(
                f"grid file {g['name']!r} is not installed and cannot be fetched (url "
                f"{g['url']!r}, direct download {g['direct_download']}, open license "
                f"{g['open_license']}). " + _remedy([g["name"]]), diag)
        dest = os.path.join(dest_dir, g["name"])
        try:
            _download(g["url"], dest)
        except Exception as e:
            raise MissingGridError(
                f"grid file {g['name']!r} is not installed and the fetch from {g['url']} failed: "
                f"{type(e).__name__}: {e}. " + _remedy([g["name"]]), diag) from e
        rec = {"name": g["name"], "url": g["url"], "path": dest,
               "size": os.path.getsize(dest), "sha256": _sha256(dest)}
        logger.warning("fetched PROJ grid %s (%d bytes, sha256 %s) to %s",
                       rec["name"], rec["size"], rec["sha256"], dest)
        out.append(rec)
    return out


# ---------------------------------------------------------------------------
# route selection
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# the lookup of checked routes
# ---------------------------------------------------------------------------

#: frames of the lookup, by datum name: the pattern and the family it belongs to
_PRIMARY_FRAMES = (
    (re.compile(r"nad83 \(national spatial reference system 2011\)"), "nad83_2011"),
    (re.compile(r"international terrestrial reference frame (2008|2014|2020)"), "itrf"),
    # the realizations that a registered operation ties to an ITRF of the lookup
    (re.compile(r"world geodetic system 1984 \(g(1674|1762|2139|2296)\)"), "wgs84"),
    (re.compile(r"world geodetic system 1984"), "wgs84_ensemble"),
)

#: vertical datums of the lookup, by datum name: the frame families the height
#: grid is on, and the grid files that were checked
_PRIMARY_VERTICALS = {
    "north american vertical datum 1988": {
        "frames": ("nad83_2011",),
        "grids": ("us_noaa_g2018u0.tif", "us_noaa_g2012ba0.tif")},
    "egm2008 geoid": {"frames": ("wgs84", "wgs84_ensemble"), "grids": ("us_nga_egm08_25.tif",)},
    "egm96 geoid": {"frames": ("wgs84", "wgs84_ensemble"), "grids": ("us_nga_egm96_15.tif",)},
}

#: steps a checked route may hold, out of the frame and shift steps
_PRIMARY_STEPS = ("cart", "helmert", "vgridshift")

#: a registered Helmert from one WGS 84 realization to another. Such a route differs from
#: the route through the ITRFs by up to 65 mm in height and 28 mm in position near
#: Seattle at epoch 2020, so a route that holds one is not a checked one.
_WGS84_DIRECT = re.compile(r"WGS 84 \(G\d+\) to WGS 84 \(G\d+\)")

#: a leg of an operation name that is a transformation: "A to B", with PROJ's own
#: "Inverse of" prefix and variant number
_TRANSFORMATION_LEG = re.compile(r".+( to |_to_| vers ).+", re.IGNORECASE)

#: the transformations a checked route may hold, by registered name. A route that reaches
#: its target through any other one (the WGS 84 ensemble, another national frame) is not
#: a checked one, whatever its steps are.
_PRIMARY_LEGS = tuple(re.compile(p) for p in (
    r"ITRF(2008|2014|2020) to NAD83\(2011\) \(\d+\)",
    r"ITRF(2008|2014|2020) to ITRF(2008|2014|2020) \(\d+\)",
    r"WGS 84 \(G(1674|1762)\) to ITRF2008 \(\d+\)",
    r"WGS 84 \(G2139\) to ITRF2014 \(\d+\)",
    r"WGS 84 \(G2296\) to ITRF2020 \(\d+\)",
    r"NAD83\(2011\) to NAVD88 height \(\d+\)",
    r"WGS 84 to (EGM2008|EGM96) height \(\d+\)",
    r"WGS 84 \(G(1674|1762|2139|2296)\) to (EGM2008|EGM96) height "
    r"\(from WGS 84 to (EGM2008|EGM96) height \(\d+\)\)",
    r"NAD83 to NAD83\(2011\) \(NADCON5, CONUS\)",
))


def _unchecked_legs(name: str) -> list[str]:
    """The transformations in an operation name that are not legs of the lookup."""
    out = []
    for leg in (name or "").removesuffix(_AXIS_SUFFIX).split(_LEG_SEP):
        core = leg.strip()
        while core.startswith("Inverse of "):
            core = core[len("Inverse of "):]
        if core.startswith("Conversion from ") or not _TRANSFORMATION_LEG.fullmatch(core):
            continue                    # a geographic/geocentric conversion or a projection
        if not any(p.fullmatch(core) for p in _PRIMARY_LEGS):
            out.append(leg.strip())
    return out

#: the NADCON5 chain from NAD83(1986) to NAD83(2011) in the conterminous US
_LEGACY_GRIDS = frozenset((
    "us_noaa_nadcon5_nad83_1986_nad83_harn_conus.tif",
    "us_noaa_nadcon5_nad83_harn_nad83_fbn_conus.tif",
    "us_noaa_nadcon5_nad83_fbn_nad83_2007_conus.tif",
    "us_noaa_nadcon5_nad83_2007_nad83_2011_conus.tif"))

#: the one older source of the lookup: bare NAD83 with NAVD88 heights, to and
#: from ellipsoidal NAD83(2011), through the horizontal NADCON5 grids and GEOID18
_LEGACY_DATUM = "north american datum 1983"


def _frame_family(crs: CRS) -> str | None:
    name = _datum_name(crs).removesuffix(" ensemble").strip().lower()
    for pattern, family in _PRIMARY_FRAMES:
        if pattern.fullmatch(name):
            return family
    return None


def _side_label(crs: CRS) -> str:
    v = _vertical_name(crs)
    return _datum_name(crs) + (f" + {v}" if v else "")


def _step_names(definition: str) -> list[str]:
    return [w[5:] for w in (definition or "").replace("+", " ").split() if w.startswith("proj=")]


def _validate_legacy(src: CRS, dst: CRS, chosen: dict, lonlat) -> tuple[bool, str] | None:
    """The bare NAD83 + NAVD88 route, or None where the pair is another one."""
    for old, new in ((src, dst), (dst, src)):
        if (_datum_name(old).strip().lower() == _LEGACY_DATUM
                and (_vertical_name(old) or "").lower() == "north american vertical datum 1988"
                and _frame_family(new) == "nad83_2011" and _vertical_name(new) is None):
            break
    else:
        return None
    names = _step_names(chosen["pipeline"])
    with_height, _ = _frame_steps(chosen["pipeline"], lonlat)
    other = sorted(set(names) & (set(_FRAME_STEPS + _SHIFT_STEPS) - {"gridshift", "vgridshift"}))
    grids = [g["name"].lower() for g in chosen["grids"]]
    if with_height or other:
        return False, f"the route holds steps outside the checked shape: {with_height + other}"
    if names.count("vgridshift") != 1 or "us_noaa_g2018u0.tif" not in grids:
        return False, f"the height step is not GEOID18 (grids: {grids})"
    if set(grids) - {"us_noaa_g2018u0.tif"} != _LEGACY_GRIDS or names.count("gridshift") != 4:
        return False, f"the horizontal steps are not the four-grid NADCON5 chain (grids: {grids})"
    if chosen["accuracy_m"] is None:
        return False, "PROJ states no accuracy for the route"
    unchecked = _unchecked_legs(chosen.get("name") or "")
    if unchecked:
        return False, f"the route holds operation(s) that are not legs of the lookup: {unchecked}"
    return True, f"{_side_label(src)} -> {_side_label(dst)}"


def _validate(src: CRS, dst: CRS, chosen: dict, bounds, spread: float = 0.0,
              ambiguity_threshold_m: float = AMBIGUITY_THRESHOLD_M) -> tuple[bool, str]:
    """Whether a selected route is one of the checked routes of the lookup.

    Returns ``(validated, note)``. The note names the pair for a checked
    route, and says what is outside the lookup otherwise. The lookup only
    classifies: it never changes which route is selected.
    """
    if spread > ambiguity_threshold_m:
        return False, (f"operations of similar stated accuracy differ by {spread:.4g} m here, "
                       "and the first was taken")
    lonlat = (0.5 * (bounds[0] + bounds[2]), 0.5 * (bounds[1] + bounds[3]))
    legacy = _validate_legacy(src, dst, chosen, lonlat)
    if legacy is not None:
        return legacy
    families, verticals = [], []
    for crs in (src, dst):
        family = _frame_family(crs)
        if family is None:
            return False, f"the frame {_datum_name(crs)!r} is not in the lookup"
        v = _vertical_name(crs)
        if v is not None:
            entry = _PRIMARY_VERTICALS.get(v.lower())
            if entry is None:
                return False, f"the vertical datum {v!r} is not in the lookup"
            if family not in entry["frames"]:
                return False, (f"{v!r} is paired with {_datum_name(crs)!r}, which is not the "
                               "frame of its height grid")
        families.append(family)
        verticals.append(v)
    same = _same_datum(src, dst)
    if "wgs84_ensemble" in families and not same:
        return False, "the WGS 84 ensemble names no single realization, and the frame changes"
    names = _step_names(chosen["pipeline"])
    other = sorted(set(names) & (set(_FRAME_STEPS + _SHIFT_STEPS) - set(_PRIMARY_STEPS)))
    if other:
        return False, f"the route holds steps outside the checked shape: {other}"
    changes = bool(set(names) & set(_FRAME_STEPS + _SHIFT_STEPS))
    if chosen["accuracy_m"] is None and (changes or not same or verticals[0] != verticals[1]):
        return False, "PROJ states no accuracy for the route"
    if _WGS84_DIRECT.search(chosen.get("name") or ""):
        return False, ("the route holds a Helmert between two WGS 84 realizations, which differs "
                       "from the route through the ITRFs by millimeters to centimeters")
    # a conversion inside one frame and one vertical datum changes no reference: PROJ names
    # some of these "Null geographic offset from X to X", which is not a transformation
    unchecked = _unchecked_legs(chosen.get("name") or "") if (
        changes or not same or verticals[0] != verticals[1]) else []
    if unchecked:
        return False, f"the route holds operation(s) that are not legs of the lookup: {unchecked}"
    grids = [g["name"].lower() for g in chosen["grids"]]
    expected = [] if verticals[0] == verticals[1] else [v for v in verticals if v is not None]
    if names.count("vgridshift") != len(expected) or len(grids) != len(expected):
        return False, (f"the route applies {names.count('vgridshift')} height grid step(s) "
                       f"(grids: {grids}), and the checked shape for this pair has "
                       f"{len(expected)}")
    for v in expected:
        allowed = _PRIMARY_VERTICALS[v.lower()]["grids"]
        if not any(g in allowed for g in grids):
            return False, f"the grid for {v!r} is not a checked one (grids: {grids})"
    if not same and "helmert" not in names and sorted(families) != ["itrf", "wgs84"]:
        return False, "the frame changes without a Helmert step"
    if same and "helmert" in names:
        return False, "the route holds a Helmert step although the frame does not change"
    return True, f"{_side_label(src)} -> {_side_label(dst)}"


def _accuracy(t) -> float | None:
    a = getattr(t, "accuracy", None)
    return None if a is None or a < 0 else float(a)


def _candidate(t) -> dict:
    grids = [_grid_dict(g) for op in (t.operations or ()) for g in op.grids]
    aou = t.area_of_use
    return {"transformer": t, "name": t.description, "accuracy_m": _accuracy(t),
            "pipeline": t.definition, "grids": grids,
            "area_of_use": None if aou is None else
            {"name": aou.name, "bounds": [aou.west, aou.south, aou.east, aou.north]}}


def _unavailable(tg) -> list[dict]:
    out = []
    for op in tg.unavailable_operations:
        a = op.accuracy
        out.append({"name": op.name, "accuracy_m": None if a is None or a < 0 else float(a),
                    "grids": [_grid_dict(g) for g in op.grids]})
    return out


def _uses_grid(entry: dict, geoid: str) -> bool:
    key = os.path.basename(geoid).lower()
    return any(key in g["name"].lower() for g in entry["grids"])


def _public(c: dict) -> dict:
    return {k: v for k, v in c.items() if k != "transformer"}


def _probe_point(src: CRS, bounds) -> tuple[float, float, float, None]:
    """The center of the area in the source CRS's coordinates, at height zero."""
    lonc, latc = 0.5 * (bounds[0] + bounds[2]), 0.5 * (bounds[1] + bounds[3])
    h = _horizontal(src)
    if h.is_geographic:
        return (lonc, latc, 0.0, None)
    x, y = Transformer.from_crs(h.geodetic_crs, h, always_xy=True).transform(lonc, latc)
    return (float(x), float(y), 0.0, None)


def _run(t, x, y, z, tt=None):
    if tt is None:
        return t.transform(x, y, z)
    return t.transform(x, y, z, tt)


def _spread_m(dst: CRS, results: list) -> float:
    """Largest pairwise difference in meters between transformed probe points."""
    h = _horizontal(dst)
    worst = 0.0
    for i in range(len(results)):
        for j in range(i + 1, len(results)):
            a, b = results[i], results[j]
            if not all(map(math.isfinite, (*a, *b))):
                return math.inf
            dh = float(_horizontal_distance_m(h, a[0], a[1], b[0], b[1]))
            worst = max(worst, dh, abs(a[2] - b[2]))
    return worst


def _contains(aou: dict | None, bounds) -> bool:
    if aou is None:
        return True
    w, s, e, n = aou["bounds"]
    if w > e:  # an area of use across the 180 degree meridian
        inside_lon = (bounds[0] >= w or bounds[2] <= e)
    else:
        inside_lon = bounds[0] >= w - 1e-9 and bounds[2] <= e + 1e-9
    return inside_lon and bounds[1] >= s - 1e-9 and bounds[3] <= n + 1e-9


def select_route(src, dst, bounds_4326, *, geoid=None, require_operation=None,
                 on_ambiguous: str = "raise", accuracy_tolerance_m: float = ACCURACY_TOLERANCE_M,
                 ambiguity_threshold_m: float = AMBIGUITY_THRESHOLD_M,
                 max_accuracy_m: float | None = MAX_ACCURACY_M,
                 allow_unknown_accuracy: bool = False, fetch: str = "auto", probe=None):
    """Pick one PROJ operation from ``src`` to ``dst`` over an area, or raise.

    Parameters
    ----------
    src, dst : anything ``pyproj.CRS`` accepts.
    bounds_4326 : (west, south, east, north) in degrees. Required. An
        unscoped selection can pick another region's grid.
    geoid : str, optional
        Part of a PROJ grid file name (``"g2018u0"``). Only operations that
        use a matching grid are kept.
    require_operation : str or sequence of str, optional
        Operation names that the route must contain, each as a whole leg of
        PROJ's description.
    on_ambiguous : {"raise", "first"}
        What to do when the compared routes disagree by more than
        ``ambiguity_threshold_m`` at the probe point. ``"first"`` takes PROJ's
        first route with a warning.
    accuracy_tolerance_m : float
        Routes whose stated accuracy is within this of the best stated
        accuracy are compared with the selected route.
    ambiguity_threshold_m : float
        The disagreement in meters that counts as ambiguous.
    max_accuracy_m : float or None
        A selected route whose stated accuracy is worse than this is refused.
        A route stated at exactly the limit is accepted.
        A change of datum that changes no coordinate is refused at the limit
        too.
        ``None`` turns the rule off.
    allow_unknown_accuracy : bool
        Accept a datum-changing route for which PROJ states no accuracy.
    fetch : {"auto", "never"}
        ``"auto"`` fetches a missing grid that the selection needs, unless
        ``PROJ_NETWORK`` is set off. When the PROJ network is enabled in the
        process, PROJ reads the grid remotely instead. ``"never"`` refuses
        both: the selected route's grids must be local files.
    probe : (x, y, z, t), optional
        A point in ``src`` coordinates at which the compared routes are
        evaluated. Default: the center of the area at height zero, with no
        time coordinate.

    Returns
    -------
    (transformer, selection)
        ``selection`` is a dict of the candidates, the unavailable
        operations, the files fetched and the rule values used. Pass it to
        :func:`transform_record`.
    """
    if on_ambiguous not in ("raise", "first"):
        raise ValueError(f"on_ambiguous must be 'raise' or 'first' (got {on_ambiguous!r})")
    if fetch not in ("auto", "never"):
        raise ValueError(f"fetch must be 'auto' or 'never' (got {fetch!r})")
    src, dst = _crs(src), _crs(dst)
    bounds = tuple(float(b) for b in bounds_4326)
    if len(bounds) != 4 or not all(map(math.isfinite, bounds)):
        raise ValueError(f"bounds_4326 must be four finite degrees (got {bounds_4326!r})")
    names = _required_names(require_operation)

    superseded = False

    def group():
        return _transformer_group(src, dst, bounds, allow_superseded=superseded)

    tg = group()
    cands, unavail = [_candidate(t) for t in tg.transformers], _unavailable(tg)
    if geoid is not None and not any(_uses_grid(e, geoid) for e in cands + unavail):
        # the caller named a geoid model no current operation uses (GEOID12B for a survey that
        # declares it): look among the operations EPSG has superseded, for that grid only
        superseded = True
        tg2 = group()
        c2, u2 = [_candidate(t) for t in tg2.transformers], _unavailable(tg2)
        if any(_uses_grid(e, geoid) for e in c2 + u2):
            tg, cands, unavail = tg2, c2, u2
        else:
            superseded = False
    diag = {"source_crs": src.name, "target_crs": dst.name, "aoi_bounds_4326": list(bounds),
            "geoid": geoid, "require_operation": list(names),
            "candidates": [_public(c) for c in cands], "unavailable": unavail, "fetched": [],
            "superseded_operations_allowed": superseded}

    def named(entries):
        return [e for e in entries if not names or _has_operations(e["name"], names)]

    # which unavailable operations does this selection need? Only operations that hold the
    # required names count: an available one without them cannot be selected
    def wanted_ops():
        pool, usable = named(unavail), named(cands)
        if geoid is not None:
            if any(_uses_grid(c, geoid) for c in usable):
                return []
            return [u for u in pool if _uses_grid(u, geoid)]
        known = [u for u in pool if u["accuracy_m"] is not None]
        if not usable:
            if not known:
                return pool
            best = min(u["accuracy_m"] for u in known)
            return [u for u in known if u["accuracy_m"] <= best]
        have = [c["accuracy_m"] for c in usable if c["accuracy_m"] is not None]
        # PROJ's best operation settles it only when it is one of the usable ones
        if (tg.best_available and usable[0] is cands[0]) or not have:
            return []
        return [u for u in known if u["accuracy_m"] < min(have)]

    missing = {}
    for u in wanted_ops():
        for g in u["grids"]:
            if not g["available"]:
                missing[g["name"]] = g
    if missing:
        diag["fetched"] = _fetch_grids(list(missing.values()), fetch, diag)
        _refresh_proj()
        tg = group()
        cands, unavail = [_candidate(t) for t in tg.transformers], _unavailable(tg)
        diag["candidates"], diag["unavailable"] = [_public(c) for c in cands], unavail

    if not cands:
        if unavail:
            gnames = sorted({g["name"] for u in unavail for g in u["grids"] if not g["available"]})
            got = [f["path"] for f in diag["fetched"]]
            note = (f"Fetched {got}, and PROJ still does not see the grid in this process: run "
                    "again in a new process. ") if got else ""
            raise MissingGridError(
                f"no operation {src.name!r} -> {dst.name!r} is available: every candidate needs a "
                f"grid that is not installed ({gnames}). " + note + _remedy(gnames), diag)
        raise NoRouteError(
            f"PROJ has no operation {src.name!r} -> {dst.name!r} over {bounds} without a "
            "ballpark step. Declare the CRSs fully (datum realization, vertical datum).", diag)

    kept = named(cands)
    if geoid is not None:
        kept = [c for c in kept if _uses_grid(c, geoid)]
    if not kept:
        offered = sorted({g["name"] for c in cands for g in c["grids"]})
        raise NoRouteError(
            f"no available operation {src.name!r} -> {dst.name!r} meets the request "
            f"(geoid={geoid!r}, require_operation={list(names)}). Grids PROJ offers here: "
            f"{offered}. Operations: {[c['name'] for c in cands][:10]}.", diag)

    chosen = kept[0]
    acc = chosen["accuracy_m"]
    diag["chosen"] = _public(chosen)
    diag["rules"] = {"max_accuracy_m": max_accuracy_m,
                     "accuracy_tolerance_m": accuracy_tolerance_m,
                     "ambiguity_threshold_m": ambiguity_threshold_m, "on_ambiguous": on_ambiguous,
                     "allow_unknown_accuracy": allow_unknown_accuracy, "fetch": fetch}
    remote = [g["name"] for g in chosen["grids"]
              if not (g.get("path") and os.path.isfile(g["path"]))]
    if remote and fetch == "never":
        raise MissingGridError(
            f"the selected operation {chosen['name']!r} would read grid file(s) {remote} over "
            "the PROJ network, and fetch='never' was passed. " + _remedy(remote), diag)
    if acc is None and _changes_datum(src, dst) and not allow_unknown_accuracy:
        raise UnknownAccuracyError(
            f"PROJ states no accuracy for {chosen['name']!r}, which changes a datum. Pass "
            "allow_unknown_accuracy=True to accept it on the record.", diag)
    steps = {w[5:] for w in (chosen["pipeline"] or "").replace("+", " ").split()
             if w.startswith("proj=")}
    null_frame = (not _same_datum(src, dst) and _datum_name(src) != _datum_name(dst)
                  and not steps & set(_FRAME_STEPS + _SHIFT_STEPS))
    if (null_frame and max_accuracy_m is not None and acc is not None
            and acc >= max_accuracy_m):
        raise WeakRouteError(
            f"the selected operation {chosen['name']!r} changes the datum without changing any "
            f"coordinate, at a stated accuracy of {acc:g} m: PROJ treats the two frames as the "
            f"same to within that. The limit is {max_accuracy_m:g} m. Unavailable operations "
            f"here: {[u['name'] for u in unavail][:3]}. To accept the null operation, raise "
            "max_accuracy_m.", diag)
    if max_accuracy_m is not None and acc is not None and acc > max_accuracy_m:
        raise WeakRouteError(
            f"the selected operation {chosen['name']!r} has a stated accuracy of {acc:g} m, which "
            f"is worse than the limit of {max_accuracy_m:g} m. PROJ offers {len(cands)} "
            "operation(s) "
            "here. A generic CRS such as the WGS 84 ensemble is the usual cause: declare the "
            "datum realization. To accept the route, raise max_accuracy_m.", diag)
    if not _contains(chosen["area_of_use"], bounds):
        raise OutsideAreaError(
            f"the area {bounds} is not inside the area of use of {chosen['name']!r} "
            f"({chosen['area_of_use']}).", diag)

    # ambiguity: compare the routes whose stated accuracy is close to the best
    known = [c["accuracy_m"] for c in kept if c["accuracy_m"] is not None]
    near = [chosen]
    if known:
        limit = min(known) + accuracy_tolerance_m
        near += [c for c in kept[1:] if c["accuracy_m"] is not None and c["accuracy_m"] <= limit]
    p = probe if probe is not None else _probe_point(src, bounds)
    results = []
    for c in near:
        r = _run(c["transformer"], p[0], p[1], p[2], p[3] if len(p) > 3 else None)
        results.append(tuple(float(v) for v in r[:3]))
    spread = _spread_m(dst, results) if len(near) > 1 else 0.0
    diag["compared"] = [{"name": c["name"], "accuracy_m": c["accuracy_m"], "probe_result": list(r)}
                        for c, r in zip(near, results)]
    diag["probe"] = [None if v is None else float(v) for v in p]
    diag["spread_m"] = spread
    if spread > ambiguity_threshold_m:
        msg = (f"{len(near)} operations {src.name!r} -> {dst.name!r} with a stated accuracy within "
               f"{accuracy_tolerance_m:g} m of the best differ by {spread:.4g} m at the probe "
               f"point: {[(c['name'], c['accuracy_m']) for c in near]}. Name the geoid grid "
               "(geoid=), name the operation (require_operation=), or declare the datum "
               "realization.")
        if on_ambiguous == "raise":
            raise AmbiguousRouteError(msg, diag)
        warnings.warn(msg + " on_ambiguous='first': taking PROJ's first.", stacklevel=2)
        logger.warning(msg)
    try:
        validated, note = _validate(src, dst, chosen, bounds, spread, ambiguity_threshold_m)
    except Exception as exc:        # the lookup classifies only: it never stops a conversion
        validated, note = False, f"the lookup could not read the route ({exc!r})"
    diag["validated"], diag["validated_note"] = validated, note
    if not validated:
        msg = (f"the route {src.name!r} -> {dst.name!r} ({chosen['name']!r}) is not one of the "
               f"checked routes: {note}. The conversion is done on PROJ's stated accuracy alone.")
        warnings.warn(msg, UnvalidatedRouteWarning, stacklevel=2)
        logger.warning(msg)
    logger.info("route selected: %s -> %s | %s | accuracy %s m | validated %s | candidates %d, "
                "unavailable %d", src.name, dst.name, chosen["name"], acc, validated, len(cands),
                len(unavail))
    return chosen["transformer"], diag


# ---------------------------------------------------------------------------
# the record
# ---------------------------------------------------------------------------

def _stats(values) -> dict | None:
    if values is None:
        return None
    v = np.asarray(values, dtype="float64").ravel()
    ok = np.isfinite(v)
    if not ok.any():
        return {"n": int(v.size), "n_finite": 0, "min": None, "median": None, "max": None}
    f = v[ok]
    return {"n": int(v.size), "n_finite": int(f.size), "min": float(f.min()),
            "median": float(np.median(f)), "max": float(f.max())}


def _environment() -> dict:
    def db(key):
        try:
            return pyproj.database.get_database_metadata(key)
        except Exception:
            return None
    try:
        pkg_version = _metadata.version(__name__.split(".")[0])
    except Exception:
        pkg_version = None
    return {"module": __name__, "package_version": pkg_version,
            "pyproj": pyproj.__version__, "proj": pyproj.proj_version_str,
            "proj_data_version": db("PROJ_DATA.VERSION"), "epsg_version": db("EPSG.VERSION"),
            "proj_data_dir": pyproj.datadir.get_data_dir(),
            "proj_user_data_dir": pyproj.datadir.get_user_data_dir(),
            "proj_network_enabled": bool(pyproj.network.is_network_enabled()),
            "PROJ_NETWORK": os.environ.get("PROJ_NETWORK"),
            "PROJ_DATA": os.environ.get("PROJ_DATA")}


def _grid_records(chosen: dict, fetched: list[dict]) -> list[dict]:
    by_name = {f["name"]: f for f in fetched}
    out = []
    for g in chosen.get("grids", ()):
        rec = {"name": g["name"], "url": g.get("url")}
        path = g.get("path")
        if g["name"] in by_name:
            rec.update(source="fetched", path=by_name[g["name"]]["path"],
                       size=by_name[g["name"]]["size"], sha256=by_name[g["name"]]["sha256"])
        elif path and os.path.isfile(path):
            rec.update(source=g.get("source", "local"), path=path, size=os.path.getsize(path),
                       sha256=_sha256(path))
        else:
            rec.update(source="network", path=None, size=None, sha256=None)
        out.append(rec)
    return out


def transform_record(chosen, selection: dict, *, source_crs, target_crs, coord_epoch_in=None,
                     coord_epoch_out=None, offsets=None) -> dict:
    """The record of one conversion, as a dict that ``json.dumps`` accepts.

    Parameters
    ----------
    chosen : the transformer that was used, or None for a conversion that
        needed no operation.
    selection : the dict that :func:`select_route` returned.
    source_crs, target_crs : the CRSs of the conversion.
    coord_epoch_in, coord_epoch_out : decimal years, or None.
    offsets : array of the changes applied, for the summary statistics. A
        dict of arrays gives one summary per key.
    """
    src, dst = _crs(source_crs), _crs(target_crs)
    ch = selection.get("chosen") or {}

    def epoch(e):
        if e is None:
            return None
        a = np.asarray(e, dtype="float64").ravel()
        return float(a[0]) if a.size == 1 or np.all(a == a[0]) else _stats(a)

    if isinstance(offsets, dict):
        summary = {k: _stats(v) for k, v in offsets.items()}
    else:
        summary = _stats(offsets)
    return {
        "source_crs_name": src.name, "target_crs_name": dst.name,
        "source_crs_wkt": src.to_wkt(), "target_crs_wkt": dst.to_wkt(),
        "route_source": selection.get("route_source", "registry" if chosen is not None
                                      else "none"),
        "operation": ch.get("name") if chosen is not None else None,
        "pipeline": (ch.get("pipeline") or getattr(chosen, "definition", None))
        if chosen is not None else None,
        "accuracy_m": ch.get("accuracy_m"),
        "validated": selection.get("validated"),
        "validated_note": selection.get("validated_note"),
        "area_of_use": ch.get("area_of_use"),
        "grids": _grid_records(ch, selection.get("fetched", [])),
        "aoi_bounds_4326": selection.get("aoi_bounds_4326"),
        "candidates": [{"name": c["name"], "accuracy_m": c["accuracy_m"],
                        "grids": [g["name"] for g in c["grids"]]}
                       for c in selection.get("candidates", [])],
        "unavailable": [{"name": u["name"], "accuracy_m": u["accuracy_m"],
                         "grids": [g["name"] for g in u["grids"]]}
                        for u in selection.get("unavailable", [])],
        "compared": selection.get("compared", []),
        "spread_m": selection.get("spread_m"),
        "rules": selection.get("rules", {}),
        "coord_epoch_in": epoch(coord_epoch_in), "coord_epoch_out": epoch(coord_epoch_out),
        "offsets": summary,
        "environment": _environment(),
    }


# ---------------------------------------------------------------------------
# heights
# ---------------------------------------------------------------------------

def _vertical_side(horizontal: CRS, vertical, label: str) -> CRS:
    """The 3D or compound CRS of one side of a height conversion."""
    if vertical is None:
        raise ValueError(
            f"{label} is None: state the vertical reference, as a vertical CRS or 'ellipsoid'. "
            "Nothing is guessed.")
    if isinstance(vertical, str) and vertical.strip().lower() == "ellipsoid":
        c = horizontal.to_3d()
        _check_height_axis(c, f"{label}='ellipsoid' on {horizontal.name!r}:")
        return c
    v = _crs(vertical)
    if not v.is_vertical:
        raise ValueError(f"{label}={vertical!r} is not a vertical CRS or 'ellipsoid'")
    c = CompoundCRS(f"{horizontal.name} + {v.name}", [horizontal, v])
    _check_height_axis(c, label)
    return c


def vertical_of(crs):
    """The vertical reference a CRS declares, as ``height_offset`` takes it.

    A compound CRS gives its vertical CRS. A 3D geographic or projected CRS
    gives ``"ellipsoid"``. A CRS with no height axis raises: nothing is
    guessed.
    """
    c = _crs(crs)
    if c.is_compound:
        v = _vertical_member(c)
        if v is not None:
            return v
    elif not c.is_vertical and not c.is_geocentric and len(c.axis_info) == 3:
        return "ellipsoid"
    raise ValueError(
        f"{c.name!r} declares no vertical reference (a compound CRS, or a 3D geographic or "
        "projected CRS, does). Nothing is guessed.")


def height_crs(crs, vertical) -> CRS:
    """The CRS of positions in ``crs`` with heights on ``vertical``.

    ``vertical`` is a vertical CRS or ``"ellipsoid"``. This is the source or
    target CRS that :func:`height_offset` uses and records.
    """
    return _vertical_side(_horizontal(_crs(crs)), vertical, "vertical")


def _is_ellipsoid(vertical) -> bool:
    return isinstance(vertical, str) and vertical.strip().lower() == "ellipsoid"


def _is_path(geoid) -> bool:
    return isinstance(geoid, (str, os.PathLike)) and (
        os.sep in os.fspath(geoid) or os.path.isfile(os.fspath(geoid)))


def _require_finite(out, ok, what: str, diag: dict, transformer=None, args=None):
    bad = ok & ~np.isfinite(out)
    if bad.any():
        reason = ""
        if transformer is not None and args is not None:
            i = int(np.flatnonzero(bad)[0])
            try:
                transformer.transform(
                    *[np.asarray(a).ravel()[i] for a in args if a is not None], errcheck=True)
            except Exception as e:
                reason = f" PROJ reports: {e}."
        cls = OutsideGridError if "outside grid" in reason.lower() else NotConvertedError
        raise cls(f"{int(bad.sum())} of {int(ok.sum())} finite {what} gave no finite result."
                  + reason, diag)


def _caller_grid_offset(x, y, ok, hcrs: CRS, geoid, geoid_crs, to_ellipsoid: bool, bounds):
    """Geoid separation from a grid file the caller names, at each position.

    Every row of ``ok`` must be inside the grid. The others are not checked.
    """
    path = os.path.abspath(os.fspath(geoid))
    if not os.path.isfile(path):
        raise FileNotFoundError(f"geoid grid file not found: {path}")
    if '"' in path:
        raise ValueError(f"geoid grid path holds a double quote, which PROJ cannot take: {path}")
    if geoid_crs is None:
        raise ValueError(
            "geoid is a file path, so geoid_crs is required: the geographic CRS whose longitude "
            "and latitude index the grid, and whose ellipsoid the separation is measured from.")
    gcrs = _horizontal(_crs(geoid_crs))
    if not gcrs.is_geographic:
        raise ValueError(f"geoid_crs must be a geographic CRS (got {gcrs.name!r})")
    selection = {"aoi_bounds_4326": list(bounds), "candidates": [], "unavailable": [],
                 "fetched": [], "route_source": "caller_grid"}
    # positions -> longitude and latitude of the grid's CRS: a projection only
    if not _same_datum(hcrs, gcrs):
        raise FrameMismatchError(
            f"the positions are on {hcrs.name!r} ({_datum_name(hcrs)!r}) and the geoid grid is on "
            f"{gcrs.name!r} ({_datum_name(gcrs)!r}). The grid's separation is measured from the "
            "ellipsoid of its own frame, so the offset to the ellipsoid of another frame also "
            "holds that frame's height difference, which a grid lookup does not give. Convert "
            "the positions to the grid's frame and call height_offset there; frame_shift gives "
            "the height difference between the two frames.", selection)
    to_grid = Transformer.from_crs(hcrs, hcrs.geodetic_crs, always_xy=True)
    lon, lat = to_grid.transform(x, y)
    pipe = ("+proj=pipeline +step +proj=unitconvert +xy_in=deg +xy_out=rad "
            f'+step +proj=vgridshift +grids="{path}" +multiplier=1 '
            "+step +proj=unitconvert +xy_in=rad +xy_out=deg")
    t = Transformer.from_pipeline(pipe)
    n = np.asarray(t.transform(lon, lat, np.zeros_like(np.asarray(lon, dtype="float64")))[2],
                   dtype="float64")
    bad = ok & ~np.isfinite(n)
    selection["chosen"] = {
        "name": f"caller grid {os.path.basename(path)} on {gcrs.name}",
        "accuracy_m": None, "pipeline": pipe, "area_of_use": None,
        "grids": [{"name": os.path.basename(path), "path": path, "url": None, "source": "caller"}]}
    if bad.any():
        raise OutsideGridError(
            f"{int(bad.sum())} of {int(ok.sum())} positions are outside the grid {path}, or the "
            "grid could not be read there.", selection)
    # forward vgridshift with multiplier=1 adds the grid value: orthometric -> ellipsoidal
    return (n if to_ellipsoid else -n), t, selection


def height_offset(x, y, z=None, *, crs, src_vertical, dst_vertical, geoid=None, geoid_crs=None,
                  require_operation=None, allow_unknown_accuracy: bool = False,
                  on_ambiguous: str = "raise", max_accuracy_m: float | None = MAX_ACCURACY_M,
                  accuracy_tolerance_m: float = ACCURACY_TOLERANCE_M,
                  ambiguity_threshold_m: float = AMBIGUITY_THRESHOLD_M, fetch: str = "auto"):
    """Meters to ADD to a height at each position to change its vertical reference.

    ``h_dst = h_src + offset``. The horizontal positions are held fixed: an
    operation that would move them by more than 1 mm is refused.

    Parameters
    ----------
    x, y : arrays of positions in ``crs`` (easting, northing or longitude,
        latitude). NaN positions give NaN offsets.
    z : array of source heights, optional. Passed to PROJ. ``None`` evaluates
        at height zero, which is exact for a grid-only route.
    crs : the horizontal CRS of the positions. A compound or 3D CRS is
        reduced to its horizontal part.
    src_vertical, dst_vertical : a vertical CRS (``"EPSG:5703"``) or the
        string ``"ellipsoid"``, meaning heights above the ellipsoid of
        ``crs``. Never None: nothing is guessed.
    geoid : str or path, optional
        Part of a PROJ grid name selects among PROJ's routes. A file path is
        a route the caller builds: the file must be a PROJ geoid grid (a
        GeoTIFF of separations in meters), ``geoid_crs`` is required, and one
        of the two sides must be ``"ellipsoid"``.
    geoid_crs : the geographic CRS of a grid given by path.
    require_operation, allow_unknown_accuracy, on_ambiguous, max_accuracy_m,
    accuracy_tolerance_m, ambiguity_threshold_m, fetch : as in
        :func:`select_route`.

    Returns
    -------
    (offset, record)
        ``offset`` has the shape of ``x``. ``record`` is the dict from
        :func:`transform_record`, with the minimum, median and maximum
        offset.
    """
    hcrs = _horizontal(_crs(crs))
    xa, ya = np.asarray(x, dtype="float64"), np.asarray(y, dtype="float64")
    if xa.shape != ya.shape:
        raise ValueError(f"x and y differ in shape: {xa.shape} and {ya.shape}")
    za = np.zeros_like(xa) if z is None else np.asarray(z, dtype="float64")
    if za.shape != xa.shape:
        raise ValueError(f"z has shape {za.shape}, x has shape {xa.shape}")
    src3, dst3 = (_vertical_side(hcrs, src_vertical, "src_vertical"),
                  _vertical_side(hcrs, dst_vertical, "dst_vertical"))
    ok = np.isfinite(xa) & np.isfinite(ya)
    if z is not None:
        ok &= np.isfinite(za)
    bounds = _bounds_of_rows(xa, ya, ok, hcrs)
    kw = dict(require_operation=require_operation, on_ambiguous=on_ambiguous,
              max_accuracy_m=max_accuracy_m, accuracy_tolerance_m=accuracy_tolerance_m,
              ambiguity_threshold_m=ambiguity_threshold_m,
              allow_unknown_accuracy=allow_unknown_accuracy, fetch=fetch)

    same = (_is_ellipsoid(src_vertical) and _is_ellipsoid(dst_vertical)) or (
        not _is_ellipsoid(src_vertical) and not _is_ellipsoid(dst_vertical)
        and _crs(src_vertical) == _crs(dst_vertical))
    if same:
        off = np.where(ok, 0.0, np.nan)
        sel = {"aoi_bounds_4326": list(bounds), "route_source": "none"}
        return off, transform_record(None, sel, source_crs=src3, target_crs=dst3, offsets=off)

    if geoid is not None and _is_path(geoid):
        if _is_ellipsoid(src_vertical) == _is_ellipsoid(dst_vertical):
            raise ValueError(
                "a geoid grid given by path converts between a gravity-related height and "
                "'ellipsoid': exactly one of src_vertical and dst_vertical must be 'ellipsoid'")
        off, t, sel = _caller_grid_offset(xa, ya, ok, hcrs, geoid, geoid_crs,
                                          _is_ellipsoid(dst_vertical), bounds)
        off = np.where(ok, off, np.nan)
        return off, transform_record(t, sel, source_crs=src3, target_crs=dst3, offsets=off)

    t, sel = select_route(src3, dst3, bounds, geoid=geoid, **kw)
    # the offset is to or from the ellipsoid of crs itself, so a horizontal step counts too:
    # the frame it leads to has its own ellipsoidal heights
    steps = sorted(set().union(*_frame_steps(sel["chosen"].get("pipeline") or t.definition)))
    if steps:
        raise FrameMismatchError(
            f"the operation {sel['chosen']['name']!r} reaches a height grid through a change "
            f"of frame (steps {steps}): a grid it uses is not defined on {hcrs.name!r}. PROJ "
            "changes frame, applies the grid and changes back, which leaves out the difference "
            "in ellipsoidal height between the two frames (0.3 to 0.8 m between ITRF2014 and "
            "NAD83(2011) in the western United States). Call height_offset with crs on the "
            "grid's own frame; frame_shift gives the height difference between the two frames. "
            "For points, or for two vertical datums on two frames: transform_xyz between "
            "compound CRSs that each sit on their grid's own frame.", sel)
    xo, yo, zo = (np.asarray(v, dtype="float64") for v in t.transform(xa, ya, za))
    _require_finite(zo, ok, "positions", sel, t, (xa, ya, za))
    moved = _horizontal_distance_m(hcrs, xa[ok], ya[ok], xo[ok], yo[ok])
    worst = float(np.nanmax(moved)) if moved.size else 0.0
    if not worst <= MAX_POSITION_SHIFT_M:
        raise MovesPositionsError(
            f"the operation {sel['chosen']['name']!r} moves positions by up to {worst:.4g} m. A "
            "height conversion holds positions fixed. The two sides differ in horizontal datum "
            "by this route: convert the frame with frame_shift or transform_xyz.", sel)
    off = np.where(ok, zo - za, np.nan)
    if ok.any() and np.all(off[ok] == 0.0):
        raise NotConvertedError(
            f"{src3.name!r} -> {dst3.name!r} changed no height at any of {int(ok.sum())} "
            f"positions through {sel['chosen']['name']!r}. Two different vertical references do "
            "not agree everywhere.", sel)
    return off, transform_record(t, sel, source_crs=src3, target_crs=dst3, offsets=off)


# ---------------------------------------------------------------------------
# frames and points
# ---------------------------------------------------------------------------

def _needs_epoch(t, src: CRS, dst: CRS) -> bool:
    d = (t.definition or "")
    if "t_epoch" in d or "proj=deformation" in d or "proj=defmodel" in d or "proj=tinshift" in d:
        return True
    return _datum_name(src) != _datum_name(dst) and (_is_dynamic(src) or _is_dynamic(dst))


def epoch_array(epoch, shape, name: str = "epoch"):
    """``epoch`` as a float array of ``shape``, checked to be decimal years.

    Raises ``ValueError`` unless every value is finite and between 1900 and
    2200: a date typed as 20220101 would otherwise move a point by hundreds
    of kilometers. ``name`` is the argument named in the message.
    """
    e = np.broadcast_to(np.asarray(epoch, dtype="float64"), shape).copy()
    if not np.all(np.isfinite(e)) or np.any(e < 1900.0) or np.any(e > 2200.0):
        raise ValueError(f"{name} must be finite decimal years between 1900 and 2200")
    return e


def transform_xyz(x, y, z, *, src_crs, dst_crs, coord_epoch=None, geoid=None,
                  require_operation=None, allow_unknown_accuracy: bool = False,
                  on_ambiguous: str = "raise", max_accuracy_m: float | None = MAX_ACCURACY_M,
                  accuracy_tolerance_m: float = ACCURACY_TOLERANCE_M,
                  ambiguity_threshold_m: float = AMBIGUITY_THRESHOLD_M, fetch: str = "auto"):
    """Convert coordinate arrays from ``src_crs`` to ``dst_crs``.

    Parameters
    ----------
    x, y, z : arrays in ``src_crs`` axes (easting or longitude first). ``z``
        is the height and is required. NaN in gives NaN out.
    src_crs, dst_crs : 3D or compound CRSs, heights in meters. A CRS with
        no height axis is refused: PROJ would pass the heights through. A
        compound CRS must pair its vertical datum with the frame its height
        grid is defined on (NAVD88 with NAD83(2011), not with ITRF2014).
    coord_epoch : decimal year, scalar or per point. Required when the
        selected operation depends on time, or when the datums differ and
        either is dynamic. It is the epoch of the source coordinates.
    Other arguments as in :func:`select_route`.

    Returns
    -------
    ((x, y, z), record)
    """
    src, dst = _crs(src_crs), _crs(dst_crs)
    _require_3d(src, "src_crs")
    _require_3d(dst, "dst_crs")
    xa, ya, za = (np.asarray(v, dtype="float64") for v in (x, y, z))
    if not (xa.shape == ya.shape == za.shape):
        raise ValueError(f"x, y and z differ in shape: {xa.shape}, {ya.shape}, {za.shape}")
    ok = np.isfinite(xa) & np.isfinite(ya) & np.isfinite(za)
    bounds = _bounds_of_rows(xa, ya, ok, _horizontal(src))
    tt = None if coord_epoch is None else epoch_array(coord_epoch, xa.shape, "coord_epoch")
    p0 = _probe_point(src, bounds)
    probe = (p0[0], p0[1], float(np.nanmedian(za[ok])) if ok.any() else 0.0,
             None if tt is None else float(np.median(tt[ok] if ok.any() else tt)))
    t, sel = select_route(src, dst, bounds, geoid=geoid, require_operation=require_operation,
                          on_ambiguous=on_ambiguous, max_accuracy_m=max_accuracy_m,
                          accuracy_tolerance_m=accuracy_tolerance_m,
                          ambiguity_threshold_m=ambiguity_threshold_m,
                          allow_unknown_accuracy=allow_unknown_accuracy, fetch=fetch, probe=probe)
    # one frame and one vertical datum on both sides is a projection: no height grid is used
    if not (_same_datum(src, dst) and _vertical_name(src) == _vertical_name(dst)):
        for label, c, other in (("src_crs", src, dst), ("dst_crs", dst, src)):
            through_grid = _check_own_frame(c, bounds, label, allow_unknown_accuracy)
            if through_grid and _vertical_member(other) is None and _same_datum(c, other):
                raise FrameMismatchError(
                    f"{label} {c.name!r} reaches its height grid through a horizontal grid to "
                    f"another realization, and {other.name!r} asks for ellipsoidal heights on "
                    f"{_horizontal(c).name!r} itself. PROJ's route leaves out the height "
                    "difference between the two realizations. Ask for ellipsoidal heights on "
                    "the realization the grid is defined on (NAD83(2011) for NAVD88).", sel)
    if tt is None and _needs_epoch(t, src, dst):
        raise EpochRequiredError(
            f"the operation {sel['chosen']['name']!r} depends on time, or one of the frames is "
            "dynamic. Pass coord_epoch, the epoch of the source coordinates in decimal years. "
            "Without it PROJ evaluates at the operation's own reference epoch.", sel)
    out = _run(t, xa, ya, za, tt)
    xo, yo, zo = (np.asarray(v, dtype="float64") for v in out[:3])
    args = (xa, ya, za) if tt is None else (xa, ya, za, tt)
    for v in (xo, yo, zo):
        _require_finite(v, ok, "points", sel, t, args)
    # a frame change may be a registered null operation; a vertical change may not
    if ok.any() and _vertical_name(src) != _vertical_name(dst) and np.all(zo[ok] == za[ok]):
        raise NotConvertedError(
            f"{src.name!r} -> {dst.name!r} changed no height at any of {int(ok.sum())} points "
            f"through {sel['chosen']['name']!r}, although the vertical references differ.", sel)
    xo, yo, zo = (np.where(ok, v, np.nan) for v in (xo, yo, zo))
    rec = transform_record(t, sel, source_crs=src, target_crs=dst, coord_epoch_in=tt,
                           coord_epoch_out=tt, offsets={"dz": zo - za})
    return (xo, yo, zo), rec


def frame_shift(lon, lat, h, *, src_crs, dst_crs, src_coord_epoch=None, require_operation=None,
                allow_unknown_accuracy: bool = False, on_ambiguous: str = "raise",
                max_accuracy_m: float | None = MAX_ACCURACY_M,
                accuracy_tolerance_m: float = ACCURACY_TOLERANCE_M,
                ambiguity_threshold_m: float = AMBIGUITY_THRESHOLD_M, fetch: str = "auto"):
    """East, north and up displacement of points between two reference frames.

    The points are given as longitude, latitude and ellipsoidal height in the
    geodetic frame of ``src_crs``. They are converted to the geodetic frame
    of ``dst_crs`` at ``src_coord_epoch``. The displacement is the difference
    of the two sets of coordinates, read as Earth-centered positions on each
    frame's own ellipsoid, in the local east, north, up axes at the source
    point. Adding it to a position expressed in ``src_crs`` gives the
    position expressed in ``dst_crs``.

    Vertical datums take no part: only the geodetic frames of the two CRSs
    are used. Use :func:`height_offset` for a vertical reference.

    Parameters
    ----------
    lon, lat, h : arrays, degrees and meters.
    src_crs, dst_crs : a geographic, projected or compound CRS. Its
        geodetic frame is used. A geocentric CRS is refused.
    src_coord_epoch : decimal year, scalar or per point. Required when the
        selected operation depends on time, or when either frame is dynamic.
        It may be left out between two frames fixed to one plate.
    Other arguments as in :func:`select_route`.

    Returns
    -------
    ((dE, dN, dU), record)
    """
    src, dst = _crs(src_crs), _crs(dst_crs)
    if src.geodetic_crs is None or dst.geodetic_crs is None:
        raise ValueError("src_crs and dst_crs must each have a geodetic frame")
    for label, c in (("src_crs", src), ("dst_crs", dst)):
        if not c.geodetic_crs.is_geographic:
            raise ValueError(
                f"{label} {c.name!r} is geocentric (X, Y, Z). frame_shift takes longitude, "
                "latitude and ellipsoidal height: give the geographic CRS of the frame.")
    s3, d3 = src.geodetic_crs.to_3d(), dst.geodetic_crs.to_3d()
    lo, la, ha = (np.asarray(v, dtype="float64") for v in (lon, lat, h))
    if not (lo.shape == la.shape == ha.shape):
        raise ValueError(f"lon, lat and h differ in shape: {lo.shape}, {la.shape}, {ha.shape}")
    tt = None if src_coord_epoch is None else epoch_array(src_coord_epoch, lo.shape,
                                                           "src_coord_epoch")
    ok = np.isfinite(lo) & np.isfinite(la) & np.isfinite(ha)
    bounds = _bounds_of_rows(lo, la, ok, s3.to_2d())
    if _same_datum(s3, d3):
        zero = np.where(ok, 0.0, np.nan)
        sel = {"aoi_bounds_4326": list(bounds), "route_source": "none"}
        rec = transform_record(
            None, sel, source_crs=s3, target_crs=d3, coord_epoch_in=tt, coord_epoch_out=tt,
            offsets={"dE": zero, "dN": zero, "dU": zero})
        rec["time_dependent"] = False
        return (zero, zero.copy(), zero.copy()), rec
    probe = (0.5 * (bounds[0] + bounds[2]), 0.5 * (bounds[1] + bounds[3]),
             float(np.nanmedian(ha[ok])) if ok.any() else 0.0,
             None if tt is None else float(np.median(tt[ok] if ok.any() else tt)))
    t, sel = select_route(s3, d3, bounds, require_operation=require_operation,
                          on_ambiguous=on_ambiguous, max_accuracy_m=max_accuracy_m,
                          accuracy_tolerance_m=accuracy_tolerance_m,
                          ambiguity_threshold_m=ambiguity_threshold_m,
                          allow_unknown_accuracy=allow_unknown_accuracy, fetch=fetch, probe=probe)
    if tt is None and _needs_epoch(t, s3, d3):
        raise EpochRequiredError(
            f"the operation {sel['chosen']['name']!r} depends on time, or one of the frames is "
            "dynamic. Pass src_coord_epoch, the epoch of the coordinates in decimal years. "
            "Without it PROJ evaluates at the operation's own reference epoch.", sel)
    out = _run(t, lo, la, ha, tt)
    lo2, la2, h2 = (np.asarray(v, dtype="float64") for v in out[:3])
    args = (lo, la, ha) if tt is None else (lo, la, ha, tt)
    for v in (lo2, la2, h2):
        _require_finite(v, ok, "points", sel, t, args)
    X0, Y0, Z0 = _geodetic_to_ecef(lo, la, ha, *_ellipsoid_params(s3))
    X1, Y1, Z1 = _geodetic_to_ecef(lo2, la2, h2, *_ellipsoid_params(d3))
    dE, dN, dU = ecef_to_enu(X1 - X0, Y1 - Y0, Z1 - Z0, lo, la)
    dE, dN, dU = (np.where(ok, v, np.nan) for v in (dE, dN, dU))
    rec = transform_record(t, sel, source_crs=s3, target_crs=d3, coord_epoch_in=tt,
                           coord_epoch_out=tt, offsets={"dE": dE, "dN": dN, "dU": dU})
    rec["time_dependent"] = _needs_epoch(t, s3, d3)
    return (dE, dN, dU), rec
