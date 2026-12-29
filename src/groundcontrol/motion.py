"""Move points between coordinate epochs, then convert them to another frame.

A frame conversion alone leaves a point at the coordinate epoch it came
with. Where the ground moves inside the target frame (a plate boundary, or
any dynamic target frame) the points must also be moved to the epoch of the
data they are compared with. :func:`to_frame_at_epoch` does both in one
call, with the existing functions of this package:

1. convert the points to the geographic form of the dynamic frame, at their
   own epochs (:func:`groundcontrol.transform.transform_xyz`);
2. interpolate observed station velocities at each point
   (:func:`groundcontrol.velocity.interpolate_velocity`) and move each point
   to ``target_epoch`` in that frame (:func:`groundcontrol.crs.propagate_epoch`);
3. convert to ``dst_crs`` at ``target_epoch``.

What it does not model, and says so in its record: earthquake steps and
postseismic motion (a secular velocity leaves them out), and motion already
removed from the points by an earlier correction.
"""

from __future__ import annotations

import copy
import hashlib
import logging
import os
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd
from pyproj import CRS
from pyproj.exceptions import ProjError

from . import crs as _crs_mod
from . import motion_state as _ms
from . import transform as _t
from . import velocity as _v

logger = logging.getLogger(__name__)
logger.addHandler(logging.NullHandler())

__all__ = ["to_frame_at_epoch", "to_reference", "merge_records",
           "CORRECTION_MOTION_SOURCE_KEYS", "PLATE_MODELS", "STEP_SIZE_THRESHOLD_MM", "UP_EPOCH_THRESHOLD_M",
           "MotionUnavailable", "MOTION_CHOICES", "REFUSAL_REASONS", "STATION_FRAMES",
           "AUTO_WIDE_RADIUS_KM", "TIER_CODES", "TIERS_AT_TARGET_EPOCH", "TIERS_MOVED", "moved_marks"]

#: Station velocity tables accepted, and the frame their velocities are in.
#: A plate-fixed table (NGL ``NA``, ``PA``, ...) leaves the plate motion out
#: and is refused.
STATION_FRAMES = {"IGS14": "EPSG:7912", "IGS20": "EPSG:9989"}

#: Frame families a station table in :data:`STATION_FRAMES` may be used in.
_MOTION_FAMILIES = ("itrf", "wgs84")

#: Events listed in the record at most (largest magnitude first).
_MAX_EVENTS = 25

#: An earthquake counts toward the state line when its rough size at a station in range is
#: at least this. The size is a rule of thumb, not a measured offset: 1 mm at the catalog's
#: own distance limit, 10^(0.5 M - 0.8) km, growing with the inverse square of distance.
STEP_SIZE_THRESHOLD_MM = 10.0

#: Station up motion removed back to a reference epoch, above which the record says that
#: the move rests on that epoch (see ``survey_epoch``).
UP_EPOCH_THRESHOLD_M = 0.02

#: a horizontal rate above this (m/yr) of an ITRF2014-fixed point in a frame means the
#: frame moves with a plate
_PLATE_RATE_M_PER_YR = 0.005

#: datum names of the global frames: no plate motion is removed by being on one
_GLOBAL_DATUM = re.compile(
    r"international terrestrial reference frame|world geodetic system 1984|\bigs\d|\bigb\d")

#: Codes of ``record['row_tier']``: how each row reached the target.
TIER_CODES = {"not_converted": 0, "stations": 1, "plate_model": 2, "rigid": 3,
              "named_operation": 4, "no_move_needed": 5, "stations_wide": 6}

#: Tiers whose rows a velocity moved to the target epoch.
TIERS_MOVED = frozenset(("stations", "stations_wide", "plate_model"))

#: Tiers whose rows are at the target epoch: moved there, or there already.
#: ``rigid`` and ``named_operation`` rows were converted at their own epoch
#: and are not in it; what motion they still hold is in the state lines.
TIERS_AT_TARGET_EPOCH = TIERS_MOVED | {"no_move_needed"}

#: The wide station search radius ``to_reference(motion='auto')`` uses by default.
AUTO_WIDE_RADIUS_KM = 200.0

#: plate models that ``plate_model`` accepts by name
PLATE_MODELS = ("itrf2020",)


class MotionUnavailable(_t.TransformRefused):
    """The points cannot be moved to the target epoch as asked.

    ``reason`` is one of :data:`REFUSAL_REASONS`, for a caller that handles
    some refusals (a machine with no cached station table) and not others.
    """

    def __init__(self, message: str, diag: dict | None = None, reason: str | None = None):
        super().__init__(message, diag)
        if reason is not None and reason not in REFUSAL_REASONS:
            raise ValueError(f"unknown refusal reason {reason!r}")
        self.reason = reason


#: values of ``MotionUnavailable.reason``
REFUSAL_REASONS = ("station_table_missing", "station_table_fetch_failed", "station_frame",
                   "frame_not_supported", "rows_not_moved", "mixed_tiers",
                   "correction_motion_not_stated", "correction_reference_not_stated",
                   "correction_reference")


def _stats(v) -> dict | None:
    v = np.asarray(v, dtype="float64")
    v = v[np.isfinite(v)]
    if not v.size:
        return None
    return {"min": float(v.min()), "median": float(np.median(v)), "max": float(v.max()),
            "max_abs": float(np.abs(v).max())}


def _same_crs(texts) -> bool:
    """Whether the WKT strings of several records describe one CRS.

    Two CRSs can share a name and differ (a projected CRS with another false
    easting), and one CRS read back from a file has other WKT text than the
    same CRS built from its code. The strings are therefore compared as CRSs.
    """
    texts = sorted(set(texts))
    first = CRS.from_wkt(texts[0])
    return all(first.equals(CRS.from_wkt(t)) for t in texts[1:])


def _network_off(network) -> bool:
    if network is None:
        return _t._network_env_off()
    return not bool(network)


def _cache_path(name: str) -> Path:
    from .sources.checkpoints_3dep import cache_dir
    return cache_dir() / name


def _file_info(path: Path, text: str) -> dict:
    return {"path": str(path),
            "sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
            "file_time_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ",
                                           time.gmtime(os.path.getmtime(path)))}


def _no_stations(frame) -> pd.DataFrame:
    """A station table with no station, for a call that consults none."""
    none = pd.DataFrame({"sta": pd.Series(dtype=object),
                         **{c: pd.Series(dtype="float64")
                            for c in ("lon", "lat", "vel_e", "vel_n", "vel_u")}})
    none.attrs["frame"] = _frame_name(frame or "IGS14")
    return none


def _station_table(stations, station_frame, network) -> tuple[pd.DataFrame, dict]:
    """The station velocity table and where it came from."""
    from .sources import ngl

    off = _network_off(network)
    if stations is None:
        frame = "IGS14" if station_frame is None else _frame_name(station_frame)
        _check_station_frame(frame)
        path = _cache_path(f"ngl_midas_{frame}.txt")
        if off:
            if not path.exists():
                raise MotionUnavailable(
                    f"the network is off and no station velocity table is cached at {path}. "
                    f"Run groundcontrol.sources.ngl.read_midas({frame!r}) once on a machine "
                    "with network access, or pass stations= as a table or a file path.",
                    {"station_frame": frame, "cache": str(path)}, "station_table_missing")
            text = path.read_text()
            source = "cache (network off)"
        else:
            try:
                text = ngl._midas_text(frame)
            except Exception as exc:  # a failed refresh is not an empty table
                raise MotionUnavailable(
                    f"the station velocity table for {frame} could not be fetched ({exc}). "
                    + (f"A copy is cached at {path}: pass network=False to use it."
                       if path.exists() else "No cached copy exists."),
                    {"station_frame": frame, "cache": str(path)},
                    "station_table_fetch_failed") from exc
            source = "NGL MIDAS"
        info = {"source": source, "frame": frame, **_file_info(path, text)}
        return ngl.parse_midas(text), info
    if isinstance(stations, (str, os.PathLike)):
        if station_frame is None:
            raise MotionUnavailable(
                "stations= is a file and station_frame= is not stated. State the frame the "
                f"velocities are in (one of {sorted(STATION_FRAMES)}); it is never guessed.", {},
                "station_frame")
        frame = _frame_name(station_frame)
        _check_station_frame(frame)
        path = Path(stations)
        text = path.read_text()
        return ngl.parse_midas(text), {"source": "file", "frame": frame, **_file_info(path, text)}
    stated = stations.attrs.get("frame")
    if station_frame is not None and stated and _frame_name(station_frame) != _frame_name(stated):
        raise MotionUnavailable(
            f"station_frame={station_frame!r} and the table's own frame {stated!r} disagree. "
            "State one frame for the station velocities.", {}, "station_frame")
    frame = station_frame if station_frame is not None else stated
    if frame is None:
        raise MotionUnavailable(
            "stations= is a table with no stated frame. Pass station_frame= (one of "
            f"{sorted(STATION_FRAMES)}); a plate-fixed table would leave the plate motion out.",
            {}, "station_frame")
    frame = _frame_name(frame)
    _check_station_frame(frame)
    cols = [c for c in ("sta", "lon", "lat", "vel_e", "vel_n", "vel_u", "duration_yr")
            if c in stations.columns]
    digest = hashlib.sha256(
        pd.util.hash_pandas_object(stations[cols], index=False).to_numpy().tobytes()).hexdigest()
    return stations, {"source": "caller table", "frame": frame, "path": None, "sha256": digest,
                      "file_time_utc": None}


#: other names a caller may give for the frames of STATION_FRAMES
_FRAME_ALIASES = {"ITRF2014": "IGS14", "EPSG:7912": "IGS14", "ITRF2020": "IGS20",
                  "EPSG:9989": "IGS20"}


def _frame_name(frame) -> str:
    name = str(frame).strip().upper()
    return _FRAME_ALIASES.get(name, name)


def _plate_fixed(crs: CRS, mid, epoch: float) -> bool:
    """Whether ``crs`` is on a frame that moves with a plate.

    PROJ's dynamic flag does not say: the ETRF frames are flagged dynamic and
    move with Eurasia, and the WGS 84 ensemble is not flagged and moves with
    no plate. Every ITRF, IGS and WGS 84 realization is global, by datum
    name. Any other frame is measured: a point held fixed in ITRF2014 moves
    through a plate-fixed frame at the plate's rate (8 mm/yr or more inside
    the areas of use of the national frames), and realizations of one global
    frame differ far less than :data:`_PLATE_RATE_M_PER_YR` outside the ITRF
    family. The answer is about the frame, not about which plate a point is
    on: a point in Hawaii is not fixed in a North America frame.
    """
    if _GLOBAL_DATUM.search(_t._datum_name(crs).lower()):
        return False
    if _t._frame_family(crs) == "nad83_2011":
        return True
    rate = None if mid is None else _enu_rate(
        *mid, CRS.from_user_input(STATION_FRAMES["IGS14"]), _geographic_3d(crs), epoch)
    if rate is None:
        return not _t._is_dynamic(crs)
    return bool(np.hypot(rate[0], rate[1]) > _PLATE_RATE_M_PER_YR)


#: how close a frame's own rate must be to a plate's (m/yr), and how much closer than to the
#: next plate's. In Europe the Eurasia and Amur plates are under 3 mm/yr apart.
_PLATE_MATCH_M_PER_YR = 0.004
_PLATE_MARGIN_M_PER_YR = 0.002

#: frames fixed to a plate by definition, by datum name. Their published rates differ from
#: the model's pole for that plate by up to a few mm/yr, which is as near as another
#: plate's rate in places (NAD83(2011) in New England, NAD83(CSRS) in Quebec, ETRF in
#: Fennoscandia), so the measured match is not used for them.
_PLATE_BY_DEFINITION = (
    (re.compile(r"nad83 \(national spatial reference system 2011\)"), "NOAM"),
    (re.compile(r"north american datum of 1983 \(csrs\) version \d+"), "NOAM"),
    (re.compile(r"european terrestrial reference frame \d{4}"), "EURA"),
)


def _frame_plate(crs: CRS, mid, epoch: float) -> str | None:
    """The ITRF2020 plate motion model plate a plate-fixed frame moves with, or None.

    Measured, as :func:`_plate_fixed` is: a point held fixed in ITRF2014
    moves through the frame at minus the plate's rate, and that rate is
    compared with each modeled plate's at ``mid``. None when no plate matches
    within :data:`_PLATE_MATCH_M_PER_YR`, or the next plate is less than
    :data:`_PLATE_MARGIN_M_PER_YR` further off. The frames of
    :data:`_PLATE_BY_DEFINITION` (NAD83(2011), NAD83(CSRS) v2 on, ETRF) are not measured.
    """
    name = _t._datum_name(crs).removesuffix(" ensemble").strip().lower()
    for pattern, plate in _PLATE_BY_DEFINITION:
        if pattern.fullmatch(name):
            return plate
    if mid is None:
        return None
    rate = _enu_rate(*mid, CRS.from_user_input(STATION_FRAMES["IGS14"]), _geographic_3d(crs),
                     epoch)
    if rate is None:
        return None
    miss = []
    for code in _crs_mod.ITRF2020_PMM_DEG_PER_MYR:
        ve, vn, _ = _crs_mod.ITRF2020PMM(code).velocity_enu(
            np.array([mid[0]]), np.array([mid[1]]), np.array([mid[2]]))
        miss.append((float(np.hypot(ve[0] + rate[0], vn[0] + rate[1])), code))
    miss.sort()
    if miss[0][0] > _PLATE_MATCH_M_PER_YR:
        return None
    if miss[1][0] - miss[0][0] < _PLATE_MARGIN_M_PER_YR:
        return None
    return miss[0][1]


def _row_plates(src: CRS, x, y) -> np.ndarray | None:
    """The modeled plate each row lies on (None for a row on none), or None if not found."""
    try:
        geog = src.geodetic_crs
        lon, lat = x, y
        if not (src.is_geographic and src.equals(geog)):
            from pyproj import Transformer
            lon, lat = Transformer.from_crs(src, geog, always_xy=True).transform(x, y)[:2]
        return _crs_mod.assign_plate(lon, lat)
    except Exception as exc:
        logger.info("no plate assignment for the rows: %s", exc)
        return None


def _one_lonlat(src: CRS, x, y, z, epochs):
    """Longitude, latitude and height of one representative row, or None."""
    k = int(np.argsort(x)[x.size // 2])
    geog = _geographic_3d(src)
    if src.equals(geog):
        return float(x[k]), float(y[k]), float(z[k])
    try:
        (lo, la, hh), _ = _quiet(_t.transform_xyz, x[k:k + 1], y[k:k + 1], z[k:k + 1],
                                 src_crs=src, dst_crs=geog, coord_epoch=epochs[k:k + 1])
    except Exception as exc:
        logger.info("no geographic position for the frame check: %s", exc)
        return None
    return float(lo[0]), float(la[0]), float(hh[0])


def _check_epochs(name: str, values) -> None:
    """Epochs are decimal years. A date typed as 20220101 moves a point 700 km."""
    v = np.asarray(values, dtype="float64")
    v = v[np.isfinite(v)]
    if v.size and (v.min() < 1900.0 or v.max() > 2200.0):
        raise ValueError(f"{name} must be decimal years between 1900 and 2200 "
                         f"(got {v.min():g} to {v.max():g})")


def _check_station_frame(frame: str) -> None:
    if frame not in STATION_FRAMES:
        raise MotionUnavailable(
            f"station frame {frame!r} is not one of {sorted(STATION_FRAMES)}. Velocities in a "
            "plate-fixed frame leave the plate motion out (decimeters per decade), so only "
            "tables in an ITRF realization are used.", {"station_frame": frame},
            "station_frame")


def _geographic_3d(crs: CRS) -> CRS:
    """The geographic 3D CRS (longitude, latitude, ellipsoidal height) of a CRS's frame."""
    g = crs.geodetic_crs
    if g is None:
        raise MotionUnavailable(f"{crs.name!r} has no geodetic frame.", {}, "frame_not_supported")
    if g.is_geocentric:
        from pyproj.crs import GeographicCRS
        g = GeographicCRS(name=g.name, datum=g.datum)
    return g if len(g.axis_info) == 3 else g.to_3d()


def _enu_rate(lon, lat, h, src: CRS, dst: CRS, epoch: float, **route) -> np.ndarray | None:
    """Velocity in ``dst`` (E, N, U, m/yr) of a point held fixed in ``src``.

    A central difference of the conversion over one year about ``epoch``.
    None when no route is selected.
    """
    try:
        pts = []
        for te in (epoch - 0.5, epoch + 0.5):
            (lo, la, hh), _ = _quiet(_t.transform_xyz, [lon], [lat], [h], src_crs=src,
                                     dst_crs=dst, coord_epoch=te, **route)
            pts.append((float(lo[0]), float(la[0]), float(hh[0])))
    except Exception as exc:  # recorded as unknown, never as zero
        logger.info("rate of %s in %s not computed: %s", src.name, dst.name, exc)
        return None
    a, e2 = _t._ellipsoid_params(dst)
    phi = np.radians(pts[0][1])
    w = np.sqrt(1.0 - e2 * np.sin(phi) ** 2)
    n_rad, m_rad = a / w, a * (1.0 - e2) / w ** 3
    return np.array([np.radians(pts[1][0] - pts[0][0]) * (n_rad + h) * np.cos(phi),
                     np.radians(pts[1][1] - pts[0][1]) * (m_rad + h),
                     pts[1][2] - pts[0][2]])


def _quiet(fn, *args, **kwargs):
    """Call ``fn`` without the unvalidated-route warning (the label is in the record)."""
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", _t.UnvalidatedRouteWarning)
        return fn(*args, **kwargs)


#: a line of the NGL step catalog: station, date (YYMMMDD), type 1 or 2
_STEP_LINE = re.compile(r"^[ \t]*\S+[ \t]+\d{2}[A-Za-z]{3}\d{2}[ \t]+[12][ \t]+\S", re.MULTILINE)


def _step_events(ids, lo: float, hi: float, network) -> dict:
    """Earthquake steps NGL lists for ``ids`` inside ``(lo, hi)``. Not a guard."""
    from .sources import ngl

    out = {"state": "not modeled",
           "note": ("a secular velocity leaves out earthquake steps and postseismic motion; "
                    "the step list has dates and magnitudes, no amplitudes"),
           "interval": [float(lo), float(hi)], "n_stations_in_range": int(len(ids)),
           "n_stations_with_event": None, "n_events": None, "events": None,
           "size_rule": ("rough, not measured: 1 mm at 10^(0.5 M - 0.8) km from the epicenter, "
                         "times the inverse square of distance, at the station in range "
                         "nearest the epicenter, not at the points. The catalog gives no "
                         "epicenter position, so an event under the points with no station "
                         "near it is listed and may not reach the state line"),
           "size_threshold_mm": STEP_SIZE_THRESHOLD_MM, "n_events_over_threshold": None,
           "largest": None}
    path = _cache_path("ngl_steps.txt")
    off = _network_off(network)
    try:
        # with the network on, the cache's own age rule decides whether to download again: a
        # catalog older than the points would leave out the earthquakes since
        text = path.read_text() if off else ngl._steps_text()
        # the whole file is checked, not the lines of these stations: a catalog may list
        # none of them, but an empty file or an error page says nothing about any
        if not _STEP_LINE.search(text):
            raise ValueError("no step line in the catalog")
        want = {str(i).strip().upper() for i in ids}
        lines = [ln for ln in text.splitlines() if ln[:4].strip().upper() in want]
        steps = ngl.parse_steps("\n".join(lines))
        source = (_file_info(path, text) if path.exists()
                  else {"path": None, "sha256": None, "file_time_utc": None})
    except Exception as exc:
        out["catalog"] = f"not available ({type(exc).__name__})"
        if isinstance(exc, ValueError):         # the file was read and is not a catalog
            out["catalog"] = f"not available ({type(exc).__name__}: {exc})"
        elif not off and path.exists():
            out["catalog"] += f". A copy is cached at {path}: pass network=False to use it"
        return out
    steps = steps[steps["type"] == 2]
    if len(steps):
        from .crs import decyear
        yr = decyear(steps["date"]).to_numpy()
        steps = steps[(yr > lo) & (yr < hi)]
    out["catalog"] = {"source": "cache (network off)" if off else "NGL steps", **source,
                      "age_days": None if source["path"] is None else round(
                          (time.time() - os.path.getmtime(path)) / 86400.0, 1)}
    out["n_stations_with_event"] = int(steps["sta"].nunique())
    events = []
    for eid, g in steps.groupby("event_id"):
        mag, near = float(g["magnitude"].iloc[0]), float(g["distance_km"].min())
        size = None      # unknown size counts as over the threshold
        if np.isfinite(mag) and np.isfinite(near):
            size = float((10.0 ** (0.5 * mag - 0.8) / max(near, 1.0)) ** 2)
        events.append({"event_id": str(eid), "date": str(g["date"].iloc[0].date()),
                       "magnitude": mag, "nearest_station_to_epicenter_km": near,
                       "n_stations": int(g["sta"].nunique()), "rough_size_mm": size,
                       "over_threshold": size is None or size >= STEP_SIZE_THRESHOLD_MM})

    def by_magnitude(e):
        return (-e["magnitude"] if np.isfinite(e["magnitude"]) else np.inf, e["date"])

    out["n_events"] = len(events)
    over = [e for e in events if e["over_threshold"]]
    out["n_events_over_threshold"] = len(over)
    if over:
        known = [e for e in over if e["rough_size_mm"] is not None]
        if known:
            big = max(known, key=lambda e: e["rough_size_mm"])
            # the rule is not good near the source: say no more than "over 100 mm" there
            size = (f"roughly {big['rough_size_mm']:.0f} mm" if big["rough_size_mm"] < 100.0
                    else "over 100 mm")
            text = (f"M{big['magnitude']:.1f} {big['date']}, {size} at a station "
                    f"{big['nearest_station_to_epicenter_km']:.0f} km from the epicenter")
            if len(known) < len(over):
                text += f"; {len(over) - len(known)} more of unknown size"
        else:
            big = sorted(over, key=by_magnitude)[0]
            mag = f"M{big['magnitude']:.1f}" if np.isfinite(big["magnitude"]) else "M unknown"
            text = f"{mag} {big['date']}, size unknown"
        out["largest"] = {"text": text, "rough_size_mm": big["rough_size_mm"]}
    # the listed events: those over the threshold first, then by magnitude
    events.sort(key=lambda e: (not e["over_threshold"],) + by_magnitude(e))
    out["events"] = events[:_MAX_EVENTS]
    return out


def to_frame_at_epoch(x, y, z, *, src_crs, dst_crs, coord_epoch, target_epoch,
                      stations=None, station_frame=None, vertical: str = "station",
                      plate_model=None, allow_mixed_tiers: bool = False,
                      on_unmoved: str = "raise", network=None,
                      radius_km: float = _v.DEFAULT_RADIUS_KM,
                      wide_radius_km: float | None = None,
                      min_stations: int = _v.DEFAULT_MIN_STATIONS,
                      max_stations: int = _v.DEFAULT_MAX_STATIONS, method: str = "median",
                      spread_threshold_mm_yr: float = _v.DEFAULT_SPREAD_THRESHOLD_MM_YR,
                      exclude_moving_mm_yr: float | None = None,
                      min_duration_yr: float | None = None, correction=None,
                      correction_motion: str | None = None,
                      epoch_basis: str | None = None, correction_motion_enu=None,
                      correction_motion_source: dict | None = None,
                      correction_motion_up: str | None = None, survey_epoch=None, **route):
    """Move points to ``target_epoch`` and convert them to ``dst_crs``.

    One call for the route ``velocity.fill_velocities`` ->
    ``crs.propagate_epoch`` -> conversion at the target epoch (the
    ``'observed'`` route of :mod:`groundcontrol.motion_state`), on arrays.

    Parameters
    ----------
    x, y, z : arrays in ``src_crs`` axes (easting or longitude first), heights
        in meters. NaN in gives NaN out.
    src_crs, dst_crs : 3D or compound CRSs. At least one must be a dynamic
        frame (an ITRF or a WGS 84 realization): the points are moved in the
        source frame when it is dynamic, otherwise in the target frame.
    coord_epoch : decimal year of the source coordinates, scalar or per point.
    target_epoch : decimal year the result is at. For a raster this is its
        coordinate epoch, not its acquisition time.
    stations : station velocity table. None reads NGL's MIDAS table for
        ``station_frame`` (default IGS14) through the package cache; with the
        network off (``network=False``, or ``PROJ_NETWORK=OFF`` when
        ``network`` is None) the cached copy is used whatever its age. A file
        path pins a table; a DataFrame needs ``lon``, ``lat``, ``vel_e``,
        ``vel_n``, ``vel_u`` (m/yr). With a path or a DataFrame the frame
        must be stated.
    station_frame : frame of the station velocities, one of
        :data:`STATION_FRAMES`. A plate-fixed table is refused.
    vertical : ``'station'`` (default) applies the interpolated station up
        rate with the horizontal rates, as ``fill_velocities`` followed by
        ``propagate_epoch`` does. Rows whose stations disagree on the up rate
        by more than ``spread_threshold_mm_yr`` are still moved; the record
        counts them under ``up_spread``. ``'frame'`` moves heights only by
        what the frame conversion at ``target_epoch`` gives: the station up
        rate is set to zero in the dynamic frame and reported.
    plate_model : a plate motion model for rows with too few stations: an
        object with ``velocity_enu(lon, lat, h)``, or ``'itrf2020'`` for the
        ITRF2020 plate motion model with each point on the plate it lies in
        (a point on no modeled plate gets no velocity). It removes the rigid
        plate motion only. None (default): such rows are not moved. A table
        that takes some rows from stations and some from the model is refused
        unless ``allow_mixed_tiers=True``.
    on_unmoved : ``'raise'`` (default) refuses when any finite row cannot be
        moved; ``'nan'`` returns NaN for those rows. No mode returns moved and
        unmoved rows together.
    radius_km, min_stations, max_stations, method, spread_threshold_mm_yr,
    exclude_moving_mm_yr : as in
        :func:`groundcontrol.velocity.interpolate_velocity`.
    min_duration_yr : drop stations with a shorter series (needs the table's
        ``duration_yr`` column). None keeps all.
    correction, correction_motion, epoch_basis : the caller's statements for
        the motion record, passed to
        :func:`groundcontrol.motion_state.motion_record`: a geolocation
        correction already applied to the points, what motion it holds, and
        whether ``target_epoch`` is the reference surface's ``'declared'`` or
        ``'assumed'`` epoch. They change no coordinate.
    wide_radius_km : a second, wider station search for rows that
        ``radius_km`` leaves with too few stations (200 is the value checked
        on real data). The same nearest-station rule runs within this
        radius, and its result is used only where the stations found agree
        to within ``spread_threshold_mm_yr``, horizontally and in up (the
        record counts the rows refused for this under ``wide_search``). Off
        by default. Rows it fills are moved like any station row,
        counted under ``tiers['observed_wide']`` (not under ``tiers['observed']``) and the ``STATION VELOCITY
        FROM A WIDE SEARCH`` line, and marked ``stations_wide`` in
        ``row_tier``. Rows it also leaves empty go on to ``plate_model``.
    survey_epoch : the date the reference surface was surveyed (decimal year,
        one value or one per row), for a surface whose heights are the ground
        as it was on that date although its label says ``target_epoch``
        (control heights from a model with no vertical motion). With it, east
        and north still go to ``target_epoch`` and the station up rate is
        applied only from each row's epoch to ``survey_epoch``. Without it the
        up rate is applied to ``target_epoch``, and rows where that removes
        more than 2 cm are counted under the ``UP MOVE RESTS ON THE REFERENCE
        EPOCH`` line. A row with a NaN survey date is treated as without one.
        A dated row already at ``target_epoch`` still needs a station up rate
        for its height. With no stations in range it counts as not moved,
        like any other row without a velocity. A row that takes ``plate_model``
        moves to ``target_epoch`` in all three components, whatever its
        survey date.
        Needs ``vertical='station'``. This changes heights.
    correction_motion_enu : the motion term of a correction declared
        ``correction_motion='crossing_average'``, per row: ``(east, north)``
        or ``(east, north, up)`` in meters, in the sign of the correction's
        own shift (the correction that moved the points holds this much
        average motion; shift minus term is pointing only). With it the
        motion is removed once: each row the station route moves, or that
        needs no move, is first moved by minus its term, then by its own
        station velocity, looked up at the position without the term. A row with a NaN term keeps the points as given
        and is counted in the ``MOTION COUNTED TWICE`` line; a NaN in any
        component, up included, makes the whole row's term unknown. Rows that fall
        to a plate model keep the term, as the rigid route does. That is
        right for a term that holds motion inside the plate only; a term
        solved in a global frame holds plate motion too, and a plate model
        named with it removes that part twice with no line saying so. Without an
        up component the up shift is left as given and the record says so.
        This changes coordinates.
    correction_motion_source : required with ``correction_motion_enu``: a
        dict naming the term (keys in :data:`CORRECTION_MOTION_SOURCE_KEYS`).
        It is copied into the record, not interpreted.
    correction_motion_up : what motion the correction holds in up, when that
        differs from ``correction_motion`` (a table whose east and north
        term was already taken out: ``correction_motion='none'``,
        ``correction_motion_up='crossing_average'``).
    **route : passed to :func:`groundcontrol.transform.transform_xyz`
        (``require_operation``, ``max_accuracy_m``, ``geoid``, ``fetch``, ...).

    Returns
    -------
    ((x, y, z), record) in ``dst_crs``. Rows not moved are NaN in the arrays
    and counted in the record. ``displacement_m`` is the move in the dynamic
    frame (it holds the plate motion); ``displacement_in_plate_fixed_frame_m``
    is what is left of it in the plate-fixed frame, the difference from a
    conversion of each point at its own epoch. ``motion_provenance`` is the
    :func:`groundcontrol.motion_state.motion_record` of the call and ``state``
    its fixed state lines.
    """
    import geopandas as gpd


    if vertical not in ("frame", "station"):
        raise ValueError(f"vertical must be 'frame' or 'station', got {vertical!r}")
    if on_unmoved not in ("raise", "nan"):
        raise ValueError(f"on_unmoved must be 'raise' or 'nan', got {on_unmoved!r}")
    target_epoch = float(target_epoch)
    if not np.isfinite(target_epoch):
        raise ValueError(f"target_epoch must be finite, got {target_epoch!r}")
    unknown = sorted(set(route) - set(_ROUTE_KEYS))
    if unknown:
        raise TypeError(f"to_frame_at_epoch() got unexpected keyword argument(s) {unknown}")
    if wide_radius_km is not None and not wide_radius_km > radius_km:
        raise ValueError(f"wide_radius_km={wide_radius_km!r} must be larger than "
                         f"radius_km={radius_km!r}")
    if isinstance(plate_model, str):
        if plate_model.lower() not in PLATE_MODELS:
            raise ValueError(f"plate_model by name is one of {PLATE_MODELS}, got "
                             f"{plate_model!r}; or pass an object with velocity_enu()")
        # the ITRF2020 plate motion model, each point on the plate it lies in
        plate_model = _crs_mod.ITRF2020PMM(None)
    src, dst = _t._crs(src_crs), _t._crs(dst_crs)
    xa, ya, za = (np.asarray(v, dtype="float64") for v in (x, y, z))
    if not (xa.shape == ya.shape == za.shape):
        raise ValueError(f"x, y and z differ in shape: {xa.shape}, {ya.shape}, {za.shape}")
    shape = xa.shape
    xa, ya, za = xa.ravel(), ya.ravel(), za.ravel()
    ce = np.broadcast_to(np.asarray(coord_epoch, dtype="float64"), shape).ravel().copy()
    _check_epochs("target_epoch", target_epoch)
    _check_epochs("coord_epoch", ce)
    finite_in = np.isfinite(xa) & np.isfinite(ya) & np.isfinite(za)
    n = xa.size
    survey = None
    if survey_epoch is not None:
        if vertical != "station":
            raise ValueError("survey_epoch limits the station up rate, and vertical='frame' "
                             "applies none")
        survey = np.broadcast_to(np.asarray(survey_epoch, dtype="float64"), shape).ravel()
        _check_epochs("survey_epoch", survey)
    term = _motion_term(correction_motion_enu, correction_motion_source, correction,
                        correction_motion, shape)
    if term is not None:
        correction_motion_source = term[4]
        if term[3] and vertical != "station":
            raise ValueError("correction_motion_enu has an up component and vertical='frame': "
                             "taking the correction's up motion out with no station up rate "
                             "to replace it removes up motion zero times. Pass (east, north) "
                             "only, or vertical='station'.")
        if term[3] and correction_motion_up not in (None, "crossing_average"):
            raise ValueError("correction_motion_enu has an up component, so the correction "
                             "holds up motion: correction_motion_up must be "
                             f"'crossing_average', got {correction_motion_up!r}")

    if _t._is_dynamic(src):
        frame, moved_in = _geographic_3d(src), "source"
    elif _t._is_dynamic(dst):
        frame, moved_in = _geographic_3d(dst), "target"
    else:
        raise MotionUnavailable(
            f"neither {src.name!r} nor {dst.name!r} is a dynamic frame. Moving points between "
            "two coordinate epochs of plate-fixed frames is not done here.", {},
            "frame_not_supported")
    family = _t._frame_family(frame)
    if family not in _MOTION_FAMILIES:
        raise MotionUnavailable(
            f"the dynamic frame {frame.name!r} is not an ITRF or WGS 84 realization the "
            "station velocity tables are consistent with.", {"frame": frame.name},
            "frame_not_supported")
    if (src.equals(frame) and dst.equals(frame)
            and route.get("require_operation") is not None):
        raise _t.NoRouteError(
            f"require_operation={route['require_operation']!r} was given, and no conversion "
            f"runs between {src.name!r} and {dst.name!r}: the points are moved in that frame "
            "alone, so the named operation cannot be used.", {})

    ok = finite_in & np.isfinite(ce)
    # the default station table is read (and fetched, where no copy is cached) only when a row
    # needs a velocity: a row at the target epoch with no survey date to go to needs none
    wanted = ok & (target_epoch - ce != 0.0)
    if survey is not None:
        wanted |= ok & np.isfinite(survey) & (survey - ce != 0.0)
    if stations is None and not wanted.any():
        table, st_info = _station_table(_no_stations(station_frame), None, network)
        st_info = {**st_info, "source": "none: no row needed a station velocity"}
        n_table = 0
    else:
        table, st_info = _station_table(stations, station_frame, network)
        n_table = int(len(table))
        if min_duration_yr is not None:
            if "duration_yr" not in table.columns:
                raise ValueError("min_duration_yr needs a duration_yr column in the station "
                                 "table")
            table = table[pd.to_numeric(table["duration_yr"], errors="coerce")
                          >= min_duration_yr]

    # leg 1: to the geographic form of the dynamic frame, each point at its own epoch
    lon, lat, h = (np.full(n, np.nan) for _ in range(3))
    leg1 = None
    if ok.any():
        if src.equals(frame):
            lon[ok], lat[ok], h[ok] = xa[ok], ya[ok], za[ok]
        else:
            (lo, la, hh), leg1 = _quiet(_t.transform_xyz, xa[ok], ya[ok], za[ok], src_crs=src,
                                        dst_crs=frame, coord_epoch=ce[ok], **route)
            lon[ok], lat[ok], h[ok] = lo, la, hh

    # A correction's motion term comes out before the velocity lookup, so the lookup is at the
    # pointing-only position, the one a table with the term already taken out would give. Rows
    # that then do not take the station route get the position as given back, below.
    given = None
    if term is not None:
        has_term = ok & np.isfinite(term[0]) & np.isfinite(term[1]) & np.isfinite(term[2])
        if has_term.any():
            given = (lon.copy(), lat.copy(), h.copy())
            lon[has_term], lat[has_term], h[has_term] = _move_enu(
                frame, lon[has_term], lat[has_term], h[has_term],
                -term[0][has_term], -term[1][has_term], -term[2][has_term])

    # velocities at each point
    res = _v.interpolate_velocity(
        lon[ok], lat[ok], table, radius_km=radius_km, min_stations=min_stations,
        max_stations=max_stations, method=method, spread_threshold_mm_yr=spread_threshold_mm_yr,
        exclude_moving_mm_yr=exclude_moving_mm_yr)
    ve, vn, vu, sh, su = (np.full(n, np.nan) for _ in range(5))
    quality = np.full(n, "", dtype=object)
    for arr, col in ((ve, "vel_e"), (vn, "vel_n"), (vu, "vel_u"), (sh, "vel_spread_h"),
                     (su, "vel_spread_u")):
        arr[ok] = res[col].to_numpy(dtype="float64")
    quality[ok] = res["quality"].to_numpy(dtype=object)
    wide = np.zeros(n, dtype=bool)
    wide_disagree = 0
    if wide_radius_km is not None:
        # the same rule within a wider radius, for rows the first search left empty
        empty = ok & ~(np.isfinite(ve) & np.isfinite(vn) & np.isfinite(vu))
        if empty.any():
            res2 = _v.interpolate_velocity(
                lon[empty], lat[empty], table, radius_km=wide_radius_km,
                min_stations=min_stations, max_stations=max_stations, method=method,
                spread_threshold_mm_yr=spread_threshold_mm_yr,
                exclude_moving_mm_yr=exclude_moving_mm_yr)
            got = (np.isfinite(res2["vel_e"]) & np.isfinite(res2["vel_n"])
                   & np.isfinite(res2["vel_u"])).to_numpy()
            # a wide search is used only where its stations agree: far stations that differ
            # (a glacier monument among bedrock ones) say nothing about the point
            limit = spread_threshold_mm_yr / 1000.0
            # a spread that is not defined (one station, with min_stations=1) is no
            # disagreement, as in the first search
            agree = ~((res2["vel_spread_h"] > limit) | (res2["vel_spread_u"] > limit)).to_numpy()
            wide_disagree = int((got & ~agree).sum())
            got = got & agree            # not in place: pandas 3 hands out read-only arrays
            idx = np.flatnonzero(empty)[got]
            for arr, col in ((ve, "vel_e"), (vn, "vel_n"), (vu, "vel_u"), (sh, "vel_spread_h"),
                             (su, "vel_spread_u")):
                arr[idx] = res2[col].to_numpy(dtype="float64")[got]
            quality[idx] = res2["quality"].to_numpy(dtype=object)[got]
            wide[idx] = True
    station_up = vu.copy()
    observed = ok & np.isfinite(ve) & np.isfinite(vn) & np.isfinite(vu)
    dt = target_epoch - ce
    # the interval the up rate is applied over: to the target epoch, or to a stated survey date
    dt_up = dt.copy()
    dated = np.zeros(n, dtype=bool)
    if survey is not None:
        dated = ok & np.isfinite(survey)
        dt_up[dated] = survey[dated] - ce[dated]
    # a row at the target epoch whose height must still go to a survey date needs a velocity
    needs_move = ok & ((dt != 0.0) | (dated & (dt_up != 0.0)))
    rm = np.zeros(n, dtype=bool)
    if given is not None:
        # the term stays out only on rows the station route handles
        rm = has_term & (observed | ~needs_move)
        back = has_term & ~rm
        for arr, orig in zip((lon, lat, h), given):
            arr[back] = orig[back]
    modeled = np.zeros(n, dtype=bool)
    if plate_model is not None:
        need = ok & ~observed
        if need.any():
            pe, pn, pu = plate_model.velocity_enu(lon[need], lat[need], h[need])
            good = np.isfinite(pe) & np.isfinite(pn) & np.isfinite(pu)
            idx = np.flatnonzero(need)[good]
            ve[idx], vn[idx], vu[idx] = pe[good], pn[good], pu[good]
            modeled[idx] = True
    # a survey date limits the station up rate only: a plate-model row is moved to the target
    # epoch in all three components
    dated &= ~modeled
    dt_up[modeled] = dt[modeled]
    if vertical == "frame":
        vu = np.where(np.isfinite(vu), 0.0, vu)
    has_vel = ok & np.isfinite(ve) & np.isfinite(vn) & np.isfinite(vu)
    movable = has_vel | (ok & ~needs_move)

    tiers = {"observed": int((movable & needs_move & observed & ~wide).sum()),
             "plate_model": int((movable & needs_move & modeled).sum()),
             "no_move_needed": int((ok & ~needs_move).sum())}
    if wide_radius_km is not None:
        tiers["observed_wide"] = int((movable & needs_move & wide).sum())
    not_moved = {"no_velocity": int((ok & ~movable).sum()),
                 "no_coord_epoch": int((finite_in & ~np.isfinite(ce)).sum())}
    diag = {"tiers": tiers, "rows_not_moved": not_moved, "n_points": int(n),
            "station_table": st_info}
    n_station = int((movable & needs_move & observed).sum())      # both searches
    if n_station and tiers["plate_model"] and not allow_mixed_tiers:
        raise MotionUnavailable(
            f"{n_station} row(s) take a station velocity and {tiers['plate_model']} "
            f"a plate model ({getattr(plate_model, 'name', plate_model)!r}). In a deforming "
            "zone the two differ by centimeters per year. Pass allow_mixed_tiers=True to "
            "accept the mix, or plate_model=None to leave the sparse rows unmoved.", diag,
            "mixed_tiers")
    if (not_moved["no_velocity"] or not_moved["no_coord_epoch"]) and on_unmoved == "raise":
        within = f"{radius_km:g} km"
        if wide_radius_km is not None:
            within += (f" (or within {wide_radius_km:g} km, where {wide_disagree} row(s) had "
                       "stations that disagree)")
        raise MotionUnavailable(
            f"{not_moved['no_velocity']} of {n} row(s) have too few stations within "
            f"{within} for a velocity and {not_moved['no_coord_epoch']} have no "
            "coordinate epoch, so they cannot be moved to "
            f"{target_epoch:g}. Pass on_unmoved='nan' to get NaN for those rows, or a "
            "plate_model for the rows without stations.", diag, "rows_not_moved")

    # rows of the observed group: moved by a station velocity, or needing no move
    mv = movable & needs_move
    grp = movable & ~(mv & modeled)
    if (rm & ~grp).any():
        raise AssertionError("a row had its motion term taken out and is not on the station "
                             "route")

    # leg 2: move in the dynamic frame
    lon2, lat2, h2 = lon.copy(), lat.copy(), h.copy()
    vu_move = vu
    if dated.any():
        # east and north by the full interval; up for dated rows is added after the move
        vu_move = np.where(dated, 0.0, vu)
    if mv.any():
        gdf = gpd.GeoDataFrame(
            {"height": h[mv], "coord_epoch": ce[mv], "vel_e": ve[mv], "vel_n": vn[mv],
             "vel_u": vu_move[mv]}, geometry=gpd.points_from_xy(lon[mv], lat[mv]),
            crs=frame.to_2d())
        moved = _crs_mod.propagate_epoch(gdf, target_epoch, source_crs=frame, step_epochs=None,
                                         on_step_crossing="propagate", qc_frame_epoch=False)
        lon2[mv] = moved.geometry.x.to_numpy()
        lat2[mv] = moved.geometry.y.to_numpy()
        h2[mv] = moved["height"].to_numpy(dtype="float64")
    up_dated = dated & mv & np.isfinite(vu)
    h2[up_dated] += vu[up_dated] * dt_up[up_dated]
    for arr in (lon2, lat2, h2):
        arr[~movable] = np.nan

    # leg 3: to the target at the target epoch
    xo, yo, zo = (np.full(n, np.nan) for _ in range(3))
    leg3 = None
    if movable.any():
        if dst.equals(frame):
            xo[movable], yo[movable], zo[movable] = lon2[movable], lat2[movable], h2[movable]
        else:
            (a, b, c), leg3 = _quiet(_t.transform_xyz, lon2[movable], lat2[movable], h2[movable],
                                     src_crs=frame, dst_crs=dst, coord_epoch=target_epoch,
                                     **route)
            xo[movable], yo[movable], zo[movable] = a, b, c

    # what was applied, and how well it is known
    d_e, d_n = (np.where(mv, v * dt, np.where(movable, 0.0, np.nan)) for v in (ve, vn))
    d_u = np.where(mv, vu * np.where(dated, dt_up, dt), np.where(movable, 0.0, np.nan))
    # rows whose up move rests on the reference epoch: station up motion over the threshold
    # removed back to the target epoch, with no survey date to limit it
    up_rests = (mv & observed & ~dated & (vertical == "station")
                & (np.abs(np.where(np.isfinite(station_up), station_up, 0.0) * dt)
                   > UP_EPOCH_THRESHOLD_M))
    mid = None
    rate_omitted = sens = frame_rate = pf_rate = None
    if movable.any():
        mid = (float(np.nanmedian(lon[movable])), float(np.nanmedian(lat[movable])),
               float(np.nanmedian(h[movable])))
        st_crs = CRS.from_user_input(STATION_FRAMES[st_info["frame"]])
        if _t._same_datum(st_crs, frame):
            rate_omitted = np.zeros(3)
        else:
            rate_omitted = _enu_rate(*mid, st_crs, frame, target_epoch)
        if has_vel.any():
            vmed = np.array([np.nanmedian(v[has_vel]) for v in (ve, vn, vu)])
            # a height taken to a survey date does not change with the target epoch
            free = has_vel & ~dated
            vmed[2] = np.nanmedian(vu[free]) if free.any() else 0.0
            # the conversion's own rate from the motion frame to the other CRS, whichever
            # side the points were moved on; it is found once and serves both entries
            other = dst if moved_in == "source" else src
            to_other = []

            def other_rate():
                if not to_other:
                    to_other.append(_enu_rate(*mid, frame, _geographic_3d(other), target_epoch,
                                              **route))
                return to_other[0]

            frame_rate = np.zeros(3) if _t._same_datum(frame, dst) else other_rate()
            sens = None if frame_rate is None else vmed + frame_rate
            # the plate-fixed side's view of the move
            if _plate_fixed(other, mid, target_epoch):
                pf_rate = other_rate()
    in_range = []
    if mid is not None and "sta" in table.columns and len(table):
        # stations that may have set a velocity, as one disc around the middle of the rows:
        # it reaches the wide radius only when the wide search filled a row, and then for
        # every row, so in a call with both kinds of row the screen can name a station that
        # no row used. It never misses one.
        reach = 0.0
        for rows, rad in ((movable & ~wide, radius_km), (movable & wide, wide_radius_km)):
            if rows.any():
                reach = max(reach, rad + float(np.nanmax(
                    _v._haversine_km(mid[0], mid[1], lon[rows], lat[rows]))))
        near = _v._haversine_km(mid[0], mid[1], table["lon"].to_numpy(dtype="float64"),
                                table["lat"].to_numpy(dtype="float64")) <= reach
        in_range = table.loc[near, "sta"].astype(str).tolist()
    epochs = ce[mv]
    steps = None
    if epochs.size:
        ends = [float(epochs.min()), float(epochs.max()), target_epoch]
        if (dated & mv).any():      # heights were moved to the survey dates too
            ends += [float(survey[dated & mv].min()), float(survey[dated & mv].max())]
        steps = _step_events(in_range, min(ends), max(ends), network)

    def mm(v):
        return None if v is None else [round(float(c) * 1000.0, 4) for c in v]

    legs = [r for r in (leg1, leg3) if r is not None]
    validated = all(bool(r.get("validated")) for r in legs) if legs else None
    notes = [r.get("validated_note") for r in legs if not r.get("validated")]
    qual, counts = np.unique(quality[ok & needs_move].astype(str), return_counts=True)
    # step events at stations in range: a count, or unknown when nothing could be checked
    step_state = None
    if steps is not None:
        known = (steps.get("n_events") is not None and "sta" in table.columns
                 and len(in_range) > 0)
        step_state = int(steps["n_events_over_threshold"]) if known else "unknown"
    step_largest = steps.get("largest") if isinstance(step_state, int) and step_state else None
    conv = leg3 if moved_in == "source" else leg1
    spread_h = mv & observed & (quality.astype(str) == "spread_warning")
    spread_u = mv & observed & (su * 1000.0 > spread_threshold_mm_yr)

    def station_record(rows, removed: bool) -> dict:
        return _ms.motion_record(
            "observed", source_crs=src.name, target_crs=dst.name, target_epoch=target_epoch,
            observation_epoch_range=_range(ce[rows]),
            operation=None if conv is None else conv.get("operation"),
            operation_accuracy_m=None if conv is None else conv.get("accuracy_m"),
            velocity_source={"name": st_info.get("source"),
                             "station_frame": st_info.get("frame"),
                             "file_sha256": st_info.get("sha256"),
                             "file_date": st_info.get("file_time_utc"),
                             "selection": {"radius_km": radius_km,
                                           "wide_radius_km": wide_radius_km,
                                           "min_stations": min_stations,
                                           "max_stations": max_stations, "method": method,
                                           "vertical": vertical,
                                           "plate_model": None if plate_model is None else str(
                                               getattr(plate_model, "name", plate_model))}},
            correction=correction, correction_motion=correction_motion,
            correction_motion_up=correction_motion_up,
            correction_motion_removed=removed,
            correction_motion_up_removed=removed and term is not None and term[3],
            correction_motion_source=correction_motion_source if removed else None,
            lidar_epoch_basis=epoch_basis,
            up_rate="applied" if vertical == "station" else "not_applied",
            step_events=step_state, step_largest=step_largest,
            velocity_flags={"n_rows": int(rows.sum()),
                            "up_epoch": int((rows & up_rests).sum()),
                            "wide": int((rows & mv & wide).sum()),
                            "moved": int((rows & mv & observed).sum()),
                            "horizontal_spread": int((rows & spread_h).sum()),
                            "up_spread": 0 if vertical != "station" else int(
                                (rows & spread_u).sum())})

    # a row already at the target epoch had nothing removed by a velocity: with a correction
    # that holds motion it stands as the conversion at its own epoch does
    still = np.zeros(n, dtype=bool)
    if correction is not None and correction_motion == "crossing_average":
        still = grp & ~rm & ~needs_move
    prov = station_record(grp & ~rm & ~still, False)
    row_tier = np.zeros(n, dtype="int8")
    row_tier[movable & ~needs_move] = TIER_CODES["no_move_needed"]
    row_tier[mv & observed] = TIER_CODES["stations"]
    row_tier[mv & observed & wide] = TIER_CODES["stations_wide"]
    row_tier[mv & modeled] = TIER_CODES["plate_model"]
    n_plate = int((mv & modeled).sum())
    n_station = int((grp & ~rm & ~still).sum())
    groups = [(station_record(rm, True), int(rm.sum()))] if rm.any() else []
    if n_station:
        groups.append((prov, n_station))
    if still.any():
        groups.append((_ms.motion_record(
            "rigid", source_crs=src.name, target_crs=dst.name, target_epoch=target_epoch,
            observation_epoch_range=_range(ce[still]),
            operation=prov["operation"], operation_accuracy_m=prov["operation_accuracy_m"],
            correction=correction, correction_motion=correction_motion,
            correction_motion_up=correction_motion_up, lidar_epoch_basis=epoch_basis),
            int(still.sum())))
    if n_plate:
        # a plate model removes the rigid plate motion only, as the rigid route does
        name = str(getattr(plate_model, "name", plate_model))
        groups.append((_ms.motion_record(
            "rigid", source_crs=src.name, target_crs=dst.name, target_epoch=target_epoch,
            observation_epoch_range=_range(ce[mv & modeled]),
            operation=prov["operation"], operation_accuracy_m=prov["operation_accuracy_m"],
            velocity_source={"name": f"plate model {name}"}, correction=correction,
            correction_motion=correction_motion, correction_motion_up=correction_motion_up,
            lidar_epoch_basis=epoch_basis, step_events=step_state,
            step_largest=step_largest), n_plate))
    record = {
        "operation": "to_frame_at_epoch",
        "source_crs": src.name, "target_crs": dst.name,
        "source_crs_wkt": src.to_wkt(), "target_crs_wkt": dst.to_wkt(),
        "moved_in": moved_in, "motion_frame": frame.name,
        "target_epoch": target_epoch, "coord_epoch_in": _stats(ce[ok]),
        "n_points": int(n), "n_out": int(movable.sum()), "n_moved": int(mv.sum()),
        "n_nonfinite_in": int((~finite_in).sum()),
        "rows_not_moved": not_moved, "tiers": tiers,
        "quality_counts": {str(q): int(c) for q, c in zip(qual, counts)},
        "vertical": vertical,
        "station_up_mm_per_yr": _scaled(_stats(station_up[mv]), 1000.0),
        "station_up_applied": vertical == "station",
        "up_spread": {"threshold_mm_per_yr": spread_threshold_mm_yr,
                      "n_over_threshold": int((su[mv] * 1000.0 > spread_threshold_mm_yr).sum()),
                      "n_moved": int(mv.sum()),
                      "note": "rows over the threshold are moved, not dropped"},
        "displacement_m": _enu_stats(d_e[mv], d_n[mv], d_u[mv]),
        "displacement_in_plate_fixed_frame_m": (
            None if pf_rate is None else
            _enu_stats(*(d + r * dt[mv] for d, r in zip((d_e[mv], d_n[mv], d_u[mv]),
                                                        pf_rate)))),
        "spread_bound_m": {"horizontal": _stats(sh[mv] * np.abs(dt[mv])),
                           "up": _stats(su[mv] * np.abs(np.where(dated, dt_up, dt)[mv])),
                           "note": "station velocity spread times the interval, not a 1-sigma"},
        "target_epoch_sensitivity_mm_per_yr": mm(sens),
        "stations": {**st_info, "n_in_table": n_table, "n_after_screens": int(len(table)),
                     "n_in_range": len(in_range),
                     "frame_rate_omitted_mm_per_yr": mm(rate_omitted),
                     "settings": {"radius_km": radius_km, "wide_radius_km": wide_radius_km,
                                  "min_stations": min_stations,
                                  "max_stations": max_stations, "method": method,
                                  "spread_threshold_mm_yr": spread_threshold_mm_yr,
                                  "exclude_moving_mm_yr": exclude_moving_mm_yr,
                                  "min_duration_yr": min_duration_yr}},
        "plate_model": None if plate_model is None else str(getattr(plate_model, "name",
                                                                    plate_model)),
        "wide_search": None if wide_radius_km is None else {
            "radius_km": wide_radius_km, "n_rows": int((mv & wide).sum()),
            "n_rows_stations_disagree": wide_disagree,
            "note": "rows whose wide-search stations disagree by more than "
                    "spread_threshold_mm_yr take no station velocity"},
        "steps": steps,
        "up_interval": _up_interval(vertical, survey, dated, mv & observed, station_up, dt,
                                    target_epoch, int(up_rests.sum())),
        "correction_motion_removed": None if term is None else {
            "n_rows": int(rm.sum()), "n_term_unknown": int((grp & ~rm).sum()),
            "n_not_on_station_route": int((ok & ~grp).sum()), "up": bool(term[3]),
            "removed_m": _enu_stats(-term[0][rm], -term[1][rm], -term[2][rm]),
            "source": correction_motion_source},
        "legs": {"to_motion_frame": leg1, "to_target": leg3},
        "validated": validated, "validated_note": "; ".join(n for n in notes if n) or None,
        "motion_provenance": groups[0][0] if groups else prov,
        "groups": groups, "state": _ms.summarize_motion_states(groups),
        "row_tier": row_tier.reshape(shape), "tier_codes": dict(TIER_CODES),
    }
    return (xo.reshape(shape), yo.reshape(shape), zo.reshape(shape)), record


def _up_interval(vertical, survey, dated, rows, station_up, dt, target_epoch, n_over) -> dict:
    """The record of which interval the station up rate was applied over, for ``rows``."""
    to_survey, to_target = rows & dated, rows & ~dated
    if vertical != "station":
        to = None
    elif to_survey.any() and to_target.any():
        to = "mixed"
    else:
        to = "survey_epoch" if to_survey.any() else "target_epoch"
    applied = vertical == "station"
    return {
        "to": to,
        "survey_epoch": _range(survey[to_survey]) if to_survey.any() else None,
        "n_rows_to_survey_epoch": int(to_survey.sum()) if applied else 0,
        "n_rows_to_target_epoch": int(to_target.sum()) if applied else 0,
        # rows with a survey date: the height difference between the two readings of the
        # surface, station up rate times (target epoch minus survey date)
        "epoch_choice_m": (_stats(station_up[to_survey] * (target_epoch - survey[to_survey]))
                           if applied and to_survey.any() else None),
        # rows without one: the station up motion removed back to the target epoch, the most
        # the choice could be worth for a survey date between the two epochs
        "up_removed_to_target_epoch_m": (_stats(station_up[to_target] * dt[to_target])
                                         if applied and to_target.any() else None),
        "threshold_m": UP_EPOCH_THRESHOLD_M,
        "n_over_threshold_to_target_epoch": n_over,
        "note": ("a surface labeled at an epoch may hold heights from its survey date; "
                 "survey_epoch states that date")}


#: keys a ``correction_motion_source`` dict must hold
CORRECTION_MOTION_SOURCE_KEYS = (
    "table_version", "table_md5", "term_version", "term_sha256", "reference_epoch",
    "frame_pair", "velocity_source", "averaging_rule", "epoch_convention", "up_usable")

#: a motion term larger than this is taken for a unit or column mistake: motion inside a
#: plate reaches about 5 cm/yr, under 1 m over the altimetry missions so far
_MAX_TERM_M = 2.0


def _motion_term(enu, source, correction, correction_motion, shape):
    """The checked motion term ``(e, n, u, has_up, source copy)``, flat arrays, or None."""
    if enu is None:
        if source is not None:
            raise ValueError("correction_motion_source is given without correction_motion_enu")
        return None
    if correction is None or correction_motion != "crossing_average":
        raise ValueError("correction_motion_enu is the motion term of a correction declared "
                         "correction_motion='crossing_average'; name the correction and "
                         "declare it")
    if not isinstance(source, dict):
        raise ValueError("correction_motion_enu needs correction_motion_source, a dict with "
                         f"the keys {CORRECTION_MOTION_SOURCE_KEYS}")
    missing = [k for k in CORRECTION_MOTION_SOURCE_KEYS if source.get(k) is None]
    if missing:
        raise ValueError(f"correction_motion_source lacks {missing}")
    if not isinstance(source["up_usable"], (bool, np.bool_)):
        raise ValueError("correction_motion_source['up_usable'] must be True or False, got "
                         f"{source['up_usable']!r}")
    if not isinstance(enu, (tuple, list)) or len(enu) not in (2, 3):
        raise ValueError("correction_motion_enu is (east, north) or (east, north, up), each "
                         "one value or one per row")
    has_up = len(enu) == 3
    if has_up and not source["up_usable"]:
        raise ValueError("correction_motion_enu has an up component and its source says "
                         "up_usable is false: pass (east, north) only")
    try:
        parts = [np.broadcast_to(np.asarray(v, dtype="float64"), shape).ravel() for v in enu]
    except ValueError as exc:
        raise ValueError(f"correction_motion_enu does not match the points' shape {shape}: "
                         f"{exc}") from None
    if not has_up:
        parts.append(np.zeros(parts[0].size))
    if any(np.isinf(v).any() for v in parts):
        raise ValueError("correction_motion_enu holds an infinite value; an unknown term is NaN")
    size = np.sqrt(sum(v ** 2 for v in parts))
    if np.isfinite(size).any() and np.nanmax(size) > _MAX_TERM_M:
        raise ValueError(f"correction_motion_enu holds a term of {np.nanmax(size):.3g} m, over "
                         f"{_MAX_TERM_M:g} m: it is in meters, in the correction's shift sign")
    return parts[0], parts[1], parts[2], has_up, copy.deepcopy(source)


def _move_enu(frame: CRS, lon, lat, h, e, n, u):
    """Geodetic positions in ``frame`` after an east, north, up move in meters."""
    import pyproj

    ell = frame.ellipsoid
    cart = pyproj.Transformer.from_pipeline(
        "+proj=pipeline +step +proj=unitconvert +xy_in=deg +xy_out=rad "
        f"+step +proj=cart +a={ell.semi_major_metre!r} +rf={ell.inverse_flattening!r}")
    from .crs import enu_to_ecef
    x, y, z = cart.transform(lon, lat, h)
    dx, dy, dz = enu_to_ecef(e, n, u, lon, lat)
    lon2, lat2, h2 = cart.transform(x + dx, y + dy, z + dz, direction="INVERSE")
    # keep each longitude on the branch it came in on (0..360 input, points at the 180 meridian)
    lon2 = np.asarray(lon, dtype="float64") + (np.asarray(lon2) - lon + 180.0) % 360.0 - 180.0
    return lon2, lat2, h2


def _range(v):
    v = np.asarray(v, dtype="float64")
    return None if v.size == 0 else (float(v.min()), float(v.max()))


def _enu_stats(e, n, u) -> dict:
    return {"e": _stats(e), "n": _stats(n), "u": _stats(u),
            "total": _stats(np.sqrt(e ** 2 + n ** 2 + u ** 2))}


def _scaled(stats: dict | None, k: float) -> dict | None:
    return None if stats is None else {key: v * k for key, v in stats.items()}


#: transform_xyz keywords, which to_reference passes through
_ROUTE_KEYS = ("geoid", "require_operation", "allow_unknown_accuracy", "on_ambiguous",
               "max_accuracy_m", "accuracy_tolerance_m", "ambiguity_threshold_m", "fetch")


def moved_marks(table) -> list:
    """The marks this package's table functions leave when they move points.

    ``table`` is a DataFrame or GeoDataFrame. Two functions leave marks:

    - ``crs.propagate_epoch``: an ``epoch_propagation`` entry in ``attrs``
      (lost when the table is written to a file or concatenated), a ``prop:``
      tag in ``transform_id`` when the table has that column (``prop:noop``
      rows were not moved), and a value of 0.0 in ``epoch_residual_m`` for
      each row it reconciled to the target epoch (this column survives a
      file and a concatenation).
    - ``crs.transform_points``: a ``transform_id`` that starts with
      ``transform_points:``, only when the table already had that column.

    Returns one dict per mark found, with ``by`` (the function), ``mark``
    and ``n_rows`` (None for the ``attrs`` entry), and an empty list for a
    table with none. A caller reads it before moving points, so that motion
    is not applied twice. An empty list proves nothing: ``transform_points``
    marks no table without a ``transform_id`` column, and other code leaves
    no marks at all.
    """
    marks = []
    if "epoch_propagation" in getattr(table, "attrs", {}):
        marks.append({"by": "propagate_epoch", "mark": "attrs['epoch_propagation']",
                      "n_rows": None})
    if "transform_id" in getattr(table, "columns", ()):
        ids = table["transform_id"].dropna().astype(str)
        counts = {}
        for value, k in ids.value_counts().items():
            if value.startswith("transform_points:"):
                key = ("transform_points", "transform_id 'transform_points:'")
                counts[key] = counts.get(key, 0) + int(k)
            if any(tag.startswith("prop:") and not tag.startswith("prop:noop")
                   for tag in value.split("+")):
                key = ("propagate_epoch", "transform_id 'prop:' tag")
                counts[key] = counts.get(key, 0) + int(k)
        marks.extend({"by": by, "mark": mark, "n_rows": k}
                     for (by, mark), k in counts.items())
    if "epoch_residual_m" in getattr(table, "columns", ()):
        k = int((pd.to_numeric(table["epoch_residual_m"], errors="coerce") == 0.0).sum())
        if k:
            marks.append({"by": "propagate_epoch", "mark": "epoch_residual_m of 0.0",
                          "n_rows": k})
    return marks


MOTION_CHOICES = ("auto", "observed", "rigid")

#: to_frame_at_epoch's own keywords, which to_reference passes through
_ENTRY_KEYS = frozenset((
    "stations", "station_frame", "vertical", "plate_model", "allow_mixed_tiers", "on_unmoved",
    "network", "radius_km", "wide_radius_km", "min_stations", "max_stations", "method", "spread_threshold_mm_yr",
    "exclude_moving_mm_yr", "min_duration_yr"))


def to_reference(x, y, z, *, src_crs, dst_crs, coord_epoch, target_epoch, motion: str = "auto",
                 require_operation=None, correction=None, correction_motion: str | None = None,
                 epoch_basis: str | None = None, correction_motion_enu=None,
                 correction_motion_source: dict | None = None,
                 correction_motion_up: str | None = None, survey_epoch=None,
                 correction_reference=None, **kwargs):
    """Bring points to a reference surface's CRS and epoch by the fallback order.

    One call for a caller that would otherwise choose between
    :func:`to_frame_at_epoch` and
    :func:`groundcontrol.transform.transform_xyz` itself.

    ``motion``:

    - ``'auto'`` (default), in this order, per row:

      1. a named operation, when the caller passes ``require_operation`` (a
         national deformation model pinned by name): every row is converted
         through it at its own epoch. Station velocities never replace it.
      2. station velocities to ``target_epoch``, then the conversion at that
         epoch (:func:`to_frame_at_epoch`). Rows with too few stations
         within ``radius_km`` take the stations within ``wide_radius_km``
         where those stations agree. The default here is
         :data:`AUTO_WIDE_RADIUS_KM` (200 km), and the record says so under
         ``wide_search_by_default``; ``wide_radius_km=None`` turns it off;
      3. a plate model, for rows with too few stations: the ``plate_model``
         passed (``'itrf2020'`` names the bundled ITRF2020 plate motion
         model). When none is passed and the target CRS is on a global frame
         (ITRF, IGS, WGS 84), the bundled model is used, because step 4
         would leave the whole plate motion in those rows; the record says
         so under ``plate_model_by_default``. ``plate_model=None`` turns
         this off. A target on a frame that moves with a plate gets no
         default: step 4 removes that plate's motion there (a row on
         another plate, such as the Pacific side of California in
         NAD83(2011), keeps the motion between the two plates unless a
         plate model is passed);
      4. the conversion at the row's own epoch (the rigid route) for rows
         still not moved, and for all rows when neither CRS is on a dynamic
         frame.

      Rows that fall to 3 or 4 keep the motion inside the plate, and the
      state lines say so with their count.
    - ``'observed'``: step 2 only, with ``plate_model`` if passed; rows that
      cannot be moved stop the call (or are NaN with ``on_unmoved='nan'``).
    - ``'rigid'``: every row converted at its own epoch.

    ``'auto'`` uses no station velocity for any row in two cases, and the
    record names the case under ``station_route_skipped``. The station table
    is not read in either:

    - ``'correction_holds_motion'``: a correction is declared with
      ``correction_motion='crossing_average'`` and no
      ``correction_motion_enu`` is passed. The points as given already hold
      the correction's average motion inside the plate, so a station
      velocity on top would remove that motion twice; what is still owed is
      the plate's own motion. Into a frame that moves with a plate every
      row takes step 4, which removes it. Into a global frame, or when the
      caller names a ``plate_model``, every row takes the plate model (step
      3; the bundled model by default, ``plate_model_by_default``).
      ``plate_model=None`` leaves step 4 for every row (an unsupported
      frame into a global frame is refused, as without a correction).

      The model is the bundled one with ONE plate for every row: the plate
      of the frame the correction was solved against
      (``record['reference_plate']``). The correction's average is of
      motion relative to that frame, so a row on another plate already
      holds its motion relative to the reference plate, less the average;
      the plate under each row would take that out a second time (0.3 to
      0.5 m in ten years on the Pacific side of California against a
      NAD83(2011) reference). The plate is that of ``correction_reference``
      when stated (a CRS, or a plate name of the ITRF2020 plate motion
      model), else of the target CRS when it moves with a plate, else of
      the source CRS. When neither CRS moves with a plate and none is
      stated the call is refused (``'correction_reference_not_stated'``);
      a stated reference on a global frame is refused too
      (``'correction_reference'``), because such a correction holds the
      plate's motion as well. A stated plate that differs from the
      target frame's takes the plate model, not step 4. Rows that lie off
      the reference plate carry the state line OTHER PLATE, on step 4
      too (not when no plate is found for the target frame on step 4).
      A ``plate_model`` object of the caller's own is used as given, with
      no reference plate and no such line. ``correction_reference`` is
      read on this path only; elsewhere it is recorded and not judged. It
      is one CRS or plate name per call. The motion inside the plate stays
      as the correction left it, and the state line says so (MOTION PARTLY
      REMOVED). No station up rate is applied, whatever
      ``correction_motion_up`` says, and ``survey_epoch`` is refused.
      Passing the term brings the station route back;
    - ``'frame_not_supported'``: the dynamic CRS is on a frame the station
      velocities are not consistent with (an ETRF realization, WGS 84
      (G730)), and the target is on a frame that moves with a plate: every
      row takes step 4. Into a global frame step 4 would leave the whole
      plate motion, so the call is refused, as it is under ``'observed'``
      and when the caller passed ``survey_epoch``, ``correction_motion_enu``
      or a ``plate_model``, which only steps 2 and 3 use.

    ``'auto'`` refuses a declared correction whose ``correction_motion`` is
    ``'unknown'`` or not stated (``MotionUnavailable``, reason
    ``'correction_motion_not_stated'``) wherever it would otherwise choose
    between these routes: the right one depends on what the correction
    holds. ``'rigid'`` and ``'observed'`` are the caller's own choice and
    run, with the state line MOTION UNKNOWN.

    A row with no coordinate epoch is NaN on every route. A station table
    that cannot be read stops the call on ``'auto'`` too: the fallback is for
    places with too few stations, not for a missing table.

    ``target_epoch=None`` says the reference surface states no epoch. Nothing
    can be moved to an unknown epoch, so every row takes the conversion at
    its own epoch, ``epoch_basis`` is recorded as ``'unknown'`` and the state
    lines say so. It is refused with ``motion='observed'`` and with a
    declared or assumed ``epoch_basis``.

    ``correction_motion_enu`` with ``correction_motion_source`` is the per-row
    motion term of a correction declared ``'crossing_average'`` (see
    :func:`to_frame_at_epoch`): rows the station route handles have it taken
    out first, so the motion is removed once. Rows that fall to the plate
    model or the rigid route keep the points as given. It is refused where
    no row can take the station route: ``motion='rigid'``, a named operation,
    ``target_epoch=None``, or two CRS neither of which is dynamic.

    ``survey_epoch`` is the date the reference surface was surveyed, when its
    heights are from that date (see :func:`to_frame_at_epoch`). It limits the
    station up rate on rows the station route moves and does nothing on rows
    that fall to the plate model or the rigid route, which apply no station
    up rate (a plate model's own up rate, under 0.2 mm/yr in the bundled
    one, goes to ``target_epoch``).
    It is refused where no row can take the station route, as the motion
    term is.

    ``**kwargs`` go to :func:`to_frame_at_epoch` and, for the conversion
    keywords, to ``transform_xyz``.

    Returns ``((x, y, z), record)``. ``record['row_tier']`` holds a
    :data:`TIER_CODES` value per row, ``record['tiers']`` their counts,
    ``record['groups']`` one ``(motion record, row count)`` per route used and
    ``record['state']`` the state lines over all groups
    (:func:`groundcontrol.motion_state.summarize_motion_states`).
    ``record['observed']`` and ``record['rigid']`` are the records of the two
    underlying calls, or None.
    """
    if motion not in MOTION_CHOICES:
        raise ValueError(f"motion must be one of {MOTION_CHOICES}, got {motion!r}")
    unknown = sorted(set(kwargs) - _ENTRY_KEYS - set(_ROUTE_KEYS))
    if unknown:
        raise TypeError(f"to_reference() got unexpected keyword argument(s) {unknown}")
    if motion == "auto" and ("on_unmoved" in kwargs
                             or kwargs.get("allow_mixed_tiers", True) is not True):
        raise ValueError("on_unmoved and allow_mixed_tiers=False cannot be set with "
                         "motion='auto': rows that cannot be moved fall back to the next "
                         "route. Use motion='observed' to control them.")
    if motion == "rigid" and "on_unmoved" in kwargs:
        raise ValueError("on_unmoved applies to motion='observed' only")

    src, dst = _t._crs(src_crs), _t._crs(dst_crs)
    no_epoch = target_epoch is None
    if no_epoch:
        if motion == "observed":
            raise ValueError("motion='observed' needs a target_epoch to move the points to")
        if epoch_basis not in (None, "unknown"):
            raise ValueError(f"epoch_basis={epoch_basis!r} needs a target_epoch; with "
                             "target_epoch=None the basis is 'unknown'")
        epoch_basis = "unknown"
    else:
        if epoch_basis == "unknown":
            raise ValueError("epoch_basis='unknown' goes with target_epoch=None")
        target_epoch = float(target_epoch)
        if not np.isfinite(target_epoch):
            raise ValueError(f"target_epoch must be finite, got {target_epoch!r}; pass None "
                             "for a reference surface that states no epoch")
    xa, ya, za = (np.asarray(v, dtype="float64") for v in (x, y, z))
    if not (xa.shape == ya.shape == za.shape):
        raise ValueError(f"x, y and z differ in shape: {xa.shape}, {ya.shape}, {za.shape}")
    shape = xa.shape
    xa, ya, za = xa.ravel(), ya.ravel(), za.ravel()
    ce = np.broadcast_to(np.asarray(coord_epoch, dtype="float64"), shape).ravel().copy()
    if not no_epoch:
        _check_epochs("target_epoch", target_epoch)
    _check_epochs("coord_epoch", ce)
    n = xa.size
    convertible = np.isfinite(xa) & np.isfinite(ya) & np.isfinite(za) & np.isfinite(ce)
    convert = {k: kwargs.pop(k) for k in list(kwargs) if k in _ROUTE_KEYS}
    declared = dict(correction=correction, correction_motion=correction_motion,
                    correction_motion_up=correction_motion_up)
    dynamic = _t._is_dynamic(src) or _t._is_dynamic(dst)

    xo, yo, zo = (np.full(n, np.nan) for _ in range(3))
    tier = np.zeros(n, dtype="int8")
    groups, obs_rec, rigid_rec = [], None, None
    named = motion == "auto" and require_operation is not None
    use_observed = not no_epoch and (
        motion == "observed" or (motion == "auto" and not named and dynamic))
    # why 'auto' leaves the station route out for every row, when it does
    skipped = unsupported = None

    def middle():
        return _one_lonlat(src, xa[convertible], ya[convertible], za[convertible],
                           ce[convertible]) if convertible.any() else None

    def rigid_removes_plate_motion():
        # only into a frame that moves with the plate is the conversion at the row's own
        # epoch a fallback: into a global frame it leaves the whole plate motion
        return _plate_fixed(dst, middle(), float(target_epoch))

    def frame_refusal():
        frame = _geographic_3d(src if _t._is_dynamic(src) else dst)
        if _t._frame_family(frame) in _MOTION_FAMILIES:
            return None
        return MotionUnavailable(
            f"the dynamic frame {frame.name!r} is not an ITRF or WGS 84 realization the "
            "station velocity tables are consistent with.", {"frame": frame.name},
            "frame_not_supported")

    no_term = correction_motion_enu is None and correction_motion_source is None
    stations_off = False
    ref_plate = stated_plate = None
    if correction_reference is not None:
        if correction is None:
            raise ValueError("correction_reference is stated but no correction is named")
        if isinstance(correction_reference, (list, tuple, np.ndarray, pd.Series)):
            raise ValueError(
                "correction_reference is one CRS or one plate name for the call. For a "
                "correction solved against several references, call once per reference or "
                "pass the per-row term (correction_motion_enu).")

    def stated_reference_plate():
        # read only where the plate is used: 'auto' with a held correction and no term
        name = str(correction_reference).strip().upper()
        if name in _crs_mod.ITRF2020_PMM_DEG_PER_MYR:
            return name
        ref_crs = _t._crs(correction_reference)
        if not _plate_fixed(ref_crs, middle(), float(np.median(ce[convertible]))):
            raise MotionUnavailable(
                f"correction_reference {ref_crs.name!r} is on a global frame: a correction "
                "solved against it holds the plate's motion as well, and motion='auto' has "
                "no route that accounts for that. Choose the route yourself with "
                "motion='rigid' (the points stay as the correction left them).",
                {"correction_reference": ref_crs.name}, "correction_reference")
        plate = _frame_plate(ref_crs, middle(), float(np.median(ce[convertible])))
        if plate is None:
            raise MotionUnavailable(
                f"no plate of the ITRF2020 plate motion model matches the frame of "
                f"correction_reference {ref_crs.name!r} here. Pass the plate by name "
                f"({', '.join(_crs_mod.ITRF2020_PMM_DEG_PER_MYR)}).",
                {"correction_reference": ref_crs.name}, "correction_reference")
        return plate

    if (motion == "auto" and use_observed and correction is not None and no_term
            and correction_motion in (None, "unknown") and convertible.any()):
        # which route removes the motion once depends on what the correction holds
        raise MotionUnavailable(
            f"a correction is declared ({correction!r}) and what motion it holds is "
            + ("not stated" if correction_motion is None else "stated as 'unknown'")
            + ". motion='auto' picks the route from that statement: pass "
            "correction_motion='none' (the correction holds pointing only) or "
            "'crossing_average' (it holds the average ground motion of the points it was "
            "solved from), or choose the route yourself with motion='rigid' or 'observed'.",
            {"correction": correction, "correction_motion": correction_motion},
            "correction_motion_not_stated")
    if (motion == "auto" and use_observed and correction is not None and no_term
            and correction_motion == "crossing_average"):
        # the points as given already hold the correction's average motion inside the
        # plate, and no term was passed to take it out first: a station velocity would
        # remove that motion twice. What is still owed is the plate's own motion.
        skipped = "correction_holds_motion"
        # The average is of motion relative to the plate of the frame the correction was
        # solved against, so that one plate's motion is what is owed, for every row: a row
        # on another plate already holds its motion relative to the reference plate, less
        # the average.
        model = kwargs.get("plate_model")
        if isinstance(model, str) and model.lower() not in PLATE_MODELS:
            raise ValueError(f"plate_model by name is one of {PLATE_MODELS}, got {model!r}; "
                             "or pass an object with velocity_enu()")
        own_model = model is not None and not isinstance(model, str)
        has_rows = bool(convertible.any())
        if correction_reference is not None and has_rows:
            stated_plate = stated_reference_plate()
        # with no row to move there is nothing to choose: no station table, no reference
        tgt_fixed = rigid_removes_plate_motion() if has_rows else True
        tgt_plate = (_frame_plate(dst, middle(), float(target_epoch))
                     if tgt_fixed and has_rows else None)
        ref_plate = stated_plate if stated_plate is not None else tgt_plate
        if ("plate_model" in kwargs and model is None) or not has_rows:
            pass                 # the caller turned the plate model off, or no row to move
        elif (model is not None or not tgt_fixed
                or (stated_plate is not None and stated_plate != tgt_plate)):
            stations_off = True
            refusal = frame_refusal()
            if refusal is not None and not tgt_fixed:
                raise refusal                        # as without a correction
            if ref_plate is None and not own_model:
                mid = middle()
                if _plate_fixed(src, mid, float(target_epoch)):
                    ref_plate = _frame_plate(src, mid, float(target_epoch))
                if ref_plate is None:
                    raise MotionUnavailable(
                        f"a correction that holds motion is declared ({correction!r}) with no "
                        f"per-row term, and neither {src.name!r} nor {dst.name!r} says which "
                        "plate its average is relative to. Pass correction_reference= as "
                        "the CRS of the reference surface the correction was solved "
                        "against, or as a plate of the ITRF2020 plate motion model "
                        f"({', '.join(_crs_mod.ITRF2020_PMM_DEG_PER_MYR)}); or choose the "
                        "route yourself with motion='rigid' or 'observed'.",
                        {"correction": correction},
                        "correction_reference_not_stated")
            if own_model:
                ref_plate = None                     # the caller's own model, used as given
        if not stations_off:
            # a target that moves with the plate (the conversion at the row's own epoch
            # removes the plate's motion), or plate_model=None from the caller. A frame the
            # station velocities cannot serve is refused into a global target here as it is
            # without a correction.
            refusal = frame_refusal()
            if refusal is not None and not tgt_fixed:
                raise refusal
            use_observed = False
    if motion == "observed" and require_operation is not None:
        convert["require_operation"] = require_operation
    if survey_epoch is not None:
        if not use_observed or stations_off:
            raise ValueError(
                "survey_epoch limits the station up rate, and this call applies none "
                "(motion='rigid', a named operation, target_epoch=None, no dynamic CRS, or a "
                "correction that holds motion with no correction_motion_enu)")
        survey_epoch = np.broadcast_to(np.asarray(survey_epoch, dtype="float64"), shape).ravel()
    if correction_motion_enu is not None or correction_motion_source is not None:
        if not use_observed:
            raise ValueError(
                "correction_motion_enu is taken out only of rows the station route moves, and "
                "this call uses that route for none (motion='rigid', a named operation, "
                "target_epoch=None, or no dynamic CRS). Leave the term out: the points as "
                "given already hold the correction's average motion.")
        _motion_term(correction_motion_enu, correction_motion_source, correction,
                     correction_motion, shape)
        correction_motion_enu = tuple(
            np.broadcast_to(np.asarray(v, dtype="float64"), shape).ravel()
            for v in correction_motion_enu)

    plate_default = wide_default = False
    if use_observed:
        if stations_off:
            # no station is consulted: an empty table leaves every row to the plate model
            none = _no_stations(kwargs.get("station_frame"))
            kwargs = {**kwargs, "stations": none, "station_frame": None,
                      "on_unmoved": "nan", "allow_mixed_tiers": True}
            kwargs.pop("min_duration_yr", None)      # a screen on stations, and none is used
            if kwargs.get("plate_model") is None:
                plate_default = True
            if ref_plate is not None:
                # the bundled model, the reference plate's pole for every row
                kwargs["plate_model"] = _crs_mod.ITRF2020PMM(ref_plate)
        elif motion == "auto":
            kwargs = {**kwargs, "on_unmoved": "nan", "allow_mixed_tiers": True}
            if ("wide_radius_km" not in kwargs
                    and kwargs.get("radius_km", _v.DEFAULT_RADIUS_KM) < AUTO_WIDE_RADIUS_KM):
                kwargs["wide_radius_km"] = AUTO_WIDE_RADIUS_KM
                wide_default = True
            if "plate_model" not in kwargs and convertible.any():
                # a global target keeps the whole plate motion on the rigid route, so rows
                # without stations take the bundled plate model unless the caller says no
                if not _plate_fixed(dst, middle(), target_epoch):
                    kwargs["plate_model"] = PLATE_MODELS[0]
                    plate_default = True
        try:
            (a, b, c), obs_rec = to_frame_at_epoch(
                xa, ya, za, src_crs=src, dst_crs=dst, coord_epoch=ce,
                target_epoch=target_epoch, epoch_basis=epoch_basis, survey_epoch=survey_epoch,
                correction_motion_enu=correction_motion_enu,
                correction_motion_source=correction_motion_source,
                **declared, **kwargs, **convert)
        except MotionUnavailable as exc:
            # a dynamic frame the station velocities are not consistent with (an ETRF
            # realization, an early WGS 84): no row can take routes 2 or 3. Into a frame
            # that moves with the plate all rows go to the conversion at their own epoch.
            # Into a global frame that would leave the whole plate motion, so the refusal
            # stands, as it does for a caller who passed something only routes 2 and 3 use.
            if (motion != "auto" or exc.reason != "frame_not_supported"
                    or survey_epoch is not None or correction_motion_enu is not None
                    or kwargs.get("plate_model") is not None and not plate_default
                    or not rigid_removes_plate_motion()):
                raise
            skipped, plate_default, wide_default = "frame_not_supported", False, False
            unsupported = exc
        else:
            xo, yo, zo, tier = a.copy(), b.copy(), c.copy(), obs_rec["row_tier"].copy()
            groups.extend(obs_rec["groups"])
            if stations_off and ref_plate is not None:
                groups[:] = _split_off_plate(
                    groups, tier == TIER_CODES["plate_model"], src, xa, ya, ref_plate,
                    lambda rec: str((rec.get("velocity_source") or {}).get("name", ""))
                    .startswith("plate model"))
            if stations_off:
                # the record of the station route must not read as if a table was used
                obs_rec["stations"] = {
                    **obs_rec["stations"], "source": "none: no station velocity was used",
                    "frame": None, "sha256": None}
                obs_rec["station_up_applied"] = False

    rest = convertible & (tier == 0) if motion != "observed" else np.zeros(n, dtype=bool)
    if rest.any():
        if require_operation is not None:
            convert["require_operation"] = require_operation
        try:
            (a, b, c), rigid_rec = _quiet(_t.transform_xyz, xa[rest], ya[rest], za[rest],
                                          src_crs=src, dst_crs=dst, coord_epoch=ce[rest],
                                          **convert)
        except (_t.NoRouteError, ProjError) as err:
            if isinstance(err, _t.NoRouteError) and err.__cause__ is None:
                raise            # PROJ listed its operations and none meets the request
            # PROJ has no usable conversion either. Where the station route was left out
            # for a frame it could not have served, the refusal it would have given stands
            if skipped == "correction_holds_motion":
                unsupported = frame_refusal()
            if unsupported is None:
                raise
            raise unsupported from err
        xo[rest], yo[rest], zo[rest] = a, b, c
        done = rest.copy()
        done[rest] = np.isfinite(a) & np.isfinite(b) & np.isfinite(c)
        tier[done] = TIER_CODES["named_operation" if named else "rigid"]
        if done.any():
            # converted at its own epoch, a row is still at that epoch unless the target is
            # on a frame that moves with the plate
            mid = _one_lonlat(src, xa[done], ya[done], za[done], ce[done])
            fixed_out = _plate_fixed(dst, mid, float(np.median(ce[done])))
            groups.append((_ms.motion_record(
                "rigid" if fixed_out else "none",
                source_crs=src.name, target_crs=dst.name,
                observation_epoch_range=(float(ce[done].min()), float(ce[done].max())),
                operation=rigid_rec.get("operation"),
                operation_accuracy_m=rigid_rec.get("accuracy_m"),
                lidar_epoch_basis=epoch_basis, reference_epoch=target_epoch, **declared),
                int(done.sum())))
            if skipped == "correction_holds_motion" and ref_plate is not None:
                last = groups.pop()
                groups.extend(_split_off_plate([last], done, src, xa, ya, ref_plate,
                                               lambda rec: True))

    names = {v: k for k, v in TIER_CODES.items()}
    codes, counts = np.unique(tier, return_counts=True)
    legs = [r for r in (rigid_rec,) if r is not None]
    flags = [bool(r.get("validated")) for r in legs]
    if obs_rec is not None and obs_rec["validated"] is not None:
        flags.append(bool(obs_rec["validated"]))
    validated = all(flags) if flags else None
    record = {
        "operation": "points to a reference CRS and epoch",
        "motion": motion, "source_crs": src.name, "target_crs": dst.name,
        "source_crs_wkt": src.to_wkt(), "target_crs_wkt": dst.to_wkt(),
        "target_epoch": target_epoch, "epoch_basis": epoch_basis,
        "require_operation": require_operation,
        "plate_model_by_default": plate_default,
        "wide_search_by_default": wide_default,
        "station_route_skipped": skipped,
        "correction_reference": None if correction_reference is None else str(
            correction_reference),
        "reference_plate": ref_plate,
        "n_points": int(n), "n_out": int(np.isfinite(xo).sum()),
        "tiers": {names[int(c)]: int(k) for c, k in zip(codes, counts)},
        "row_tier": tier.reshape(shape), "tier_codes": dict(TIER_CODES),
        "groups": groups, "state": _ms.summarize_motion_states(groups),
        "observed": obs_rec, "rigid": rigid_rec, "validated": validated,
    }
    return (xo.reshape(shape), yo.reshape(shape), zo.reshape(shape)), record


def _split_off_plate(groups, rows, src, x, y, plate, is_target):
    """Split the one group ``is_target`` picks into rows on ``plate`` and rows off it."""
    plates = _row_plates(src, x[rows], y[rows]) if rows.any() else None
    if plates is None:
        return groups
    n_off = int(sum(p != plate for p in plates))
    out = []
    for rec, k in groups:
        if n_off and is_target(rec) and k == int(rows.sum()):
            if k - n_off:
                out.append((rec, k - n_off))
            out.append(({**rec, "off_reference_plate": True, "reference_plate": plate}, n_off))
        else:
            out.append((rec, k))
    return out


def _same_group(rec: dict) -> str:
    """What two chunk groups must share to be one group: all but counts and ranges."""
    steps = rec.get("step_events")
    kind = steps if steps in (None, "unknown") else ("some" if steps > 0 else "none")
    return repr(sorted((k, repr(v)) for k, v in rec.items()
                       if k not in ("observation_epoch_range", "velocity_flags", "step_events",
                                    "step_largest"))
                + [("step_events", kind)])


def merge_records(records) -> dict:
    """One record for several :func:`to_reference` calls over chunks of one point set.

    Every call must have used the same ``motion``, CRS pair, ``target_epoch``,
    ``epoch_basis`` and ``require_operation``; anything else raises
    ``ValueError``, because the chunks would not describe one conversion. The
    CRSs are compared by name and by ``source_crs_wkt`` and
    ``target_crs_wkt``, the whole definitions, as CRSs: two CRSs can share a
    name. A record without them is compared by name.

    Counts add (``n_points``, ``n_out``, ``tiers``). Groups that share a route,
    operation, velocity source, correction statement and kind of earthquake
    step result (events found, none found, not checked) become one group: row
    counts and ``velocity_flags`` add, ``observation_epoch_range`` is the
    union, ``step_events`` is the largest count of any chunk (the catalog
    events of two chunks overlap, so they are not added) and ``step_largest``
    the larger event. ``state`` is
    recomputed over the merged groups, so each line holds for exactly the
    rows it held for in the chunks.

    The merged record equals the record of one call over all rows except in
    the earthquake step lines. Each call checks the stations within reach of
    its own rows, so a chunk's step result describes that chunk: a chunk with
    no station in range is "not checked" where one call over all rows would
    have found stations, and one call over two distant clusters counts a
    station between them that neither chunk reaches. Lookup settings that the
    group record does not hold (``spread_threshold_mm_yr``,
    ``exclude_moving_mm_yr``, ``min_duration_yr``) are not compared: pass the
    same ones to every chunk.

    A merged record can be merged again (per file, then per site).
    ``validated`` is False if any chunk's is, True if every
    chunk that ran a conversion was validated, else None.
    ``station_up_mm_per_yr`` holds min, max and max_abs over the chunks; a
    median over all rows cannot be had from chunk medians and is None.
    ``stations_sha256`` lists the distinct station-table hashes (more than one
    means the table changed between chunks). ``n_records`` is the number of
    chunks. Per-row arrays (``row_tier``) stay with the caller.
    """
    records = list(records)
    if not records:
        raise ValueError("no records to merge")
    same = ("operation", "motion", "source_crs", "target_crs", "target_epoch", "epoch_basis",
            "require_operation", "tier_codes")
    first = records[0]
    # one value when every chunk agrees; a list of the cases when chunks differ
    skips = [r.get("station_route_skipped") for r in records]
    mixed = any(isinstance(s, list) for s in skips) or len(set(map(repr, skips))) > 1
    cases = sorted({c for s in skips for c in (s if isinstance(s, list) else [s])
                    if c is not None})
    refs = sorted({c for r in records for c in (
        r.get("correction_reference") if isinstance(r.get("correction_reference"), list)
        else [r.get("correction_reference")]) if c is not None})
    # the plate of a held correction's reference: one name, or the names when chunks differ
    plates = sorted({p for r in records for p in (
        r.get("reference_plate") if isinstance(r.get("reference_plate"), list)
        else [r.get("reference_plate")]) if p is not None})
    for key in same:
        if any(r[key] != first[key] for r in records[1:]):
            raise ValueError(f"records differ in {key!r}: "
                             f"{sorted({repr(r[key]) for r in records})}")
    wkts = {}
    for key in ("source_crs_wkt", "target_crs_wkt"):
        found = [r[key] for r in records if r.get(key) is not None]
        if found and not _same_crs(found):
            side = key.removesuffix("_wkt")
            raise ValueError(f"records differ in {side!r}: the CRSs share the name "
                             f"{first[side]!r} and have different definitions ({key})")
        wkts[key] = found[0] if found else None
    tiers: dict[str, int] = {}
    merged: dict[str, list] = {}
    for r in records:
        for name, k in r["tiers"].items():
            tiers[name] = tiers.get(name, 0) + int(k)
        for rec, k in r["groups"]:
            key = _same_group(rec)
            if key not in merged:
                merged[key] = [dict(rec), int(k)]
                continue
            out = merged[key][0]
            merged[key][1] += int(k)
            a, b = out["observation_epoch_range"], rec["observation_epoch_range"]
            if a is None or b is None:
                out["observation_epoch_range"] = a if b is None else b
            else:
                out["observation_epoch_range"] = (min(a[0], b[0]), max(a[1], b[1]))
            fa, fb = out["velocity_flags"], rec["velocity_flags"]
            if (fa is None) != (fb is None):
                raise ValueError("groups of one route differ in whether they carry "
                                 "velocity_flags")
            if fa is not None:
                out["velocity_flags"] = {k2: fa.get(k2, 0) + fb.get(k2, 0)
                                         for k2 in dict.fromkeys([*fa, *fb])}
            out["step_largest"] = _ms._larger_step(out.get("step_largest"),
                                                   rec.get("step_largest"))
            sa, sb = out["step_events"], rec["step_events"]
            if sa not in (None, "unknown"):       # same kind by the group key
                out["step_events"] = max(sa, sb)
    groups = [(rec, k) for rec, k in merged.values()]
    flags = [r["validated"] for r in records if r["validated"] is not None]
    ups, hashes = [], set()
    for r in records:
        if "n_records" in r:                      # already a merged record
            ups.append(r["station_up_mm_per_yr"])
            hashes.update(r["stations_sha256"])
        elif r.get("observed") is not None:
            ups.append(r["observed"].get("station_up_mm_per_yr"))
            hashes.add((r["observed"].get("stations") or {}).get("sha256"))
    ups = [u for u in ups if u]
    up = None
    if ups:
        up = {"min": min(u["min"] for u in ups), "median": None,
              "max": max(u["max"] for u in ups), "max_abs": max(u["max_abs"] for u in ups)}
    return {
        **{key: first[key] for key in same}, **wkts,
        "n_records": sum(int(r.get("n_records", 1)) for r in records),
        "n_points": sum(int(r["n_points"]) for r in records),
        "n_out": sum(int(r["n_out"]) for r in records),
        "tiers": tiers, "groups": groups, "state": _ms.summarize_motion_states(groups),
        "validated": (all(flags) if flags else None),
        "plate_model_by_default": any(bool(r.get("plate_model_by_default")) for r in records),
        "wide_search_by_default": any(bool(r.get("wide_search_by_default")) for r in records),
        "station_route_skipped": cases if mixed else skips[0],
        "correction_reference": refs[0] if len(refs) == 1 else (refs or None),
        "reference_plate": plates[0] if len(plates) == 1 else (sorted(plates) or None),
        "station_up_mm_per_yr": up,
        "stations_sha256": sorted(h for h in hashes if h),
    }
