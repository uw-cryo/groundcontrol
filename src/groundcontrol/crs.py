"""AOI-aware datum + epoch transforms (thin pyproj wrapper).

Implements the verified directives in docs/crs_implementation.md — the
fail-loud transformer pattern (§2), decimal-year helpers (plan B9), and the
two-stage epoch model (§1). Recipes follow uw-cryo/3D_CRS_Transformation_Resources,
except where docs/crs_implementation.md says a route differs (PROJ's EGM96
route from NAVD88, behind the srtm and nasadem presets); theory is cited
there, not re-documented here.

TODO(D6): the tt rule (which epoch feeds the 4D time argument) is PROVISIONAL —
see docs/crs_implementation.md §1. Validate numerically against the CRS fixtures
(CORS coord_14/coord_20 pairs, closure matrix) before trusting it.
"""

from __future__ import annotations

import functools
import logging
import warnings
from typing import Protocol, runtime_checkable

import numpy as np
import pandas as pd
import re
from dataclasses import dataclass, field

import pyproj
from pyproj.transformer import TransformerGroup

logger = logging.getLogger(__name__)
logger.addHandler(logging.NullHandler())

#: Row count above which a report stops carrying its PER-ROW array (the aggregate fields and
#: the durable per-row COLUMN still cover it). Mirrors ``velocity.PER_ROW_PROVENANCE_MAX``.
#:
#: Not a memory nicety — a correctness-adjacent performance trap. pandas ``__finalize__``
#: runs ``deepcopy(other.attrs)`` on essentially every DataFrame operation, so a per-row list
#: parked in ``attrs`` is deep-copied, element by element, for the rest of the frame's life.
#: Measured 2026-08-08 on a 13.3 M-point ICESat-2 set: **1.98 billion** ``deepcopy`` calls
#: (~2,270 s) across one preprocessing run — writing a CSV took 129 s instead of 3 s, and one
#: diagnostic PNG took 241 s instead of 16 s. Per-row provenance belongs in a column
#: (``epoch_residual_m``), never in ``attrs``.
PER_ROW_PROVENANCE_MAX = 100_000


def _per_row(values):
    """Per-row report payload: a plain list up to :data:`PER_ROW_PROVENANCE_MAX`, else None."""
    return [float(v) for v in values] if len(values) <= PER_ROW_PROVENANCE_MAX else None


#: Public API (Phase D). Consumers keep the submodule-qualified convention
#: (``from groundcontrol.crs import propagate_epoch``); nothing is re-exported
#: from the package ``__init__``.
__all__ = [
    # errors
    "NoTransformPathError",
    "RequiredOperationError",
    # decimal-year helpers (plan B9)
    "decyear",
    "decyear_inv",
    # stage 1 — frame transforms
    "get_transformer",
    "transform_points",
    "land_horizontal",
    "ngs_datum_to_epsg",
    "is_dynamic_frame",
    # NAD83 realization classifier
    "NAD83_REALIZATIONS",
    "NAD83Realization",
    "nad83_realization",
    "NAD83_GEOGRAPHIC_CRS",
    "RealizationShift",
    "realization_shift",
    # stage 2 — intra-frame epoch propagation
    "PLATE_MOTION_RATE_BOUND",
    "PlateMotionModel",
    "EulerPoleModel",
    "ITRF2020PMM",
    "ITRF2020_PMM_DEG_PER_MYR",
    "ITRF2020_ORB_MM_PER_YR",
    "assign_plate",
    "enu_to_ecef",
    "ecef_to_enu",
    "check_frame_epoch_reduced",
    "propagate_epoch",
    # frame comparison
    "horizontal_2d",
    "grid_signature",
    "vertical_kind",
    "VERTICAL_KINDS",
    "FrameComparison",
    "compare_frames",
    "assert_same_frame",
    # what a raster dataset declares (CRS + GDAL coordinate epoch)
    "EPOCH_SOURCES",
    "CRS_SOURCES",
    "DatasetFrame",
    "dataset_frame",
    # projected grid frame <-> true local ENU
    "grid_jacobian",
    "grid_to_enu_vector",
    "enu_to_grid_vector",
    "grid_to_enu_gradient",
    "enu_to_grid_gradient",
    "grid_to_true_azimuth",
    "grid_convergence",
]


class NoTransformPathError(RuntimeError):
    """No usable coordinate operation exists (e.g. required grid missing).

    Raised instead of pyproj's bare ``IndexError`` when a ``TransformerGroup``
    has no available transformers under ``allow_ballpark=False`` (plan B6).
    Carries the diagnostic payload that is also logged (crs_implementation §7.5).
    """

    def __init__(self, message: str, diagnostics: dict | None = None):
        super().__init__(message)
        self.diagnostics = diagnostics or {}


class RequiredOperationError(NoTransformPathError):
    """The operation a caller required by name is not available exactly once.

    Raised by :func:`get_transformer` when ``require_operation`` is given and
    zero, or more than one, of the available candidates carry every required
    name. A subclass of :class:`NoTransformPathError`, so existing handlers
    still catch it; ``diagnostics`` lists the candidates that were offered.
    """


# ---------------------------------------------------------------------------
# Decimal-year helpers (plan Appendix B9 — hardened spec)
# ---------------------------------------------------------------------------

def _to_utc_naive(values) -> pd.Series:
    """Parse to datetimes; tz-aware -> UTC, naive assumed UTC; NaT preserved."""
    s = pd.Series(values)
    dt = pd.to_datetime(s, utc=True, errors="coerce")
    return dt.dt.tz_localize(None)


def _year_bounds(year: pd.Series) -> tuple[pd.Series, pd.Series]:
    y = year.astype("Int64")
    start = pd.to_datetime(y.astype("string"), format="%Y", errors="coerce")
    nxt = pd.to_datetime((y + 1).astype("string"), format="%Y", errors="coerce")
    return start, nxt


def decyear(dt):
    """Datetime -> decimal year. Leap-exact and sub-daily precise.

    Polymorphic: str / datetime / pd.Timestamp scalars, or Series /
    DatetimeIndex / array-likes (returns a float Series aligned to the input
    index where one exists). tz-aware input is converted to UTC; naive input
    is assumed UTC. NaT -> NaN.

    Formula: ``year + (t - year_start) / (next_year_start - year_start)`` —
    2010-01-01T00:00 -> 2010.0 exactly; 2010-07-02T12:00 -> 2010.5 exactly
    (non-leap); 2020-07-02T00:00 -> 2020.5 exactly (leap).
    """
    scalar = not isinstance(dt, (pd.Series, pd.DatetimeIndex, np.ndarray, list, tuple))
    index = dt.index if isinstance(dt, pd.Series) else None
    t = _to_utc_naive([dt] if scalar else dt)
    year = t.dt.year
    start, nxt = _year_bounds(year)
    frac = (t - start) / (nxt - start)
    out = year.astype("float64") + frac
    if scalar:
        return float(out.iloc[0])
    return pd.Series(out.to_numpy(dtype="float64"), index=index, name="decyear")


def decyear_inv(dy):
    """Decimal year -> pd.Timestamp (UTC-naive). Inverse of :func:`decyear`.

    Round-trip accuracy: better than 1 second. NaN -> NaT.
    """
    scalar = np.isscalar(dy)
    s = pd.Series([dy] if scalar else dy, dtype="float64")
    year = np.floor(s)
    start, nxt = _year_bounds(year)
    out = start + (s - year) * (nxt - start)
    if scalar:
        return out.iloc[0]
    index = dy.index if isinstance(dy, pd.Series) else None
    return pd.Series(out.to_numpy(), index=index, name="datetime")


# ---------------------------------------------------------------------------
# Fail-loud transformer selection (crs_implementation.md §2)
# ---------------------------------------------------------------------------

#: pyproj appends this to ``Transformer.description`` under ``always_xy=True``;
#: the names of unavailable operations do not carry it.
_AXIS_SUFFIX = " (with axis order normalized for visualization)"
_LEG_SEP = " + "


def _strip_axis_suffix(text: str) -> str:
    return text[: -len(_AXIS_SUFFIX)] if text.endswith(_AXIS_SUFFIX) else text


def _required_names(require_operation) -> tuple[str, ...]:
    """Normalize ``require_operation`` to a tuple of operation names."""
    if require_operation is None:
        return ()
    if isinstance(require_operation, str):
        names = (require_operation,)
    else:
        try:
            names = tuple(require_operation)
        except TypeError:
            names = None
    if names is None or any(not isinstance(n, str) for n in names):
        raise ValueError(
            "require_operation must be an operation name (str) or a sequence of them "
            f"(got {require_operation!r})")
    if not names or any(not n.strip() for n in names):
        raise ValueError(
            f"require_operation is empty or holds an empty name (got {require_operation!r}); "
            "an empty requirement would match every candidate")
    if any(n != n.strip() for n in names):
        raise ValueError(
            f"require_operation names must not have leading or trailing whitespace "
            f"(got {require_operation!r})")
    return tuple(_strip_axis_suffix(n) for n in names)


def _has_operations(description: str, names) -> bool:
    """True when every name is a whole leg (or a run of whole legs) of ``description``.

    A PROJ description joins its legs with ``" + "``. A name matches only
    between leg boundaries, so a fragment (``"(7)"``, ``"Saba to WGS 84 (1)"``
    inside ``"BES2020 Saba to WGS 84 (1)"``) or a forward name against its
    ``"Inverse of ..."`` leg does not; operation names that themselves contain
    ``" + "`` and a full description still do.
    """
    text = _LEG_SEP + _strip_axis_suffix(description) + _LEG_SEP
    return all(_LEG_SEP + n + _LEG_SEP in text for n in names)


def get_transformer(source_crs, target_crs, aoi_bounds_4326=None, *,
                    allow_ensemble: bool = False,
                    require_operation=None) -> pyproj.Transformer:
    """Select the best available coordinate operation, loudly.

    Parameters
    ----------
    source_crs, target_crs : anything ``pyproj.CRS`` accepts (EPSG string,
        WKT2, ``pyproj.CRS``). Compound sources like ``"EPSG:6318+5703"`` are
        supported.
    aoi_bounds_4326 : optional (west, south, east, north) in **degrees**
        (EPSG:4326). ``pyproj.aoi.AreaOfInterest`` takes degrees — never pass
        projected bounds (crs_implementation §2). Per plan B7: use the bounds
        of the datum *subset* being transformed.
    require_operation : optional str or sequence of str. Names of operations
        that the selected route must contain, for example ``("ITRF2014 to
        ITRF96 (2)", "ITRF96 to NZGD2000 (7)")``. Without it, the function
        returns the first available route in PROJ's order. Where PROJ offers
        several routes whose stated accuracies differ by a few millimeters,
        that order can change with the PROJ database, and the result changes
        with it. With it, exactly one available route must contain every
        name, and that route is returned even when PROJ ranks another first.
        If no route matches, or more than one does,
        :class:`RequiredOperationError` is raised. Its message lists the
        available routes and, when none matches, each matching route that is
        unavailable because a grid is missing. Default ``None``: the
        selection is unchanged.

        A route's ``.description`` joins its operations with ``" + "``.
        Write each name in full as it appears there, including a leading
        ``"Inverse of "``. Matching is case-sensitive, and part of a name
        does not match. Operations you do not name are not checked, so the
        returned route may contain other steps: check its ``.accuracy`` and
        ``.description``, or pass the full description as the only name to
        fix the whole route. Operation names come from the EPSG database
        that ships with PROJ, and EPSG renames operations between releases;
        pyproj versions also add different text to descriptions. A name
        written for one PROJ version can therefore match nothing in another,
        and the function then raises rather than using a different route.
        Single operation names change less often than full descriptions.
        Only this function takes the keyword; :func:`transform_points` and
        the assess path (``groundcontrol-assess``) do not.

    Returns a single-operation transformer from the ``TransformerGroup`` (its
    ``.definition``/``.accuracy`` are real — a multi-candidate ``from_crs``
    transformer returns placeholders; crs_implementation §7.1).

    Raises :class:`NoTransformPathError` when nothing is available under
    ``allow_ballpark=False`` (never a silent ballpark/degraded result), and
    warns when better operations exist but are unavailable (missing grids).

    Refuses (``ValueError``) a WGS 84 ENSEMBLE on one side against a specific
    realization or frame on the other (``EPSG:4326``/``326xx`` vs NAD83(2011),
    ITRF2014, WGS 84 (G2139), ...): PROJ resolves that pair with a null
    operation of stated accuracy 2 m, so the 1.3-1.5 m real offset between the
    realized coordinates and the target simply vanishes. The remedy is to
    declare the realization the coordinates are actually in (``source_crs=``
    ``EPSG:9989`` for ICESat-2, ``--vdatum ellipsoid:<realization>`` for a
    product), not ``allow_ensemble=True``, which accepts the null operation on
    the record (WARNING) for the rare case where 2 m is genuinely enough.
    """
    required = _required_names(require_operation)
    cmp = compare_frames(source_crs, target_crs)
    if cmp.ensemble_vs_realization:
        if _is_wgs84_ensemble(horizontal_2d(source_crs)):
            remedy = ("declare the realization the source coordinates are really in "
                      "(source_crs=EPSG:9989 / 7912 / 9755 ...) rather than the ensemble")
        else:
            remedy = ("give the target as the realization its heights are really on (a "
                      "realized 3D/compound target CRS, or --vdatum <vertical>:<realization> / "
                      "--vdatum ellipsoid:<realization> on the cli) rather than the ensemble")
        msg = (f"refusing {cmp.a!r} -> {cmp.b!r}: {cmp.describe()}; {remedy}, or pass "
               "allow_ensemble=True to accept the 2 m-ambiguity operation on the record.")
        if not allow_ensemble:
            raise ValueError(msg)
        warnings.warn(msg.replace("refusing", "allow_ensemble=True:"), stacklevel=2)
        logger.warning(msg.replace("refusing", "allow_ensemble=True:"))
    aoi = pyproj.aoi.AreaOfInterest(*aoi_bounds_4326) if aoi_bounds_4326 is not None else None
    tg = TransformerGroup(
        source_crs, target_crs,
        area_of_interest=aoi, allow_ballpark=False, always_xy=True,
    )
    unavailable = [
        {"name": op.name, "grids": [g.short_name for g in op.grids if not g.available]}
        for op in tg.unavailable_operations
    ]
    if not tg.transformers:
        diag = {
            "source_crs": str(source_crs),
            "target_crs": str(target_crs),
            "aoi_bounds_4326": aoi_bounds_4326,
            "unavailable_operations": unavailable,
        }
        msg = (
            f"No usable transform {source_crs!r} -> {target_crs!r} with allow_ballpark=False. "
            f"{len(unavailable)} operation(s) unavailable (missing grids: "
            f"{sorted({g for u in unavailable for g in u['grids']})}). "
            "Remedies: TransformerGroup(...).download_grids(), `pyproj sync`, or PROJ_NETWORK=ON."
        )
        logger.error(msg, extra={"diagnostics": diag})
        raise NoTransformPathError(msg, diag)
    chosen = tg.transformers[0]
    if required:
        matches = [t for t in tg.transformers if _has_operations(t.description, required)]
        if len(matches) != 1:
            blocked = [u for u in unavailable if _has_operations(u["name"], required)]
            diag = {
                "source_crs": str(source_crs),
                "target_crs": str(target_crs),
                "aoi_bounds_4326": aoi_bounds_4326,
                "require_operation": list(required),
                "candidates": [{"name": t.description, "accuracy": t.accuracy}
                               for t in tg.transformers],
                "matches": [t.description for t in matches],
                "unavailable_operations": unavailable,
                "unavailable_matches": blocked,
            }
            if matches:
                why = (f"{len(matches)} of {len(tg.transformers)} available candidates match; "
                       "name more of the route so that exactly one does")
            else:
                why = f"none of the {len(tg.transformers)} available candidates match"
                if blocked:
                    named = [f"{u['name']} (missing grids: {sorted(u['grids'])})"
                             for u in blocked[:5]]
                    rest = len(blocked) - len(named)
                    why += (f"; {len(blocked)} matching operation(s) are unavailable: "
                            + " || ".join(named)
                            + (f" || ... and {rest} more (all in "
                               ".diagnostics['unavailable_matches'])" if rest else ""))
            shown = [t.description for t in tg.transformers[:10]]
            more = len(tg.transformers) - len(shown)
            msg = (
                f"Required operation {list(required)!r} for {source_crs!r} -> {target_crs!r}: "
                f"{why}. No other operation is substituted. Available: "
                + " || ".join(shown)
                + (f" || ... and {more} more (all in .diagnostics['candidates'])" if more else "")
            )
            logger.error(msg, extra={"diagnostics": diag})
            raise RequiredOperationError(msg, diag)
        chosen = matches[0]
        if chosen is not tg.transformers[0]:
            logger.info(
                "require_operation selected a candidate PROJ does not rank first (PROJ's first: "
                "%s | accuracy %s m)", tg.transformers[0].description, tg.transformers[0].accuracy)
    if not tg.best_available:
        # after the name guard: a refused requirement uses no operation at all
        missing = sorted({g for u in unavailable for g in u["grids"]})
        warnings.warn(
            f"Best transform {source_crs!r} -> {target_crs!r} unavailable (missing grids: "
            f"{missing}); using an available lower-accuracy operation. "
            "Provision grids for full accuracy.",
            stacklevel=2,
        )
    logger.info(
        "transform selected: %s -> %s | %s | accuracy %s m | candidates %d, unavailable %d",
        source_crs, target_crs, chosen.description, chosen.accuracy,
        len(tg.transformers), len(unavailable),
    )
    _warn_weak_route(source_crs, target_crs, chosen)
    return chosen


#: stated accuracy (m) at or above which :func:`get_transformer` warns
LOW_ACCURACY_M = 1.0


def _datum_name(crs_like) -> str:
    h = horizontal_2d(crs_like)
    d = h.datum if h.datum is not None else h.datum_ensemble
    return d.name if d is not None else h.name


def _vertical_datum_name(crs_like) -> str | None:
    crs = pyproj.CRS.from_user_input(crs_like)
    for sub in (crs.sub_crs_list or []):
        if sub.is_vertical and sub.datum is not None:
            return sub.datum.name
    return None


def _warn_weak_route(source_crs, target_crs, chosen) -> None:
    """Warn (never refuse) when the selected route's stated accuracy is
    :data:`LOW_ACCURACY_M` or more, or unknown, or when the route is a null
    operation between two different datums, which leaves coordinates
    unchanged. A stated accuracy is a reason to check the route, not proof
    that it is wrong, so the caller decides; ``require_operation`` pins a
    route. See docs/crs_implementation.md section 2."""
    acc = getattr(chosen, "accuracy", None)
    a, b = _datum_name(source_crs), _datum_name(target_crs)
    changes_datum = (a != b or _vertical_datum_name(source_crs)
                     != _vertical_datum_name(target_crs))
    reasons = []
    if acc is None or acc < 0:
        # a projection or unit change has no accuracy to state (PROJ 9.9
        # reports -1 for one, PROJ 9.7 reports 0): only a route that
        # changes a datum is suspect without one
        if changes_datum:
            reasons.append("PROJ states no accuracy for it")
    elif acc >= LOW_ACCURACY_M:
        reasons.append(f"its stated accuracy is {acc:g} m")
    defn = (getattr(chosen, "definition", "") or "").strip().lstrip("+")
    if defn.startswith("proj=noop"):
        if a != b:
            reasons.append(f"it is a null operation between {a} and {b}, so "
                           "coordinates are not changed")
    if not reasons:
        return
    def _label(c):
        text = str(c)
        return text if len(text) <= 40 else pyproj.CRS.from_user_input(c).name

    msg = (f"transform {_label(source_crs)} -> {_label(target_crs)}: check the selected "
           f"route before relying on it: {'; and '.join(reasons)}. Route: "
           f"{getattr(chosen, 'description', chosen)}. require_operation pins a "
           "route.")
    warnings.warn(msg, stacklevel=3)
    logger.warning(msg)


# ---------------------------------------------------------------------------
# NGS realization mapping + per-datum horizontal landing (plan B7)
# ---------------------------------------------------------------------------

def transform_points(gdf, target_crs, tt, height_col: str = "height",
                     source_crs=None, aoi_bounds_4326=None, *, allow_ensemble: bool = False):
    """Transform 2D-geometry + height-column points into a target 3D frame.

    The packaged form of the canonical pattern in docs/quickstart.md §2: ONE
    3D/4D transformer applied to (x, y, h, tt) arrays — heights are never
    routed through ``to_crs`` (crs_implementation §5).

    Parameters
    ----------
    gdf : GeoDataFrame with 2D point geometry and a numeric ``height_col``.
    target_crs : the DEM/working frame — EPSG string, WKT2, or ``pyproj.CRS``
        (3D or compound; a declared frame overriding a lying embedded WKT is
        the caller's responsibility — see quickstart).
    tt : scalar decimal year or per-row array/Series — the 4D time coordinate.
        REQUIRED and explicit: per the provisional D6 rule (TODO(D6)), pass the
        target/product epoch for plate-fixed sources going to a dynamic frame,
        or per-row ``coord_epoch`` for dynamic-frame sources.
    source_crs : source 3D/compound CRS. Default: ``gdf.crs`` if it is already
        compound/3D; else built from ``gdf.crs`` + a single uniform non-null
        ``vertical_crs`` column value. Anything ambiguous raises, and so does a ``gdf.crs`` with an
        ellipsoid and no datum; one with ``+towgs84`` is converted by those parameters. No datum is guessed.
    aoi_bounds_4326 : optional degrees bounds for operation selection;
        defaults to the gdf's bounds in EPSG:4326.
    allow_ensemble : accept a WGS 84 ensemble against a realization (see
        :func:`get_transformer`; the remedy is a real ``source_crs``).

    Returns a copy: geometry in ``target_crs`` (2D points), ``height_col``
    replaced by the transformed height, and ``transform_id`` stamped when the
    column exists. Other provenance columns (``native_*``) are untouched.
    """
    import geopandas as gpd

    if source_crs is None:
        if gdf.crs is None:
            raise ValueError("gdf has no CRS and source_crs was not given")
        if gdf.crs.is_compound or len(gdf.crs.axis_info) == 3:
            source_crs = gdf.crs
        elif "vertical_crs" in gdf.columns:
            vcodes = gdf["vertical_crs"].dropna().unique()
            if len(vcodes) != 1 or gdf["vertical_crs"].isna().any():
                raise ValueError(
                    f"vertical_crs is not a single uniform value ({list(vcodes)!r}); "
                    "pass source_crs explicitly — the vertical datum is never guessed")
            auth = None if "unknown" in _datum_name(gdf.crs).lower() else gdf.crs.to_authority()  # PROJ would guess one; +towgs84 stays in the definition
            source_crs = f"{auth[0]}:{auth[1]}+{str(vcodes[0]).split(':')[-1]}" if auth else pyproj.crs.CompoundCRS(f"{gdf.crs.name} + {vcodes[0]}", [gdf.crs, vcodes[0]])
        else:
            raise ValueError("cannot infer the source vertical datum; pass source_crs")
    if aoi_bounds_4326 is None:
        aoi_bounds_4326 = tuple(gdf.geometry.to_crs(4326).total_bounds)  # AOI use only
    t = get_transformer(source_crs, target_crs, aoi_bounds_4326=aoi_bounds_4326,
                        allow_ensemble=allow_ensemble)
    h = pd.to_numeric(gdf[height_col], errors="raise").to_numpy(dtype="float64")
    tt_arr = np.full(len(gdf), float(tt)) if np.isscalar(tt) else np.asarray(tt, dtype="float64")
    if np.isnan(tt_arr).any():
        raise ValueError("tt contains NaN — every point needs an epoch (D6 rule)")
    x, y, h2, _ = t.transform(gdf.geometry.x.to_numpy(), gdf.geometry.y.to_numpy(),
                              h, tt_arr, errcheck=True)
    out = gdf.copy()
    out[out.geometry.name] = gpd.points_from_xy(x, y)
    out = out.set_crs(target_crs, allow_override=True)
    out[height_col] = h2
    if "transform_id" in out.columns:
        out["transform_id"] = (
            f"transform_points:{source_crs}->{target_crs}|acc={t.accuracy}m")
    logger.info("transform_points: %d pts %s -> %s | %s | accuracy %s m",
                len(out), source_crs, target_crs, t.description, t.accuracy)
    return out


#: NGS datasheet ``posDatum`` / OPUS ``refFrame`` strings -> EPSG geographic 2D CRS.
#: State HPGN/HARN readjustments are labelled by year (1991-1999) on datasheets;
#: they are all NAD83(HARN) EPSG:4152 for transformation purposes (NADCON5).
_NGS_DATUM_RULES = (
    ("2011", "EPSG:6318"),
    ("NSRS2007", "EPSG:4759"),
    ("2007", "EPSG:4759"),
    ("CORS96", "EPSG:6783"),
    ("FBN", "EPSG:8860"),
    ("HARN", "EPSG:4152"),
    ("1991", "EPSG:4152"), ("1992", "EPSG:4152"), ("1993", "EPSG:4152"),
    ("1994", "EPSG:4152"), ("1995", "EPSG:4152"), ("1996", "EPSG:4152"),
    ("1997", "EPSG:4152"), ("1998", "EPSG:4152"), ("1999", "EPSG:4152"),
    ("1986", "EPSG:4269"),
)


def ngs_datum_to_epsg(datum: str) -> str:
    """Map an NGS realization string (e.g. ``'NAD 83(1992)'``) to its EPSG CRS.

    Raises ``ValueError`` listing the supported realizations for anything
    unrecognized (fail-loud: an unmapped realization must never be silently
    carried as if it were NAD83(2011)).
    """
    s = (datum or "").upper().replace(" ", "").replace("_", "")
    if s.startswith("NAD83") or s.startswith("NAD_83"):
        for token, epsg in _NGS_DATUM_RULES:
            if token in s:
                return epsg
    raise ValueError(
        f"unrecognized NGS realization {datum!r}; supported: NAD83 "
        "(1986/1991-1999 state HARN/HARN/FBN/CORS96/NSRS2007/2007/2011)"
    )


def _plate_fixed_datum(crs_obj) -> bool:
    """True when the CRS's datum is plate-fixed (static, non-ITRF-aliased).

    Datum *type* metadata does not encode plate-fixity: ETRS89 is an EPSG
    datum ensemble whose members are all Eurasia-fixed, while the WGS84
    ensemble (and WGS84-named single frames from PROJ strings) are
    ITRF-aliased in practice. Rule: dynamic frames are never plate-fixed;
    WGS84 by *name* is treated as dynamic-aliased; every other geodetic
    frame or ensemble (NAD83*, ETRS89, GDA*, ...) is treated as plate-fixed
    — fail-loud rather than fabricate plate motion.
    """
    d = _horizontal_datum_of(pyproj.CRS.from_user_input(crs_obj))
    name = ((d.name or "") if d is not None else "").upper()
    # ETRF realizations are ITRF rotated onto the Eurasian plate: a point on
    # the stable plate keeps its coordinates by construction, so applying
    # ITRF-frame velocities to them fabricates plate motion. EPSG types them
    # dynamic (frame reference epoch 1989.0); for propagation they are
    # plate-fixed, whether the datum arrives with DYNAMIC, an id, or a name.
    if re.search(r"EUROPEAN TERRESTRIAL REFERENCE FRAME|\bETRF ?\d{2,4}", name.replace("_", " ")):
        return True
    if is_dynamic_frame(crs_obj):      # DYNAMIC property, registry id, or name
        return False
    # WGS 84 by name is ITRF-aliased; PROJ's synthesized "Unknown based on ...
    # using towgs84=..." names carry no frame identity and must not match
    if re.search(r"\bWGS ?(19)?84\b|WORLD GEODETIC", name) and not name.startswith("UNKNOWN"):
        return False
    return True


def _horizontal_datum_of(crs):
    """The datum of the horizontal member: a compound CRS on an older pyproj
    carries none of its own, and the member object keeps its datum id."""
    datum = crs.datum
    if datum is None and crs.is_compound:
        datum = crs.sub_crs_list[0].datum
    return datum


def is_dynamic_frame(crs_like) -> bool:
    """True when the CRS's datum is a *dynamic* reference frame (ITRF/IGS...).

    Dynamic-frame coordinates are only meaningful with a coordinate epoch —
    time-dependent transforms must be evaluated at each point's
    ``coord_epoch`` (crs_implementation §1).

    The WKT2 ``DYNAMIC`` property decides when present. GeoTIFF keys cannot
    carry it, so a 2D raster in WGS 84 (G2139) or ITRF2014 reads back as a
    plain geodetic reference frame with its datum name and EPSG id intact;
    the datum identity then decides: the EPSG registry's frame reference
    epoch for a datum with an id, else the name (ITRF, IGS, IGb, ETRF,
    WGS 84 (Gnnnn)). A datum ensemble (EPSG:4326) is never dynamic.
    """
    # from_user_input keeps a CRS object as is; pyproj.CRS(obj) re-parses
    # its WKT and loses the nested datum id (PROJ omits it under a parent id)
    crs = pyproj.CRS.from_user_input(crs_like)
    datum = _horizontal_datum_of(crs)
    if datum is None:
        return False
    if "dynamic" in (datum.type_name or "").lower():
        return True
    if "ensemble" in (datum.type_name or "").lower():
        return False
    ident = datum.to_json_dict().get("id") or {}
    if ident.get("code") is None:
        # a WKT2 export omits the nested datum id under the CRS's own id;
        # the CRS id (which survives) names the datum through the registry
        member = pyproj.CRS(crs.sub_crs_list[0]) if crs.is_compound else crs
        if member.is_bound and member.source_crs is not None:
            member = member.source_crs      # a TOWGS84-bound CRS: the id sits on its source
        auth = member.to_authority()
        if auth is not None:
            try:
                ident = (pyproj.CRS.from_authority(*auth).datum.to_json_dict().get("id") or {})
            except pyproj.exceptions.CRSError:
                ident = {}
    if ident.get("code") is not None:
        known = _registry_dynamic_datum(str(ident.get("authority") or "EPSG"), str(ident["code"]))
        if known is not None:
            return known
    return bool(_DYNAMIC_DATUM_NAME.search((datum.name or "").replace("_", " ")))


#: datum names of dynamic frames, for a datum without a registry id
_DYNAMIC_DATUM_NAME = re.compile(
    r"International Terrestrial Reference Frame|\bITRF ?\d{2,4}|\bIG[Sb] ?\d{2}\b|"
    r"European Terrestrial Reference Frame|\bETRF ?\d{2,4}|"
    r"Australian Terrestrial Reference Frame|\bATRF ?\d{4}|"
    r"World Geodetic System 1984 \(G\d{3,4}\)|WGS ?84 ?\(G\d{3,4}\)", re.I)


def _registry_dynamic_datum(auth: str, code: str):
    """True/False from PROJ's registry (a dynamic datum carries a frame
    reference epoch), None when the datum is not in the installed proj.db."""
    return _registry_dynamic_datum_cached(auth, str(code), pyproj.datadir.get_data_dir())


@functools.lru_cache(maxsize=None)
def _registry_dynamic_datum_cached(auth: str, code: str, data_dir: str):
    import pathlib
    import sqlite3
    db = pathlib.Path(data_dir).resolve() / "proj.db"   # as_uri needs an absolute path
    if not db.exists():
        return None
    try:
        con = sqlite3.connect(db.as_uri() + "?mode=ro", uri=True)
        try:
            row = con.execute(
                "select frame_reference_epoch from geodetic_datum "
                "where auth_name=? and code=?", (auth, code)).fetchone()
        finally:
            con.close()
    except (sqlite3.Error, ValueError) as exc:  # foreign schema, unreadable file, odd path
        logger.warning("proj.db at %s could not be queried for datum %s:%s (%s); deciding by name",
                       db, auth, code, exc)
        return None
    if row is None:
        return None
    return row[0] is not None


# ---------------------------------------------------------------------------
# NAD83 realization — one classifier for every consumer
# ---------------------------------------------------------------------------
# Three repos classified NAD83 realizations by hand in one week (datum-name
# string matching, each slightly different). The EPSG datum code is the
# authority when the CRS carries one; a WKT1 LAS header or an Esri .prj
# without ids falls back to the datum NAME as PROJ normalizes it (an Esri
# "D_North_American_1983_HARN" comes back as the EPSG name). A CRS that is
# NAD83-family but matches neither table raises: a new realization is a fact
# to add here, not to guess.

#: canonical realization token by EPSG geodetic datum code (every NAD83-family
#: geodetic datum in EPSG as of PROJ 9.8 except 1414, the California SRN epoch
#: 2025.0 network realization, which raises until it has a token)
_NAD83_DATUM_CODES = {
    6269: "NAD83(1986)",
    6152: "NAD83(HARN)",
    1212: "NAD83(HARN Corrected)",
    1133: "NAD83(CORS96)",
    1211: "NAD83(FBN)",
    6759: "NAD83(NSRS2007)",
    1116: "NAD83(2011)",
    1117: "NAD83(PA11)",
    1118: "NAD83(MA11)",
    1221: "NAD83(MARP00)",
    1249: "NAD83(PACP00)",
    6140: "NAD83(CSRS)",
    1192: "NAD83(CSRS96)",
    1193: "NAD83(CSRS)v2",
    1194: "NAD83(CSRS)v3",
    1195: "NAD83(CSRS)v4",
    1196: "NAD83(CSRS)v5",
    1197: "NAD83(CSRS)v6",
    1198: "NAD83(CSRS)v7",
    1365: "NAD83(CSRS)v8",
}
#: the same tokens by datum name, for a CRS that carries no datum id (a WKT
#: rebuilt by PROJ, a compound member, an Esri .prj); matched on the name with
#: underscores turned to spaces; order matters, the bare name last
_NAD83_DATUM_NAMES = (
    (re.compile(r"High Accuracy Reference Network ?-? ?Corrected|HARN ?-? ?Corrected", re.I),
     "NAD83(HARN Corrected)"),
    (re.compile(r"High ?Accuracy ?Reference ?Network|\bHARN\b", re.I), "NAD83(HARN)"),
    (re.compile(r"Continuously Operating Reference Station 1996|\bCORS96\b", re.I), "NAD83(CORS96)"),
    (re.compile(r"Federal Base Network|\bFBN\b", re.I), "NAD83(FBN)"),
    (re.compile(r"National Spatial Reference System 2007|NSRS ?2007", re.I), "NAD83(NSRS2007)"),
    (re.compile(r"National Spatial Reference System 2011|NSRS ?2011|NAD ?(19)?83 ?\(?2011\)?", re.I),
     "NAD83(2011)"),
    (re.compile(r"National Spatial Reference System PA11|\bPA11\b", re.I), "NAD83(PA11)"),
    (re.compile(r"National Spatial Reference System MA11|\bMA11\b", re.I), "NAD83(MA11)"),
    (re.compile(r"\bMARP00\b", re.I), "NAD83(MARP00)"),
    (re.compile(r"\bPACP00\b", re.I), "NAD83(PACP00)"),
    (re.compile(r"\bCSRS96\b", re.I), "NAD83(CSRS96)"),
    (re.compile(r"CSRS\)? ?(version |v)(?P<v>[2-8])\b", re.I), "NAD83(CSRS)v{v}"),
    # the base CSRS token only when no version follows: an unknown version
    # (v9, "version 9") must raise, not collapse to the base
    (re.compile(r"(Canadian Spatial Reference System|\bCSRS\b)(?!.*(version|v) ?\d)", re.I),
     "NAD83(CSRS)"),
    # the bare datum, including PROJ's own aliases for it, NAD83(1986) and NAD83(Original)
    (re.compile(r"^(D )?(North ?American ?Datum ?(of ?)?1983|NAD ?(19)?83) ?(\(?(1986|Original)\)?)?$",
                re.I), "NAD83(1986)"),
)
#: any NAD83-family spelling, EPSG or Esri ("NAD_1983", "D_NAD_1983_...")
_NAD83_FAMILY = re.compile(r"NAD ?(19)?83|North ?American ?Datum ?(of ?)?1983", re.I)
#: county-adjusted HARN systems (Minnesota, Wisconsin) sit on a raised
#: ellipsoid: HARN in name, not in geometry
_NAD83_COUNTY_ADJ = re.compile(r"HARN ?Adj|\bAdj ?(MN|WI)\b", re.I)
_GRS80_A = 6378137.0
NAD83_REALIZATIONS = tuple(dict.fromkeys(_NAD83_DATUM_CODES.values()))


@dataclass(frozen=True)
class NAD83Realization:
    """What a CRS declares about its NAD83 realization (:func:`nad83_realization`).

    ``realization`` is one of :data:`NAD83_REALIZATIONS`, the fixed vocabulary
    downstream tables freeze on. ``bare`` is True for the ``NAD83(1986)`` token:
    EPSG:6269 formally names the 1986 adjustment, but in practice a bare
    "NAD83" label means the realization was not stated, and the 0.2 to
    0.45 m question between it and NAD83(2011) is open until measured.
    ``matched_by`` is ``'datum_code'`` when the CRS carried an EPSG datum id,
    else ``'datum_name'`` (a WKT rebuilt by PROJ, a compound member or a 3D
    cast loses the id; the token is the same, ``datum_code`` is then None).
    """
    realization: str
    datum_name: str
    datum_code: int | None
    matched_by: str

    @property
    def bare(self) -> bool:
        return self.realization == "NAD83(1986)"


def _datum_code(datum) -> int | None:
    ident = datum.to_json_dict().get("id") or {}
    if ident.get("authority") == "EPSG" and ident.get("code") is not None:
        return int(ident["code"])
    return None


def nad83_realization(crs_like) -> NAD83Realization | None:
    """The NAD83 realization a CRS declares, or None for a non-NAD83 datum.

    Accepts anything :func:`pyproj.CRS.from_user_input` does (EPSG code as
    int or string, WKT of any flavor, a CRS) plus a bare numeric string or an
    integral float such as a WESM ``horiz_crs`` value; an integer that is not
    an EPSG CRS code is tried as ``ESRI:<code>`` (WESM carries 102247).
    Compound CRSs classify their horizontal member. Returns None for WGS 84,
    ITRF, NAD27, ETRS89 and every other family.

    Raises ``ValueError``, never guessing, when the input is NAD83-family but
    cannot be placed: an EPSG datum code not in the table (add it to
    ``groundcontrol.crs._NAD83_DATUM_CODES``), an Esri-only name no table
    covers, a county-adjusted HARN system on a raised ellipsoid, or an
    ellipsoid-only definition that names no datum (a PROJ string with
    ``+ellps=GRS80`` and no ``+datum``; PROJ strings can carry only the bare
    ``+datum=NAD83``, so every other realization is lost in that encoding).
    """
    if isinstance(crs_like, float) and float(crs_like).is_integer():
        crs_like = int(crs_like)
    if isinstance(crs_like, (int, np.integer)) or (isinstance(crs_like, str) and crs_like.strip().isdigit()):
        code = int(crs_like)
        try:
            crs = pyproj.CRS.from_epsg(code)
        except pyproj.exceptions.CRSError:
            crs = pyproj.CRS.from_user_input(f"ESRI:{code}")
    else:
        crs = pyproj.CRS.from_user_input(crs_like)
    # the datum of the horizontal member as the CRS carries it (ids intact);
    # horizontal_2d rebuilds the CRS and can drop the authority ids
    member = pyproj.CRS(crs.sub_crs_list[0]) if crs.is_compound else crs
    datum = member.datum if member.datum is not None else horizontal_2d(crs).datum
    if datum is None:
        return None
    raw_name = datum.name or ""
    name = raw_name.replace("_", " ")
    code = _datum_code(datum)
    if code in _NAD83_DATUM_CODES:
        return NAD83Realization(_NAD83_DATUM_CODES[code], raw_name, code, "datum_code")
    if not _NAD83_FAMILY.search(name):
        if name.lower().startswith("unknown based on"):
            raise ValueError(
                f"{raw_name!r} names an ellipsoid, not a datum: this CRS cannot declare a "
                "realization (a PROJ string carries at most '+datum=NAD83')")
        return None
    # NAD83-family, no table hit
    if code is not None:
        raise ValueError(
            f"NAD83-family datum {raw_name!r} (EPSG datum code {code}) is not in the realization "
            "table; add it to groundcontrol.crs._NAD83_DATUM_CODES")
    ell = horizontal_2d(crs).ellipsoid
    if _NAD83_COUNTY_ADJ.search(name) or (ell is not None and abs(ell.semi_major_metre - _GRS80_A) > 1e-3):
        raise ValueError(
            f"{raw_name!r} is a county-adjusted NAD83 system on a modified ellipsoid "
            f"(a={ell.semi_major_metre if ell else 'unknown'} m); it is not a plain NAD83 "
            "realization. Transform it with its own definition first.")
    for rx, token in _NAD83_DATUM_NAMES:
        m = rx.search(name)
        if m:
            return NAD83Realization(token.format(**m.groupdict()), raw_name, None, "datum_name")
    raise ValueError(
        f"NAD83-family datum {raw_name!r} matches no known realization; add it to "
        "groundcontrol.crs._NAD83_DATUM_CODES with its EPSG code")


#: the 2D geographic CRS (EPSG) of each realization token, the pair
#: :func:`realization_shift` transforms between
NAD83_GEOGRAPHIC_CRS = {
    "NAD83(1986)": 4269, "NAD83(HARN)": 4152, "NAD83(HARN Corrected)": 8545,
    "NAD83(CORS96)": 6783, "NAD83(FBN)": 8860, "NAD83(NSRS2007)": 4759, "NAD83(2011)": 6318,
    "NAD83(PA11)": 6322, "NAD83(MA11)": 6324, "NAD83(MARP00)": 9072, "NAD83(PACP00)": 9075,
    "NAD83(CSRS)": 4617, "NAD83(CSRS96)": 8232, "NAD83(CSRS)v2": 8237, "NAD83(CSRS)v3": 8240,
    "NAD83(CSRS)v4": 8246, "NAD83(CSRS)v5": 8249, "NAD83(CSRS)v6": 8252, "NAD83(CSRS)v7": 8255,
    "NAD83(CSRS)v8": 10414,
}


@dataclass(frozen=True)
class RealizationShift:
    """Result of :func:`realization_shift`: where the same point lands in the
    target realization, minus where it sits in the source, in local meters."""
    dE: np.ndarray
    dN: np.ndarray
    source: str
    target: str
    route: str
    definition: str
    accuracy: float | None

    @property
    def magnitude(self) -> np.ndarray:
        return np.hypot(self.dE, self.dN)


def _realization_token(x) -> str:
    if isinstance(x, str) and x in NAD83_GEOGRAPHIC_CRS:
        return x
    r = nad83_realization(x)
    if r is None:
        raise ValueError(f"{x!r} is not a NAD83 realization (nad83_realization returned None)")
    return r.realization


def _grid_transformer_or_raise(src, dst, aoi_bounds_4326=None) -> pyproj.Transformer:
    """The BEST available operation when every datum-changing leg of it is a
    published grid, else NoTransformPathError.

    A lower-accuracy fallback would be a different number. A leg that is
    not a grid (an EPSG null transform, a Helmert through WGS 84 or a
    time-dependent Helmert through ITRF) is not a realization shift: it
    returns an exact zero, a hub artifact of about 1 m, or a number at an
    unstated epoch. PROJ elides a null leg from the pipeline string of a
    concatenated operation, so the check reads the sub-operations
    (``Transformer.operations``), not the string: every ``Transformation``
    must carry a grid; ``Conversion`` legs (axis order, geographic to
    geocentric) are exempt. EPSG's stated 0 m identities between NAD83(CSRS)
    versions and NAD83(2011) are statements, not grids, and are refused the
    same way; a consumer that trusts them treats the tokens as one
    realization explicitly."""
    aoi = pyproj.aoi.AreaOfInterest(*aoi_bounds_4326) if aoi_bounds_4326 is not None else None
    tg = TransformerGroup(src, dst, area_of_interest=aoi, allow_ballpark=False, always_xy=True)
    missing = sorted({g.short_name for op in tg.unavailable_operations
                      for g in op.grids if not g.available})
    diag = {"source_crs": src, "target_crs": dst, "aoi_bounds_4326": aoi_bounds_4326,
            "missing_grids": missing}
    if not tg.transformers or not tg.best_available:
        why = "no operation" if not tg.transformers else "the best operation is unavailable"
        raise NoTransformPathError(
            f"realization_shift {src!r} -> {dst!r}: {why} (allow_ballpark=False; missing grids: "
            f"{missing}). Remedies: TransformerGroup(...).download_grids(), `pyproj sync`, or "
            "PROJ_NETWORK=ON. No lower-accuracy fallback is used.", diag)
    t = tg.transformers[0]
    legs = [(op.name, op.method_name, [g.short_name for g in op.grids], op.accuracy)
            for op in (t.operations or []) if op.type_name != "Conversion"]
    gridless = [leg for leg in legs if not leg[2]]
    if not legs or gridless:
        raise NoTransformPathError(
            f"realization_shift {src!r} -> {dst!r}: PROJ's best operation {t.description!r} is "
            f"not a grid-based datum shift: leg(s) without a grid {gridless or legs}. A null "
            "transform, a Helmert through WGS 84 or ITRF, or an EPSG 0 m identity is not a "
            "realization shift, and EPSG publishes no grid for this pair. Nothing is returned.",
            {**diag, "route": t.description, "definition": t.definition, "legs": legs})
    return t


def realization_shift(lon, lat, from_realization, to="NAD83(2011)",
                      aoi_bounds_4326=None) -> RealizationShift:
    """Predicted horizontal shift between two NAD83 realizations at points.

    ``dE``/``dN`` are the target-realization position of each point minus
    its source-realization position, in meters east and north on the GRS 80
    ellipsoid (:class:`pyproj.Geod` inverse), so the shift a wrong or true
    declaration implies. ``from_realization`` and ``to`` are realization
    tokens (:data:`NAD83_REALIZATIONS`) or anything :func:`nad83_realization`
    classifies (a CRS, an EPSG code, a WESM ``horiz_crs`` value).

    The route is PROJ's best available operation for the pair and must be a
    grid-based datum shift (NADCON5 over CONUS, Alaska, Hawaii, Puerto Rico
    and Guam; NTv2 or deformation grids in Canada), recorded in ``route``,
    ``definition`` and ``accuracy`` (PROJ's root-sum-square of the steps'
    stated accuracies). No fallback and no substitute: a missing grid, a
    pair EPSG defines no operation for (NAD83(CORS96) to NAD83(2011)), and a
    pair whose best route is a null operation or a Helmert through WGS 84
    or ITRF (NAD83(CSRS) to NAD83(2011), NAD83(PA11) to NAD83(2011)) all
    raise :class:`NoTransformPathError`; a Helmert would return a hub
    artifact of about 1 m or an epoch-dependent number at an unstated
    epoch, and a null operation an exact zero. The check reads every leg
    of a concatenated operation, since PROJ drops a null leg from the
    pipeline string (NAD83(CSRS) to NAD83(FBN) is such a chain). EPSG's
    stated 0 m identities between NAD83(CSRS) versions 6 to 8 and
    NAD83(2011) are refused too: they are statements, not grids. The same
    realization on both sides is an identity with zero shift.

    Points outside the chosen grid raise :class:`NoTransformPathError`
    naming their indices; PROJ sorts grids by area, so a CONUS grid is
    chosen by default and Alaska, Hawaii or Puerto Rico points need
    ``aoi_bounds_4326`` over their region to select that grid. Non-finite
    coordinates raise ``ValueError`` (a masked array's masked points count
    as non-finite).

    Magnitudes vary by place, more than summary figures suggest. Over the
    CONUS NADCON5 extent on a one-degree grid, bare NAD83 to NAD83(2011) has
    5th, 50th and 95th percentiles of about 0.08, 0.29 and 0.74 m. The
    maxima depend on the sampling: at quarter-degree sampling an interior
    Indiana cell exceeds 2.5 m, entirely from the NAD83 to HARN leg; HARN
    to NAD83(2011) reaches about 1 m on the northern California coast and
    NSRS2007 to NAD83(2011) about 0.3 m in South Carolina (PROJ 9.8.1). At
    single places: HARN to NAD83(2011) is 2 cm in Kansas, 7 cm at Las Vegas
    and 15 cm at Seattle; NSRS2007 to NAD83(2011) is 1 cm at Las Vegas and
    6 cm at Seattle.

    Two things a grid route cannot say for itself, so the call warns. A
    CONUS grid's EPSG area of use is a bounding box that spills into
    southern Canada, and the NADCON5 rasters are padded there, so a point
    in Vancouver or Toronto gets an extrapolated or zero value through a
    US-only grid; use the NAD83(CSRS) tokens for Canadian data. The HARN to
    FBN grid is exactly zero over 80 percent of its cells, NGS's statement
    that no FBN readjustment was done there, so an exact zero from a grid
    route is a statement, not a measurement. Any zero result (under one
    micrometer) from a non-identity route is logged at WARNING with the
    point indices.
    """
    lon = np.asarray(np.ma.filled(np.ma.asarray(lon, dtype=float), np.nan))
    lat = np.asarray(np.ma.filled(np.ma.asarray(lat, dtype=float), np.nan))
    if lon.shape != lat.shape:
        raise ValueError(f"lon and lat shapes differ: {lon.shape} vs {lat.shape}")
    finite = np.isfinite(lon) & np.isfinite(lat)
    if not finite.all():
        raise ValueError(f"non-finite coordinates at flat indices "
                         f"{np.flatnonzero(~finite.ravel())[:10].tolist()}; nothing is guessed")
    if (np.abs(lat) > 90).any() or (np.abs(lon) > 360).any():
        raise ValueError("lon/lat out of range (degrees expected)")
    src_tok, dst_tok = _realization_token(from_realization), _realization_token(to)
    if src_tok == dst_tok:
        z = np.zeros(lon.shape)
        return RealizationShift(z, z.copy(), src_tok, dst_tok, "identity (same realization)",
                                "", 0.0)
    src, dst = f"EPSG:{NAD83_GEOGRAPHIC_CRS[src_tok]}", f"EPSG:{NAD83_GEOGRAPHIC_CRS[dst_tok]}"
    t = _grid_transformer_or_raise(src, dst, aoi_bounds_4326)
    lon2, lat2 = t.transform(lon, lat, errcheck=False)
    lon2, lat2 = np.asarray(lon2, dtype=float), np.asarray(lat2, dtype=float)
    out = ~(np.isfinite(lon2) & np.isfinite(lat2))
    if out.any():
        idx = np.flatnonzero(out.ravel())
        raise NoTransformPathError(
            f"realization_shift {src_tok} -> {dst_tok}: {idx.size} of {out.size} point(s) fall "
            f"outside the grid of {t.description!r} (flat indices {idx[:10].tolist()}). PROJ sorts "
            "grids by area, so a CONUS grid is chosen by default; for Alaska, Hawaii, Puerto "
            "Rico or Guam pass aoi_bounds_4326 over that region to select its grid.",
            {"source_crs": src, "target_crs": dst, "route": t.description,
             "outside_indices": idx.tolist()})
    az, _, dist = pyproj.Geod(ellps="GRS80").inv(lon, lat, lon2, lat2)
    az = np.radians(np.asarray(az, dtype=float))
    dist = np.asarray(dist, dtype=float)
    zero = np.flatnonzero(dist.ravel() < 1e-6)       # grid zeros interpolate to < 1 um
    if zero.size:
        logger.warning(
            "realization_shift %s -> %s: zero shift at %d of %d point(s) (flat indices %s) "
            "through %r: the grid states no shift there (no readjustment, or raster padding "
            "outside the grid's region, e.g. CONUS grids over Canada); not a measurement",
            src_tok, dst_tok, zero.size, dist.size, zero[:10].tolist(), t.description)
    return RealizationShift(np.asarray(dist * np.sin(az)), np.asarray(dist * np.cos(az)),
                            src_tok, dst_tok, t.description, t.definition, t.accuracy)


# ---------------------------------------------------------------------------
# Frame comparison — the one place two CRSs are judged "the same frame"
# ---------------------------------------------------------------------------
# Consumers (the sampler here, geocalval's lattice gate, application guards)
# used to each carry their own equality rule, horizontal-only and blind to the
# vertical datum, the coordinate epoch, and the WGS 84 ensemble (2026-10-27
# cross-repo audit: a NAVD88 raster against ellipsoidal points passed every
# check, and a datum-label difference became a 1.36 m "co-registration offset").

def horizontal_2d(crs_like) -> pyproj.CRS:
    """Horizontal 2D component of a CRS (compound -> horizontal member; 3D -> 2D)."""
    crs = pyproj.CRS.from_user_input(crs_like)
    if crs.is_compound:
        crs = pyproj.CRS(crs.sub_crs_list[0])
    return crs.to_2d()


def grid_signature(crs_like):
    """The map GRID a CRS describes, datum-blind: projection method +
    parameters for a projected CRS, a marker for a plain geographic
    graticule. Two CRSs with equal signatures address the same pixels —
    the reinterpretation test behind the sampler's ``declared_crs``."""
    h = horizontal_2d(crs_like)
    # prime meridian and axis units are part of the GRID, not the datum:
    # EPSG:4326 vs EPSG:4807 (Paris PM, grads) or a metre vs US-foot
    # variant of one projection address different pixels and must never
    # compare equal (audit: the declared_crs escape accepted a 2.337 deg
    # PM shift, ~170 km)
    pm = round(h.prime_meridian.longitude, 9) if h.prime_meridian else 0.0
    units = tuple(round(a.unit_conversion_factor, 12) for a in h.axis_info)
    if h.is_projected and h.coordinate_operation is not None:
        co = h.coordinate_operation
        return (co.method_name,
                tuple(sorted((p.name, round(p.value, 9))
                             for p in co.params
                             if isinstance(p.value, (int, float)))),
                pm, units)
    if h.is_geographic:
        return ("geographic", pm, units)
    return ("other", h.to_wkt())


#: what a CRS says about its heights
VERTICAL_KINDS = ("ellipsoidal", "gravity", "depth", "undeclared")


def vertical_kind(crs_like) -> str:
    """What the CRS declares about heights: ``'ellipsoidal'`` (a 3D geodetic
    or projected CRS, or a compound whose vertical member is an ellipsoidal
    height), ``'gravity'`` (a compound with a gravity-related vertical: NAVD88,
    EGM2008, any national geoid, registered or not), ``'depth'`` (axis down —
    refused downstream, which assumes height-up), or ``'undeclared'`` (a 2D CRS:
    the common case for DEM headers, whose heights are ellipsoidal or
    orthometric by convention only). The discrimination is the cli's
    ``_compound_vertical`` recipe (verified over every EPSG vertical and
    compound): a 'Gravity-related height' axis is authoritative; else the stem
    'ellipsoid' anywhere in the vertical CRS or axis names marks it
    ellipsoidal (GDAL's WKT1 round-trip renames the axis to 'Up', so the name
    carries the test too); a vertical with neither marker is gravity-related
    by the WKT spec's own definition."""
    crs = pyproj.CRS.from_user_input(crs_like)
    if crs.is_compound:                              # first: pyproj's is_vertical is True for
        vert = next((c for c in crs.sub_crs_list if c.is_vertical), None)   # a compound too
    elif crs.is_vertical:
        vert = crs                                   # a standalone vertical CRS IS the member
    else:
        vert = None
    if vert is None:
        # no vertical member: only an actual height axis declares anything. Three axes
        # alone do not (geocentric XYZ, horizontal + time) -- assess.has_vertical_axis's rule
        dirs = {(a.direction or "").lower() for a in crs.axis_info}
        if "up" in dirs:
            return "ellipsoidal"
        if "down" in dirs:
            return "depth"
        return "undeclared"
    axes = " ".join(a.name or "" for a in vert.axis_info).lower()
    if (any((a.direction or "").lower() == "down" for a in vert.axis_info)
            or "depth" in axes or "depth" in (vert.name or "").lower()):
        return "depth"          # the name stem too: old GDAL headers lose the direction
    if "gravity" in axes:
        return "gravity"
    if "ellipsoid" in axes or "ellipsoid" in (vert.name or "").lower():
        return "ellipsoidal"
    return "gravity"


def _vertical_member(crs: pyproj.CRS):
    """The vertical CRS a compound carries, or the CRS itself when it is a bare
    vertical CRS (the same rule :func:`vertical_kind` classifies by); None otherwise."""
    if crs.is_compound:
        return next((c for c in crs.sub_crs_list if c.is_vertical), None)
    return crs if crs.is_vertical else None


def _height_unit(crs: pyproj.CRS):
    """Meters per unit of the up axis (None when there is no up axis)."""
    for c in ([crs] + list(crs.sub_crs_list) if crs.is_compound else [crs]):
        for a in c.axis_info:
            if (a.direction or "").lower() == "up":
                return round(a.unit_conversion_factor, 12)
    return None


def _horizontal_epsg(crs: pyproj.CRS):
    """EPSG code of the 2D horizontal frame, or None (PROJ strings and unregistered
    frames stay None: a lossy encoding is not an identification)."""
    h = pyproj.CRS(crs.sub_crs_list[0]) if crs.is_compound else crs
    return h.to_epsg() if len(h.axis_info) == 2 else h.to_2d().to_epsg()


def _is_wgs84_ensemble(crs) -> bool:
    from groundcontrol.geodesy import is_wgs84_ensemble  # local: geodesy imports nothing here
    return is_wgs84_ensemble(crs)


@dataclass
class FrameComparison:
    """Result of :func:`compare_frames`; ``problems`` lists what differs."""
    a: str
    b: str
    horizontal_equal: bool
    same_grid: bool
    datum_a: str
    datum_b: str
    ensemble_vs_realization: bool
    vertical_a: str
    vertical_b: str
    vertical_conflict: bool
    epoch_a: float | None = None
    epoch_b: float | None = None
    epoch_equal: bool | None = None
    problems: list[str] = field(default_factory=list)
    #: whether each side's datum is a dynamic frame (None: no datum)
    dynamic_a: bool | None = None
    dynamic_b: bool | None = None

    def describe(self) -> str:
        bits = []
        if "horizontal" in self.problems:
            bits.append(f"horizontal frames differ ({self.datum_a!r} vs {self.datum_b!r}"
                        + (", same grid" if self.same_grid else ", different grids") + ")")
        if self.ensemble_vs_realization:
            bits.append("one side is the WGS 84 ensemble (~2 m ambiguity) and the other a "
                        "specific realization: PROJ would pick a null operation")
        if "vertical" in self.problems:
            bits.append(f"vertical datums conflict ({self.vertical_a} vs {self.vertical_b})")
        if "epoch" in self.problems:
            bits.append(f"coordinate epochs differ ({self.epoch_a} vs {self.epoch_b})")
        return "; ".join(bits) or "same frame"


def compare_frames(a, b, *, epoch_a=None, epoch_b=None) -> FrameComparison:
    """Compare two CRSs (plus optional coordinate epochs) as reference frames.

    Reports, without raising: whether the horizontal 2D frames are equal
    (``pyproj`` equality on the horizontal member), whether they address the
    same map grid regardless of datum (:func:`grid_signature`), whether exactly
    one side is the WGS 84 ensemble against a specific realization (the case
    PROJ resolves with a 2 m-accuracy null operation), what each side declares
    about heights (:func:`vertical_kind`) and whether those conflict (both
    declared and different; an ``'undeclared'`` side never conflicts — a 2D
    DEM header cannot be checked, only trusted), and whether the epochs differ
    (``epoch_equal`` is None when either epoch is None). ``problems`` holds the
    keys ``'horizontal'``, ``'vertical'``, ``'epoch'`` that differ.
    ``dynamic_a``/``dynamic_b`` say whether each side is a dynamic frame, so a
    consumer can record "dynamic frame, epoch undeclared" when an epoch is None.

    Either side may be a :class:`DatasetFrame` (from :func:`dataset_frame`);
    its CRS is used and its epoch supplies ``epoch_a``/``epoch_b`` unless the
    caller passes one explicitly. A record with no CRS raises.
    """
    a, epoch_a = _frame_input(a, epoch_a, "a")
    b, epoch_b = _frame_input(b, epoch_b, "b")
    ca, cb = pyproj.CRS.from_user_input(a), pyproj.CRS.from_user_input(b)
    ha, hb = horizontal_2d(ca), horizontal_2d(cb)
    da = (ha.datum.name if ha.datum is not None else "") or ""
    db = (hb.datum.name if hb.datum is not None else "") or ""
    # pyproj equality is encoding-sensitive for geographic CRSs (a WKT1_ESRI .prj of
    # EPSG:6318 is not .equals EPSG:6318); an authority match of the horizontal member is
    # the same frame. Identified BEFORE the 2D cast: to_2d() of an unregistered-encoding
    # CRS returns it unidentified (to_epsg None) even when it is already 2D.
    horizontal_equal = ha.equals(hb) or (_horizontal_epsg(ca) is not None
                                         and _horizontal_epsg(ca) == _horizontal_epsg(cb))
    ens_a, ens_b = _is_wgs84_ensemble(ha), _is_wgs84_ensemble(hb)
    ensemble_vs_realization = (ens_a != ens_b) and not horizontal_equal
    va, vb = vertical_kind(ca), vertical_kind(cb)
    if va == "undeclared" or vb == "undeclared":
        vertical_conflict = False
    elif va != vb:
        vertical_conflict = True
    elif va in ("gravity", "depth"):
        # compound member or a standalone vertical CRS alike (PR #35 review, pass 3)
        sa, sb = _vertical_member(ca), _vertical_member(cb)
        vertical_conflict = not sa.equals(sb)      # NAVD88 vs NGVD29; MSL depth vs LAT depth
    elif va == "ellipsoidal":
        # same kind, but a height axis in feet against one in meters is still a conflict
        vertical_conflict = _height_unit(ca) != _height_unit(cb)
    else:
        vertical_conflict = False
    def _known(e):
        return e is not None and np.isfinite(float(e))
    epoch_equal = None
    if _known(epoch_a) and _known(epoch_b):
        epoch_equal = bool(abs(float(epoch_a) - float(epoch_b)) < 1e-6)
    problems = []
    if not horizontal_equal:
        problems.append("horizontal")
    if vertical_conflict:
        problems.append("vertical")
    if epoch_equal is False:
        problems.append("epoch")
    return FrameComparison(ca.name, cb.name, horizontal_equal, grid_signature(ca) == grid_signature(cb),
                           da, db, ensemble_vs_realization, va, vb, vertical_conflict,
                           float(epoch_a) if _known(epoch_a) else None,
                           float(epoch_b) if _known(epoch_b) else None, epoch_equal, problems,
                           _dynamic_or_none(ca), _dynamic_or_none(cb))


def _dynamic_or_none(crs) -> bool | None:
    return is_dynamic_frame(crs) if _horizontal_datum_of(crs) is not None else None


def _frame_input(x, epoch, side: str):
    """Unpack a DatasetFrame into (crs, epoch); anything else passes through."""
    if isinstance(x, DatasetFrame):
        if x.crs is None:
            raise ValueError(f"side {side}: {x.path!r} declares no CRS; nothing to compare")
        return x.crs, (x.epoch if epoch is None else epoch)
    return x, epoch


def assert_same_frame(a, b, *, epoch_a=None, epoch_b=None, allow=(),
                      what: str = "inputs") -> FrameComparison:
    """Refuse two inputs that are not the same frame, loudly.

    Every problem :func:`compare_frames` reports raises ``ValueError`` unless
    its key is in ``allow`` (``'horizontal'``, ``'vertical'``, ``'epoch'``), in
    which case it is logged at WARNING and the comparison is returned for the
    caller to record. There is no blanket escape: a caller that accepts a
    datum difference says so by name, and its record says so too.
    """
    cmp = compare_frames(a, b, epoch_a=epoch_a, epoch_b=epoch_b)
    allowed = set(allow)
    bad = [k for k in cmp.problems if k not in allowed]
    if bad:
        raise ValueError(f"{what} are not the same frame: {cmp.describe()} "
                         f"(a={cmp.a!r}, b={cmp.b!r}). Transform one side first, or pass "
                         f"allow={sorted(bad)!r} to accept it on the record.")
    if cmp.problems:
        logger.warning("%s accepted with allow=%s: %s", what, sorted(cmp.problems), cmp.describe())
    return cmp


#: how :func:`dataset_frame` learned the coordinate epoch of a dataset
EPOCH_SOURCES = ("gdal", "gdalinfo", "undeclared", "unreadable")
#: where the CRS came from: the dataset itself; only its GDAL PAM ``.aux.xml``
#: sidecar (a copy without the sidecar has NO CRS); or a sidecar that
#: overrides a DIFFERENT CRS held in the dataset (a copy without the sidecar
#: carries the wrong CRS, and nothing fails loud downstream)
CRS_SOURCES = ("dataset", "pam", "pam-override")


@dataclass(frozen=True)
class DatasetFrame:
    """What a raster dataset declares about its frame: the CRS and the GDAL
    coordinate epoch (RFC 81; GeoTIFF ``CoordinateEpochGeoKey``).

    ``crs_source`` says where the CRS came from: ``'dataset'``, ``'pam'``
    (only in the ``.aux.xml`` sidecar) or ``'pam-override'`` (the sidecar
    replaces a different CRS held in the dataset; GDAL reads PAM first).
    Both PAM values mean the file is not safe to copy without its sidecar.
    ``'pam'`` is the normal state of a 3D projected product with ellipsoidal
    heights, not a sign of editing: GeoTIFF keys cannot carry that CRS, so
    GDAL writes the whole CRS in the sidecar and no CRS in the file (the
    file alone reads as having none); 2D and compound CRSs stay in the file.
    What rasterio cannot see is not reported: a caller's own GDAL
    configuration that hides sidecars (``GDAL_PAM_ENABLED=NO``,
    ``GDAL_DISABLE_READDIR_ON_OPEN=EMPTY_DIR``) makes a sidecar-only file
    read as no CRS. ``epoch_source`` says how the epoch was read, and the
    last two values
    are NOT the same thing: ``'undeclared'`` means a reader opened the file
    and it carries no epoch; ``'unreadable'`` means no reader was available
    (neither the GDAL Python bindings nor the ``gdalinfo`` executable), so
    the file was not checked. A consumer that treats an unknown epoch as
    "none declared" must look at this field, not at ``epoch`` alone;
    :func:`compare_frames` does not flag a None epoch on either side.
    """
    crs: pyproj.CRS | None
    epoch: float | None
    epoch_source: str
    path: str
    crs_source: str | None = None

    @property
    def epoch_checked(self) -> bool:
        """True when a reader looked at the file (``epoch`` is then authoritative)."""
        return self.epoch_source != "unreadable"

    @property
    def dynamic(self) -> bool | None:
        """True when the datum is a dynamic frame (an epoch is then required to
        place the coordinates); None when the dataset has no CRS or no datum."""
        if self.crs is None or _horizontal_datum_of(self.crs) is None:
            return None
        return is_dynamic_frame(self.crs)

    @property
    def horizontal_datum(self) -> str | None:
        """Name of the horizontal datum (the realization, e.g. ``'NAD83
        (National Spatial Reference System 2011)'``), None without a CRS."""
        if self.crs is None:
            return None
        d = horizontal_2d(self.crs).datum
        return d.name if d is not None else None

    @property
    def ensemble(self) -> bool | None:
        """True when the horizontal datum is the WGS 84 ensemble (no realization)."""
        return None if self.crs is None else _is_wgs84_ensemble(horizontal_2d(self.crs))


#: first GDAL with a coordinate epoch (RFC 81); an older gdalinfo never emits the key
_EPOCH_MIN_GDAL = (3, 4)


def _declared_epoch(value) -> float | None:
    """GDAL stores "no epoch" as 0.0 (negative and NaN are coerced to 0.0 at
    stamp time); a stamped inf is declared garbage and raises."""
    if value is None:
        return None
    value = float(value)
    if not np.isfinite(value):   # GDAL stores and returns inf; that is not "no epoch"
        raise ValueError(f"dataset declares a non-finite coordinate epoch {value!r}")
    return value if value > 0 else None


def _epoch_via_gdal(path: str):
    """(epoch or None, 'gdal') through the GDAL Python bindings; None when absent."""
    try:
        from osgeo import gdal
    except ImportError:
        return None
    if tuple(int(v) for v in gdal.__version__.split(".")[:2]) < _EPOCH_MIN_GDAL:
        logger.info("GDAL bindings %s predate coordinate-epoch support (needs >= 3.4)",
                    gdal.__version__)
        return None
    try:
        mgr = gdal.ExceptionMgr(useExceptions=True)  # GDAL >= 3.7: scoped, no global state
    except AttributeError:
        import contextlib
        mgr = contextlib.nullcontext()
    # the caller's effective GDAL configuration (a rasterio.Env that hides
    # sidecars) applies to this open too, whether or not the bindings share
    # rasterio's config scope
    cfg = dict(_effective_gdal_config(("GDAL_PAM_ENABLED", "GDAL_DISABLE_READDIR_ON_OPEN")))
    with mgr, _gdal_config(gdal, cfg):
        ds = gdal.OpenEx(path, gdal.OF_RASTER | gdal.OF_READONLY)
        if ds is None:
            raise OSError(f"GDAL could not open {path!r}")
        srs = ds.GetSpatialRef()
        epoch = srs.GetCoordinateEpoch() if srs is not None else 0.0
    return _declared_epoch(epoch), "gdal"


def _gdal_config(gdal, options: dict):
    """Scoped GDAL config options for the bindings: ``gdal.config_options``
    where it exists, else set and restore by hand."""
    import contextlib
    if not options:
        return contextlib.nullcontext()
    if hasattr(gdal, "config_options"):
        return gdal.config_options({k: str(v) for k, v in options.items()})

    # thread-local accessors (GDAL >= 2.x) so an overlapping call on another
    # thread never sees, or clobbers, this call's settings
    get = getattr(gdal, "GetThreadLocalConfigOption", gdal.GetConfigOption)
    set_ = getattr(gdal, "SetThreadLocalConfigOption", gdal.SetConfigOption)

    @contextlib.contextmanager
    def _manual():
        previous = {k: get(k) for k in options}
        try:
            for k, v in options.items():
                set_(k, str(v))
            yield
        finally:
            for k, v in previous.items():
                set_(k, v)
    return _manual()


def _gdalinfo_version(exe: str):
    """(major, minor) of the gdalinfo executable, or None when unparseable."""
    import subprocess
    try:
        out = subprocess.run([exe, "--version"], capture_output=True, text=True)
    except OSError:              # found on PATH but not executable here
        return None
    m = re.search(r"GDAL (\d+)\.(\d+)", out.stdout or "")
    return (int(m.group(1)), int(m.group(2))) if (out.returncode == 0 and m) else None


def _epoch_via_gdalinfo(path: str):
    """(epoch or None, 'gdalinfo') through the ``gdalinfo -json`` executable.

    None (not a reader) when the executable is absent, older than GDAL 3.4
    (it would silently omit the key) or of unknown version.
    """
    import json
    import shutil
    import subprocess
    exe = shutil.which("gdalinfo")
    if exe is None:
        return None
    version = _gdalinfo_version(exe)
    if version is None or version < _EPOCH_MIN_GDAL:
        logger.info("gdalinfo at %s is %s: no coordinate-epoch support (needs GDAL >= 3.4)",
                    exe, "of unknown version" if version is None else "GDAL %d.%d" % version)
        return None
    # the caller's in-process GDAL configuration (a rasterio.Env that hides
    # sidecars) must reach the subprocess, or the epoch could come from a PAM
    # sidecar the CRS read ignored
    args = [exe, "-json"]
    for key, val in _effective_gdal_config(("GDAL_PAM_ENABLED", "GDAL_DISABLE_READDIR_ON_OPEN")):
        args += ["--config", key, str(val)]
    out = subprocess.run(args + [path], capture_output=True, text=True)
    if out.returncode != 0:
        raise OSError(f"gdalinfo failed on {path!r}: {out.stderr.strip()}")
    return _declared_epoch(json.loads(out.stdout).get("coordinateEpoch")), "gdalinfo"


def _effective_gdal_config(keys):
    """(key, value) for the named GDAL config options the caller has set
    through rasterio's environment or the process environment."""
    import os
    import rasterio.env
    try:
        env = rasterio.env.getenv()
    except Exception:          # no rasterio Env active
        env = {}
    for key in keys:
        val = env.get(key, os.environ.get(key))
        if val is not None:
            yield key, val


def dataset_frame(path) -> DatasetFrame:
    """The CRS and coordinate epoch a raster dataset declares.

    The CRS comes from rasterio (None when the file has none). The epoch is
    not exposed by rasterio at all (verified through 1.5.1), so it is read
    through the GDAL Python bindings when importable, else through the
    ``gdalinfo`` executable (GDAL >= 3.4) when on PATH; with neither,
    ``epoch`` is None and ``epoch_source`` is ``'unreadable'`` (the file was
    not checked). GDAL stores "no epoch" as 0.0; that reads back as None
    with ``'undeclared'``. A file that cannot be opened raises, by rasterio
    or by the epoch reader (a dataset only rasterio's own GDAL build can
    open, or an in-process ``/vsimem/`` path under the ``gdalinfo`` route,
    fails there); nothing is guessed. Point files are not covered:
    groundcontrol's control contract carries ``coord_epoch`` and
    ``ref_frame`` per row.

    :func:`compare_frames` compares two KNOWN epochs only: a None on either
    side is no ``'epoch'`` problem. A consumer that must not pass an
    unchecked file checks ``epoch_checked`` itself.
    """
    import os
    import rasterio
    path = str(path)
    if path.startswith("-"):
        path = os.path.abspath(path)   # gdalinfo has no '--': a dash-leading name is an option
    with rasterio.open(path) as r:
        crs = pyproj.CRS.from_wkt(r.crs.to_wkt()) if r.crs is not None else None
    crs_source = None
    if crs is not None:
        # GDAL writes a 3-D CRS given to a GeoTIFF writer into the PAM sidecar
        # only (no GeoKeys), silently, and reads PAM before the dataset's own
        # keys. Reopen with PAM off to see what the dataset itself holds.
        with rasterio.Env(GDAL_PAM_ENABLED="NO"), rasterio.open(path) as r:
            inner = pyproj.CRS.from_wkt(r.crs.to_wkt()) if r.crs is not None else None
        if inner is None:
            crs_source = "pam"
        elif inner.equals(crs):      # the whole CRS, vertical member included
            crs_source = "dataset"
        else:
            crs_source = "pam-override"
            logger.warning("%s: the PAM sidecar overrides the dataset's own CRS (%r -> %r); "
                           "a copy without the sidecar carries the wrong CRS", path,
                           inner.name, crs.name)
    elif os.path.exists(path + ".aux.xml"):
        logger.info("%s declares no CRS although a PAM sidecar exists; a GDAL "
                    "configuration that hides sidecars would read it this way", path)
    read = _epoch_via_gdal(path) or _epoch_via_gdalinfo(path)
    if read is None:
        return DatasetFrame(crs, None, "unreadable", path, crs_source)
    epoch, how = read
    return DatasetFrame(crs, epoch, how if epoch is not None else "undeclared", path, crs_source)


def land_horizontal(gdf, target: str = "EPSG:6318", datum_col: str = "horizontal_crs"):
    """Land a mixed-realization frame horizontally into one target CRS (plan B7).

    Groups rows by ``datum_col`` (per-row EPSG strings) and transforms each
    subset with its own transformer built from the **subset's** bounds (B7a).

    **Epoch handling — TODO(D6), provisional tt rule (crs_implementation §1):**
    when a subset's source CRS is a *dynamic* frame (ITRF/IGS — e.g. NGL's
    aliased ``EPSG:7912``/``EPSG:9989``), the per-row ``coord_epoch`` is
    passed as the 4th transform argument ``tt`` so time-dependent Helmerts
    (ITRF2014->NAD83(2011), EPSG:8970) are evaluated at each point's own
    coordinate epoch. An omitted ``tt`` silently evaluates at the operation's
    fixed ``t_epoch`` (2010.0) — plate-velocity x delta-t wrong (cm-dm) for
    2015-2025 coordinates (verified: ~1.8 cm/yr horizontal for CONUS). A
    dynamic-frame subset without a usable ``coord_epoch`` therefore raises —
    silently landing it at 2010.0 is exactly the failure mode this library
    exists to prevent. Static operations ignore ``tt``, so plate-fixed
    subsets keep the 2D path.

    Heights are untouched — valid for the plate-fixed sources ONLY because
    they carry *published orthometric* heights (vertical-datum quantities
    that no horizontal realization transform operates on). **Ellipsoidal
    heights are NOT invariant** — NADCON5 carries explicit eht-shift grids
    (empirically: NCAT HARN->2011 shifts eht by −0.072 m at Casa Grande) — so
    any future ellipsoidal-height path must transform h here as part of
    landing (B7b), and must never recompute H = h − N across a realization
    change. Dynamic-frame sources (NGL) carry *ellipsoidal* heights: those
    ride through as native-frame values with honest provenance labels
    (``height_datum='ellipsoidal'`` + frame code in ``vertical_crs``) until
    the full 3D landing (crs_implementation §5) lands.

    Sets a per-subset ``transform_id`` and the single target CRS on return.
    Original per-row provenance (``horizontal_crs``/``native_*``) is preserved.
    """
    import geopandas as gpd  # local import to keep crs.py light for non-geo use

    out = gdf.copy()
    if not len(out):
        return out.set_crs(target, allow_override=True)
    tgt_norm = str(target).upper().replace(" ", "")
    n_missing = int(len(out) - out.groupby(datum_col, observed=True).size().sum())  # or an index level
    if n_missing:
        # A missing value is not "already in the target": the row would keep
        # its coordinates under the target's label. Grouping on a missing key
        # also behaves differently across pandas versions.
        raise ValueError(
            f"land_horizontal: {n_missing} of {len(out)} row(s) have no "
            f"{datum_col!r} value; refusing to label them {target} with "
            "unchanged coordinates. State each row's horizontal realization, "
            "or drop the rows."
        )
    for datum, at in out.groupby(datum_col, observed=True).indices.items():
        sub, idx = out.iloc[at], np.isin(np.arange(len(out)), at)  # rows by position, not by label
        if str(datum).upper().replace(" ", "") == tgt_norm:
            out.loc[idx, "transform_id"] = f"land:identity:{target}"
            continue
        if is_dynamic_frame(target) and not is_dynamic_frame(datum):
            # sibling of the dynamic-SOURCE tt rule below (rasuwa round,
            # 2026-08-29): a plate-fixed subset entering a dynamic target
            # rides a time-dependent Helmert that an omitted tt evaluates
            # at the operation's fixed t_epoch — fabricated epoch motion.
            # Until D6 lands a target-epoch semantics for landing, refuse.
            raise ValueError(
                f"cannot land subset {datum!r} (not a dynamic frame) into the "
                f"dynamic frame {target!r}: the time-dependent leg needs a "
                "declared target epoch (D6, not yet implemented) — an omitted "
                "tt would land at the operation's t_epoch. Land this source in "
                "a plate-fixed frame, or assess it separately.")
        bounds = tuple(sub.geometry.total_bounds)  # subset AOI, in degrees (B7a)
        t = get_transformer(datum, target, aoi_bounds_4326=bounds)
        xs = sub.geometry.x.to_numpy()
        ys = sub.geometry.y.to_numpy()
        if is_dynamic_frame(datum):
            # TODO(D6): provisional — dynamic source frame -> tt = coord_epoch
            if "coord_epoch" not in sub.columns:
                raise ValueError(
                    f"dynamic-frame subset {datum!r} has no coord_epoch column; "
                    "cannot evaluate the time-dependent transform (an omitted tt "
                    "silently lands at the operation's t_epoch — see "
                    "docs/crs_implementation.md §1)"
                )
            tt = sub["coord_epoch"].to_numpy(dtype="float64")
            if np.isnan(tt).any():
                raise ValueError(
                    f"dynamic-frame subset {datum!r} has NaN coord_epoch for "
                    f"{int(np.isnan(tt).sum())}/{len(tt)} rows; refusing to land "
                    "(NaN tt propagates to NaN coordinates)"
                )
            # tt passed -> pyproj returns (x, y, tt); tt is echoed, not consumed
            x, y, _ = t.transform(xs, ys, tt=tt, errcheck=True)
            tid = f"land:{datum}->{target}|acc={t.accuracy}m|tt=coord_epoch"
        else:
            x, y = t.transform(xs, ys, errcheck=True)
            tid = f"land:{datum}->{target}|acc={t.accuracy}m"
        out.loc[idx, out.geometry.name] = gpd.points_from_xy(x, y)
        out.loc[idx, "transform_id"] = tid
        logger.info("landed %d rows %s -> %s (%s, accuracy %s m)",
                    len(sub), datum, target, t.description, t.accuracy)
    return out.set_crs(target, allow_override=True)


# ---------------------------------------------------------------------------
# Stage 2 — intra-frame epoch propagation (crs_implementation.md §1 stage 2)
# ---------------------------------------------------------------------------
# Stage 1 (transform_points / land_horizontal above) changes *frame* at each
# point's coordinate epoch — PROJ then relabels, not propagates, the output
# epoch (§1). Stage 2 here is the missing intra-frame move from each point's
# coord_epoch to a user-chosen target_epoch:
#     x += vel_enu · (target_epoch − coord_epoch)
# using per-point ENU velocities (NGL/MIDAS) where they exist, else a
# plate-motion model, else a no-op with the velocity·Δt bound surfaced (§1,
# §7.1 op_kind "velocity propagation"). It composes with stage 1 by running in
# the (geographic) dynamic source frame either before or after the frame
# transform — the coord_20 truth test asserts the two orders commute to mm
# (§8 test 2). An ITRF-at-fixed-epoch target *requires* stage 2 for every
# ITRF-native source; plate-fixed targets make it ≈ 0 by construction.

#: Coarse global upper bound on horizontal plate speed (m/yr) used only to
#: *report* the velocity·Δt uncertainty of rows left un-propagated (no
#: per-point velocity, no plate model). Owner decision (dshean 2026-07-05):
#: the bound must cover the fastest plate motion anywhere (~0.1 up to
#: ~0.16 m/yr), not a typical CONUS rate (~0.02 m/yr). This is a reporting
#: bound only — it is never applied to a coordinate. Replace with a real
#: per-row rate once a plate table is bundled.
PLATE_MOTION_RATE_BOUND = 0.16


@runtime_checkable
class PlateMotionModel(Protocol):
    """Interface for a plate-motion velocity source (the stage-2 PMM fallback).

    A model returns the per-point ENU velocity (m/yr) at a location, used to
    propagate rows that carry no per-point (MIDAS) velocity.
    :class:`EulerPoleModel` is the generic concrete implementation (caller
    supplies the pole); :class:`ITRF2020PMM` bundles the published ITRF2020
    plate poles (Altamimi et al. 2023), e.g. ``ITRF2020PMM("NOAM")``.
    """

    name: str

    def velocity_enu(self, lon, lat, h=0.0):  # -> (v_e, v_n, v_u) arrays, m/yr
        ...


def enu_to_ecef(e, n, u, lon, lat):
    """Rotate a local ENU vector to ECEF at geodetic ``(lon, lat)`` (degrees).

    Columns of the rotation are the ECEF components of the East/North/Up unit
    vectors. The inverse is :func:`ecef_to_enu`. Applying an ENU velocity as if
    it were ECEF (skipping this rotation) is the classic bug the §8-test-6
    ENU→ECEF check catches.
    """
    lam = np.radians(lon)
    phi = np.radians(lat)
    sl, cl = np.sin(lam), np.cos(lam)
    sp, cp = np.sin(phi), np.cos(phi)
    x = -sl * e - sp * cl * n + cp * cl * u
    y = cl * e - sp * sl * n + cp * sl * u
    z = cp * n + sp * u
    return x, y, z


def ecef_to_enu(x, y, z, lon, lat):
    """Rotate an ECEF vector to local ENU at geodetic ``(lon, lat)`` (degrees).

    Transpose of :func:`enu_to_ecef` (an orthonormal rotation).
    """
    lam = np.radians(lon)
    phi = np.radians(lat)
    sl, cl = np.sin(lam), np.cos(lam)
    sp, cp = np.sin(phi), np.cos(phi)
    e = -sl * x + cl * y
    n = -sp * cl * x - sp * sl * y + cp * z
    u = cp * cl * x + cp * sl * y + sp * z
    return e, n, u


def _ellipsoid_params(crs_like) -> tuple[float, float]:
    """(semi-major axis a [m], first eccentricity squared e²) for a CRS's ellipsoid."""
    ell = pyproj.CRS(crs_like).ellipsoid
    a = float(ell.semi_major_metre)
    rf = ell.inverse_flattening
    f = 0.0 if not rf else 1.0 / float(rf)
    return a, f * (2.0 - f)


def _geodetic_to_ecef(lon, lat, h, a, e2):
    """Geodetic (lon, lat deg; h m) -> ECEF (X, Y, Z m). Closed form."""
    lam = np.radians(lon)
    phi = np.radians(lat)
    sphi, cphi = np.sin(phi), np.cos(phi)
    n = a / np.sqrt(1.0 - e2 * sphi ** 2)
    x = (n + h) * cphi * np.cos(lam)
    y = (n + h) * cphi * np.sin(lam)
    z = (n * (1.0 - e2) + h) * sphi
    return x, y, z


def _apply_enu_displacement(lon, lat, h, d_e, d_n, d_u, a, e2):
    """Move geodetic (lon, lat deg; h m) by an ENU displacement (m).

    Uses the local radii of curvature (meridian ``M``, prime-vertical ``N``).
    Exact to well below 1 µm for the decimetre-scale displacements stage 2
    produces (linearisation error ~ (d/R)²·d ≈ 1e-15 m); the §8-test-6 ENU→ECEF
    rotation is the independent oracle the tests cross-check this against.
    """
    lat_rad = np.radians(lat)
    sin_lat = np.sin(lat_rad)
    cos_lat = np.cos(lat_rad)
    w = np.sqrt(1.0 - e2 * sin_lat ** 2)
    m = a * (1.0 - e2) / w ** 3        # meridian radius of curvature
    n = a / w                          # prime-vertical radius of curvature
    dlat = np.degrees(d_n / (m + h))
    dlon = np.degrees(d_e / ((n + h) * cos_lat))
    return lon + dlon, lat + dlat, h + d_u


# ---------------------------------------------------------------------------
# Projected GRID frame <-> true local ENU
# ---------------------------------------------------------------------------
# A displacement, gradient or azimuth measured on a projected raster (UTM, Albers,
# ...) is expressed along the GRID axes, which differ from true east/north by the
# meridian convergence (up to ~3 deg in a UTM zone, ~14 deg in CONUS Albers), by
# the scale factor (+/-4e-4 in UTM), by shear in non-conformal projections, and by
# the height of the point above the ellipsoid. The exact local map is the
# projection Jacobian combined with the ellipsoid radii of curvature:
#
#     d_grid = A @ [e, n],   A = J @ diag(1 / ((N + h) cos phi), 1 / (M + h))
#
# with J = [[dx/dlam, dx/dphi], [dy/dlam, dy/dphi]] in grid units per radian, taken
# from PROJ's proj_factors (central differences, step 1e-5 rad; pyproj returns the
# partials on the unit-semi-major-axis ellipsoid in meters, hence the factor a, and
# ignores the CRS's linear unit, hence the division by meters-per-unit: US survey
# and international feet work like meters). Vectors map with A, gradients with A^-T
# (dz is invariant: g_grid . d_grid == g_true . d_true).


#: axis-direction pairs PROJ's factors describe directly: easting/northing in either
#: declared order, or a polar stereographic grid (both axes "north" for EPSG:3031, both
#: "south" for EPSG:3413). get_factors ignores +axis= flips, so a west- or south-
#: oriented grid (Transverse Mercator South Orientated, Krovak, Cassini with south/west
#: axes) would come back sign-flipped with no error: refused.
_GRID_AXIS_DIRECTIONS = ({"east", "north"}, {"north"}, {"south"})

#: polar cap (deg) where grid_jacobian refuses: PROJ's get_factors differences with a
#: 1e-5 rad (~63 m) stencil, so A is garbage until the point is well clear of the pole
#: (measured on EPSG:3031: relative error 5e1 at 1 m, 0.06 at 60 m, 3e-8 at 100 m)
_POLE_EXCLUSION_DEG = 2e-3


def _horizontal_projected(crs_like) -> pyproj.CRS:
    """The projected horizontal component of ``crs_like`` (compound or 3D allowed),
    refusing grids whose local map PROJ's factors do not describe."""
    crs = pyproj.CRS(crs_like)
    if crs.is_compound:
        crs = next((c for c in crs.sub_crs_list if c.is_projected), None)
    if crs is None or not crs.is_projected:
        raise ValueError(f"grid<->ENU needs a projected CRS, got {pyproj.CRS(crs_like).name!r}")
    dirs = {(a.direction or "").lower() for a in crs.axis_info[:2]}
    if dirs not in _GRID_AXIS_DIRECTIONS:
        raise ValueError(
            f"grid<->ENU does not support the axis directions "
            f"{[a.direction for a in crs.axis_info[:2]]} of {crs.name!r} (PROJ's projection "
            "factors ignore west/south orientation); use an east/north variant of the grid")
    method = (crs.coordinate_operation.method_name if crs.coordinate_operation else "") or ""
    if crs.ellipsoid.inverse_flattening:
        # +R_A / +R_V / +R_g style: the projection runs on an authalic/other sphere while
        # the datum ellipsoid is not one (EPSG:9311 and any proj-string CRS carrying the
        # token); the factors are per that sphere, not per a. The method name alone misses
        # the proj-string cases, hence the token test too.
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")           # to_proj4 is lossy; only the token matters
            proj4 = crs.to_proj4() or ""
        if "spherical" in method.lower() or re.search(r"\+R_", proj4):
            raise ValueError(
                f"grid<->ENU does not support {method!r} on the non-spherical ellipsoid "
                f"{crs.ellipsoid.name!r} ({crs.name!r}): PROJ's factors are per the "
                "projection sphere, not the datum ellipsoid")
    return crs


def grid_jacobian(crs_like, lon, lat, h=0.0):
    """Local map ``A`` (shape ``(..., 2, 2)``) from a true ENU ground displacement to grid units.

    ``d_grid = A @ [d_e, d_n]`` for a METRIC displacement (a length on the
    ground, as from an ECEF or pc_align translation) at geodetic ``(lon, lat)``
    (Greenwich degrees, in the projection's OWN geodetic datum -- no datum shift
    is applied; a non-Greenwich prime meridian is handled) and ellipsoidal height
    ``h`` (m; ``h=0`` means on the ellipsoid -- at 4 km the default is off by
    -6e-4, more than UTM's own scale factor, so pass the real height). ``dx, dy``
    are always PROJ easting, northing, whatever axis order the CRS declares.
    Exact for any projection to the precision of PROJ's numerical derivatives
    (~1e-9 relative) within the projection's domain and more than ~200 m from
    a pole (refused closer; no warning outside the USEFUL area: UTM far from
    its zone is still a valid, exact map). Refused: grids with west- or
    south-oriented axes and spherical projection methods on a non-spherical
    datum (PROJ's factors do not describe them). For a conformal
    projection ``A = k * [[cos g, -sin g], [sin g, cos g]]``, with ``k`` the scale
    factor and ``g`` the meridian convergence (grid north measured clockwise from
    true north), so ``az_true = az_grid + g``.

    ``A`` is in grid units per ground meter: the CRS's own linear unit (meters,
    US survey feet, international feet, ...), read from its axis definitions.
    """
    crs = _horizontal_projected(crs_like)
    per_unit = {ax.unit_conversion_factor for ax in crs.axis_info[:2]}
    if len(per_unit) != 1:
        raise ValueError(f"grid<->ENU needs one linear unit on both grid axes, got "
                         f"{[ax.unit_name for ax in crs.axis_info[:2]]} in {crs.name!r}")
    m_per_unit = per_unit.pop()
    lon, lat, h = np.broadcast_arrays(*(np.asarray(v, dtype=float) for v in (lon, lat, h)))
    if np.any(np.abs(lat) > 90.0 - _POLE_EXCLUSION_DEG):
        raise ValueError(
            f"grid<->ENU is undefined at the pole and PROJ's ~63 m difference stencil "
            f"straddles it within ~{_POLE_EXCLUSION_DEG * 111.2e3:.0f} m (east/north have no "
            "direction there; a polar stereographic grid origin is exactly that point): "
            f"mask |lat| > {90 - _POLE_EXCLUSION_DEG} first")
    # get_factors wants longitude in degrees from the CRS's OWN prime meridian (Paris for
    # EPSG:27572 and the other NTF-based grids: 2.337 deg, a ~1.7 deg convergence error if
    # ignored); lon here is Greenwich degrees, as everywhere in this module
    pm = crs.geodetic_crs.prime_meridian
    lon_pm = lon - np.degrees(pm.longitude * pm.unit_conversion_factor)
    f = pyproj.Proj(crs).get_factors(lon_pm, lat, radians=False, errcheck=True)
    a, e2 = _ellipsoid_params(crs.geodetic_crs)
    J = (a / m_per_unit) * np.stack([np.stack([np.asarray(f.dx_dlam), np.asarray(f.dx_dphi)], -1),
                      np.stack([np.asarray(f.dy_dlam), np.asarray(f.dy_dphi)], -1)], -2)
    phi = np.radians(lat)
    w = np.sqrt(1.0 - e2 * np.sin(phi) ** 2)
    m = a * (1.0 - e2) / w ** 3                     # meridian radius of curvature
    n = a / w                                       # prime-vertical radius of curvature
    J[..., :, 0] /= ((n + h) * np.cos(phi))[..., None]
    J[..., :, 1] /= (m + h)[..., None]
    # errcheck only catches PROJ hard failures; a point PROJ cannot project returns HUGE_VAL.
    # A NaN input propagates (caller's own mask); a finite point with no finite map is an error.
    finite_in = np.isfinite(lon) & np.isfinite(lat) & np.isfinite(h)
    bad = ~np.isfinite(J).all(axis=(-2, -1)) & finite_in
    if np.any(bad):
        i = np.argwhere(bad)[0]
        raise ValueError(f"{crs.name!r} has no finite local map at lon={lon[tuple(i)]}, "
                         f"lat={lat[tuple(i)]} (outside the projection's domain)")
    J[~finite_in] = np.nan                           # PROJ returns inf for a NaN input
    return J


#: latitude (deg) beyond which geographic_jacobian refuses. A sampler maps a kernel with
#: one linear map at its center; on a geographic raster the corner of a 300 x 100 m
#: kernel then misses its true position by 0.13 m at 89 degrees, and by more beyond.
_GEOGRAPHIC_LAT_LIMIT = 89.0


def geographic_jacobian(crs_like, lon, lat):
    """Local map ``A`` (shape ``(..., 2, 2)``) from a true ENU ground displacement to the
    coordinates of a geographic CRS.

    ``d_geo = A @ [d_e, d_n]`` for a metric displacement at geodetic latitude
    ``lat`` (degrees). ``A[0, 0] = 1 / (N cos(lat))`` is the CRS's angular unit of
    longitude per meter east. ``A[1, 1] = 1 / M`` is its angular unit of latitude per
    meter north. The off-diagonal terms are zero. Row 0 is always longitude and row 1
    always latitude, whatever axis order the CRS declares, the same convention as
    :func:`grid_jacobian`. ``N`` and ``M`` are the prime-vertical and meridian radii of
    curvature of the CRS's own ellipsoid, which may be a sphere. The map is taken at
    height 0, on the ellipsoid. Radians are converted with the CRS's own angular unit
    factor. ``lon`` is not used; it is accepted so that the call matches
    :func:`grid_jacobian`.

    Raises ``ValueError`` for ``|lat| > 89``, for a CRS that is not geographic, for
    a derived geographic CRS such as a rotated pole, whose axes are not true east
    and north, and for a CRS whose longitude is positive west or whose latitude is
    positive south. A non-finite input gives NaN.
    """
    crs = pyproj.CRS(crs_like)
    if crs.is_compound:
        crs = next((c for c in crs.sub_crs_list if c.is_geographic), None)
    if crs is None or not crs.is_geographic:
        raise ValueError(f"geographic_jacobian needs a geographic CRS, got "
                         f"{pyproj.CRS(crs_like).name!r}")
    if crs.is_derived:
        raise ValueError(f"geographic_jacobian refuses the derived geographic CRS {crs.name!r}: "
                         "its longitude and latitude axes, such as those of a rotated pole, "
                         "are not true east and north")
    dirs = {(ax.direction or "").lower() for ax in crs.axis_info[:2]}
    if dirs != {"east", "north"}:
        raise ValueError(f"geographic_jacobian does not support the axis directions "
                         f"{[ax.direction for ax in crs.axis_info[:2]]} of {crs.name!r}: "
                         "the map assumes longitude positive east and latitude positive north")
    per_unit = {ax.unit_conversion_factor for ax in crs.axis_info[:2]}
    if len(per_unit) != 1:
        raise ValueError(f"geographic_jacobian needs one angular unit on both axes, got "
                         f"{[ax.unit_name for ax in crs.axis_info[:2]]} in {crs.name!r}")
    rad_per_unit = per_unit.pop()
    lon, lat = np.broadcast_arrays(np.asarray(lon, dtype=float), np.asarray(lat, dtype=float))
    finite = np.isfinite(lon) & np.isfinite(lat)
    if np.any(np.abs(lat[finite]) > _GEOGRAPHIC_LAT_LIMIT):
        raise ValueError(
            f"geographic_jacobian refuses |lat| > {_GEOGRAPHIC_LAT_LIMIT} degrees: one linear "
            "map per kernel is not good enough that close to a pole")
    a, e2 = _ellipsoid_params(crs)
    phi = np.radians(lat)
    w = np.sqrt(1.0 - e2 * np.sin(phi) ** 2)
    m = a * (1.0 - e2) / w ** 3                     # meridian radius of curvature
    n = a / w                                       # prime-vertical radius of curvature
    J = np.zeros(lat.shape + (2, 2))
    with np.errstate(invalid="ignore"):
        J[..., 0, 0] = 1.0 / (n * np.cos(phi)) / rad_per_unit
        J[..., 1, 1] = 1.0 / m / rad_per_unit
    J[~finite] = np.nan
    return J


def _mat2_apply(A, u, v):
    return A[..., 0, 0] * u + A[..., 0, 1] * v, A[..., 1, 0] * u + A[..., 1, 1] * v


def _mat2_inv(A):
    det = A[..., 0, 0] * A[..., 1, 1] - A[..., 0, 1] * A[..., 1, 0]
    out = np.empty_like(A)
    out[..., 0, 0], out[..., 1, 1] = A[..., 1, 1] / det, A[..., 0, 0] / det
    out[..., 0, 1], out[..., 1, 0] = -A[..., 0, 1] / det, -A[..., 1, 0] / det
    return out


def _mat2_t(A):
    return np.swapaxes(A, -1, -2)


def grid_to_enu_vector(dx, dy, crs_like, lon, lat, h=0.0):
    """Grid displacement ``(dx, dy)`` (grid units along the grid axes) -> true ground
    ``(d_e, d_n)`` (m)."""
    A_inv = _mat2_inv(grid_jacobian(crs_like, lon, lat, h))
    return _mat2_apply(A_inv, np.asarray(dx, float), np.asarray(dy, float))


def enu_to_grid_vector(d_e, d_n, crs_like, lon, lat, h=0.0):
    """True ground displacement ``(d_e, d_n)`` (m) -> grid ``(dx, dy)`` (grid units).
    Inverse of :func:`grid_to_enu_vector`."""
    A = grid_jacobian(crs_like, lon, lat, h)
    return _mat2_apply(A, np.asarray(d_e, float), np.asarray(d_n, float))


def grid_to_enu_gradient(gx, gy, crs_like, lon, lat, h=0.0):
    """Surface gradient on the grid ``(dz/dx, dz/dy)`` -> true ``(dz/de, dz/dn)``.

    Gradients are covectors: they map with ``A^T`` (the inverse-transpose of the
    vector map), so ``dz`` for any displacement is the same in both frames. The
    height unit passes through unchanged: z per grid unit in, z per ground meter
    out (a slope is dimensionless only when z is in meters).
    """
    A_t = _mat2_t(grid_jacobian(crs_like, lon, lat, h))
    return _mat2_apply(A_t, np.asarray(gx, float), np.asarray(gy, float))


def enu_to_grid_gradient(ge, gn, crs_like, lon, lat, h=0.0):
    """True gradient ``(dz/de, dz/dn)`` -> grid ``(dz/dx, dz/dy)``.
    Inverse of :func:`grid_to_enu_gradient`."""
    A_inv_t = _mat2_t(_mat2_inv(grid_jacobian(crs_like, lon, lat, h)))
    return _mat2_apply(A_inv_t, np.asarray(ge, float), np.asarray(gn, float))


def grid_to_true_azimuth(az_grid, crs_like, lon, lat, h=0.0):
    """Azimuth of a DIRECTION from grid north (deg, clockwise) -> from true north (deg, [0, 360)).

    Maps the unit direction vector, so it is exact for non-conformal projections
    too; for a conformal one it reduces to ``az_grid + meridian_convergence``.
    Use this for track headings and displacement directions. A slope ASPECT is
    the direction of a gradient, not of a displacement: convert the gradient
    with :func:`grid_to_enu_gradient` and take ``atan2`` of the result (the two
    agree for conformal projections).
    """
    t = np.radians(np.asarray(az_grid, float))
    e, n = grid_to_enu_vector(np.sin(t), np.cos(t), crs_like, lon, lat, h)
    return np.degrees(np.arctan2(e, n)) % 360.0


def grid_convergence(crs_like, lon, lat, h=0.0):
    """Meridian convergence (deg): the true azimuth of grid north, signed, in (-180, 180].

    Positive where grid north lies clockwise of true north (east of a
    transverse Mercator central meridian in the northern hemisphere), zero on
    the central meridian. Defined as the true azimuth of the direction grid +y
    maps to (what a step along grid north does on the ground), the convention of
    the function this replaces downstream. Equals PROJ's ``meridian_convergence``
    for conformal projections; for a non-conformal one (Albers) PROJ reports the
    grid angle of the true-north direction instead, a different angle by about
    half the shear (0.32 deg at Cape Flattery, WA on EPSG:5070, where grid +x
    and +y are 0.64 deg from perpendicular on the ground), and the grid +x
    direction is NOT this angle plus 90 deg. Use :func:`grid_to_true_azimuth`
    for other directions.
    """
    az = grid_to_true_azimuth(0.0, crs_like, lon, lat, h)
    return -((-az + 180.0) % 360.0 - 180.0)


class EulerPoleModel:
    """Rigid-plate ENU velocities from an Euler pole (a concrete PMM fallback).

    The caller supplies the rotation pole (geographic lat/lon of the pole and
    the angular rate in degrees/Myr) or a cartesian angular velocity via
    :meth:`from_angular_velocity`; for the published ITRF2020 plate poles use
    :class:`ITRF2020PMM` instead. Velocity at a point is the rigid-body
    ``v = Ω × r`` in ECEF, rotated to local ENU, so a pure-horizontal plate
    rotation yields ~zero vertical velocity.
    """

    def __init__(self, pole_lat_deg, pole_lon_deg, rate_deg_per_myr,
                 name="euler", ellipsoid="EPSG:7912"):
        self.pole_lat_deg = float(pole_lat_deg)
        self.pole_lon_deg = float(pole_lon_deg)
        self.rate_deg_per_myr = float(rate_deg_per_myr)
        self.name = str(name)
        self._a, self._e2 = _ellipsoid_params(ellipsoid)
        omega = np.radians(self.rate_deg_per_myr) * 1e-6  # rad/yr
        plam = np.radians(self.pole_lon_deg)
        pphi = np.radians(self.pole_lat_deg)
        self._omega_ecef = omega * np.array([
            np.cos(pphi) * np.cos(plam),
            np.cos(pphi) * np.sin(plam),
            np.sin(pphi),
        ])

    @classmethod
    def from_angular_velocity(cls, wx, wy, wz, *, unit, name="euler",
                              ellipsoid="EPSG:7912"):
        """Build from a cartesian angular velocity (ECEF x/y/z components).

        ``unit`` is explicit — no default — because published tables use both
        conventions: ``'deg/Myr'`` (the ITRF2020-PMM.dat product file) and
        ``'mas/yr'`` (Altamimi et al. 2023 Table 1; 1 deg/Myr = 3.6 mas/yr).
        Converts to the pole lat/lon + rate form and reuses ``__init__`` (the
        ``_omega_ecef`` path), so both construction routes are one code path.
        """
        scale = {"deg/Myr": 1.0, "mas/yr": 1.0 / 3.6}.get(unit)
        if scale is None:
            raise ValueError(f"unit must be 'deg/Myr' or 'mas/yr', got {unit!r}")
        wx, wy, wz = float(wx) * scale, float(wy) * scale, float(wz) * scale
        rate = float(np.sqrt(wx ** 2 + wy ** 2 + wz ** 2))  # deg/Myr
        if rate == 0.0:
            raise ValueError("zero angular velocity (wx = wy = wz = 0)")
        pole_lat = float(np.degrees(np.arctan2(wz, np.hypot(wx, wy))))
        pole_lon = float(np.degrees(np.arctan2(wy, wx)))
        return cls(pole_lat, pole_lon, rate, name=name, ellipsoid=ellipsoid)

    def velocity_enu(self, lon, lat, h=0.0):
        """ENU velocity (m/yr) at geodetic ``(lon, lat)`` (degrees). Vectorized."""
        lon = np.asarray(lon, dtype="float64")
        lat = np.asarray(lat, dtype="float64")
        h = np.broadcast_to(np.asarray(h, dtype="float64"), lon.shape)
        x, y, z = _geodetic_to_ecef(lon, lat, h, self._a, self._e2)
        wx, wy, wz = self._omega_ecef
        vx = wy * z - wz * y
        vy = wz * x - wx * z
        vz = wx * y - wy * x
        return ecef_to_enu(vx, vy, vz, lon, lat)


# ---------------------------------------------------------------------------
# ITRF2020 plate motion model (Altamimi et al. 2023) — bundled pole table (C1)
# ---------------------------------------------------------------------------

#: ITRF2020-PMM rotation-pole cartesian angular velocities, **deg/Myr**
#: (ECEF x/y/z), transcribed verbatim from the ITRF product file (Table S1)
#: https://itrf.ign.fr/docs/solutions/itrf2020/ITRF2020-PMM.dat
#: (Altamimi, Métivier, Rebischung, Kreemer & Parsons 2023, ITRF2020 Plate
#: Motion Model, Geophys. Res. Lett. 50, e2023GL106373,
#: doi:10.1029/2023GL106373). Paper Table 1 lists the same poles in mas/yr;
#: 1 deg/Myr = 3.6 mas/yr (NOAM cross-check: 0.0126*3.6 = 0.045 ✓).
ITRF2020_PMM_DEG_PER_MYR: dict[str, tuple[float, float, float]] = {
    "AMUR": (-0.0364, -0.1532, 0.2325),
    "ANTA": (-0.0746, -0.0866, 0.1882),
    "ARAB": (0.3135, -0.0406, 0.3994),
    "AUST": (0.4132, 0.3265, 0.3398),
    "CARB": (0.0576, -0.3949, 0.2017),
    "EURA": (-0.0237, -0.1442, 0.2091),
    "INDI": (0.3159, 0.0037, 0.4010),
    "NAZC": (-0.0907, -0.4336, 0.4459),
    "NOAM": (0.0126, -0.1849, -0.0272),
    "NUBI": (0.0250, -0.1625, 0.1991),
    "PCFC": (-0.1122, 0.2836, -0.5984),
    "SOAM": (-0.0725, -0.0784, -0.0437),
    "SOMA": (-0.0225, -0.1997, 0.2401),
}

#: ITRF2020-PMM origin rate bias (mm/yr, ECEF Tx/Ty/Tz), same product file.
#: ITRF advisory: "Users are advised to add the estimated ORB to the
#: horizontal velocities predicted by the ITRF2020 PMM rotation poles."
ITRF2020_ORB_MM_PER_YR: tuple[float, float, float] = (0.37, 0.35, 0.74)

#: PB2002 (Bird 2003) two-letter plate codes -> the ITRF2020-PMM plates that
#: model them. Points on any other PB2002 plate (e.g. JF Juan de Fuca, CO
#: Cocos) get NaN velocity: propagate_epoch raises for them by default
#: (on_no_velocity='raise') and, under 'warn', leaves them un-moved and
#: surfaces the epoch_residual_m bound instead of inventing motion.
_PB2002_TO_ITRF: dict[str, str] = {
    "AF": "NUBI", "AM": "AMUR", "AN": "ANTA", "AR": "ARAB", "AU": "AUST",
    "CA": "CARB", "EU": "EURA", "IN": "INDI", "NA": "NOAM", "NZ": "NAZC",
    "PA": "PCFC", "SA": "SOAM", "SO": "SOMA",
}

_pb2002_plates_cache = None


def _pb2002_plates():
    """Bundled decimated PB2002 plate polygons (Bird 2003), lazy + cached.

    Sourced via fraxen/tectonicplates (ODC-By 1.0) and decimated for
    packaging — see ``src/groundcontrol/data/README.md`` for attribution and
    the decimation parameters.
    """
    global _pb2002_plates_cache
    if _pb2002_plates_cache is None:
        from importlib.resources import as_file, files

        import geopandas as gpd
        src = files("groundcontrol").joinpath("data/pb2002_plates_decimated.geojson")
        with as_file(src) as path:
            _pb2002_plates_cache = gpd.read_file(path)[["Code", "geometry"]]
    return _pb2002_plates_cache


def assign_plate(lon, lat):
    """ITRF2020-PMM plate name for each geodetic ``(lon, lat)`` (degrees).

    Vectorized point-in-polygon assignment against the bundled PB2002
    boundaries, mapped to the 13 ITRF2020-PMM plates. Returns an object array
    of plate names with ``None`` for points on plates the PMM does not model
    (e.g. Juan de Fuca) or inside boundary-zone slivers. Longitudes are
    wrapped to [-180, 180), so 0..360 inputs are handled.
    """
    import geopandas as gpd

    lon = np.atleast_1d(np.asarray(lon, dtype="float64"))
    lat = np.atleast_1d(np.asarray(lat, dtype="float64"))
    lon_w = ((lon + 180.0) % 360.0) - 180.0
    plates = _pb2002_plates()
    pts = gpd.GeoDataFrame(
        geometry=gpd.points_from_xy(lon_w.ravel(), lat.ravel()), crs=plates.crs)
    # "intersects", not "within": lon = ±180 wraps exactly onto the seam edge
    # of the antimeridian-split polygons and "within" excludes boundaries —
    # every such point would silently get no plate.
    joined = gpd.sjoin(pts, plates, how="left", predicate="intersects")
    # The decimated polygons overlap slightly along boundaries (64 pairs,
    # worst ~1 deg²), and boundary points intersect both neighbors. Keep a
    # deterministic (alphabetical-code) choice — arbitrary either way inside
    # the ~0.05° boundary blur, but stable across runs and geopandas versions.
    joined = joined.sort_values("Code", kind="stable")
    joined = joined[~joined.index.duplicated(keep="first")].sort_index()
    mapped = joined["Code"].map(_PB2002_TO_ITRF)  # unmapped/no-hit -> NaN
    return mapped.astype(object).where(mapped.notna(), None).to_numpy().reshape(lon.shape)


class ITRF2020PMM:
    """ITRF2020 plate-motion velocities (Altamimi et al. 2023) — a stage-2 PMM.

    ``plate`` (e.g. ``'NOAM'``) selects a fixed plate from
    :data:`ITRF2020_PMM_DEG_PER_MYR` — correct for single-plate AOIs (Las
    Vegas, Casa Grande) and needs no boundary data. ``plate=None`` assigns
    each point to a plate via the bundled PB2002 boundaries
    (:func:`assign_plate`) — needed where an AOI straddles a boundary (San
    Francisco: NOAM/PCFC across the San Andreas). Points on plates the PMM
    does not model get NaN velocity, which :func:`propagate_epoch` refuses by
    default (``on_no_velocity='raise'``); under ``'warn'`` it leaves them
    un-moved and surfaces the ``epoch_residual_m`` bound.

    ``apply_orb=True`` (default, per the ITRF advisory) adds the origin-rate
    bias translation to the **horizontal** (E/N) velocity components only: a
    rigid plate rotation predicts ~zero vertical motion, and the ORB's
    vertical projection is origin drift, not plate motion.
    """

    def __init__(self, plate, *, apply_orb=True, ellipsoid="EPSG:7912"):
        self.plate = None if plate is None else str(plate).upper()
        self.apply_orb = bool(apply_orb)
        self._ellipsoid = ellipsoid
        self._poles: dict[str, EulerPoleModel] = {}
        if self.plate is not None:
            self._pole_for(self.plate)  # validate + cache eagerly
        orb = "+ORB" if self.apply_orb else ""
        self.name = f"ITRF2020-PMM[{self.plate or 'auto'}]{orb}"

    def _pole_for(self, code) -> EulerPoleModel:
        """The single pole-construction path (fixed-plate and boundary cases)."""
        pole = self._poles.get(code)
        if pole is None:
            if code not in ITRF2020_PMM_DEG_PER_MYR:
                raise KeyError(
                    f"unknown ITRF2020-PMM plate {code!r}; available: "
                    f"{sorted(ITRF2020_PMM_DEG_PER_MYR)}")
            wx, wy, wz = ITRF2020_PMM_DEG_PER_MYR[code]
            pole = self._poles[code] = EulerPoleModel.from_angular_velocity(
                wx, wy, wz, unit="deg/Myr", name=f"ITRF2020:{code}",
                ellipsoid=self._ellipsoid)
        return pole

    def velocity_enu(self, lon, lat, h=0.0):
        """ENU velocity (m/yr) at geodetic ``(lon, lat)`` (degrees). Vectorized."""
        lon = np.asarray(lon, dtype="float64")
        lat = np.asarray(lat, dtype="float64")
        h = np.broadcast_to(np.asarray(h, dtype="float64"), lon.shape)
        if self.plate is None:
            ve, vn, vu = self._velocity_by_boundary(lon, lat, h)
        else:
            ve, vn, vu = self._pole_for(self.plate).velocity_enu(lon, lat, h)
        if self.apply_orb:
            tx, ty, tz = (t * 1e-3 for t in ITRF2020_ORB_MM_PER_YR)  # -> m/yr
            oe, on, _ou = ecef_to_enu(tx, ty, tz, lon, lat)
            ve = ve + oe
            vn = vn + on
        return ve, vn, vu

    def _velocity_by_boundary(self, lon, lat, h):
        """plate=None path: per-point PB2002 assignment, NaN off-model."""
        shape = lon.shape
        lon, lat, h = np.atleast_1d(lon), np.atleast_1d(lat), np.atleast_1d(h)
        codes = assign_plate(lon, lat)
        ve = np.full(lon.shape, np.nan)
        vn = np.full(lon.shape, np.nan)
        vu = np.full(lon.shape, np.nan)
        for code in {c for c in codes.ravel() if c}:
            m = codes == code
            ve[m], vn[m], vu[m] = self._pole_for(code).velocity_enu(
                lon[m], lat[m], h[m])
        return ve.reshape(shape), vn.reshape(shape), vu.reshape(shape)


def check_frame_epoch_reduced(gdf, *, tol_yr: float = 1e-6, on_violation: str = "warn"):
    """QC (§1): plate-fixed rows must be reduced to their ``frame_epoch``.

    A plate-fixed realization publishes positions *reduced to* its reference
    epoch, so a finite ``frame_epoch`` with ``coord_epoch != frame_epoch``
    mechanically flags an unreduced position (e.g. raw RTK). Dynamic frames
    carry NaN ``frame_epoch`` and are skipped. Returns the boolean violation
    mask; ``on_violation='raise'`` raises instead of warning.
    """
    if "frame_epoch" not in gdf.columns or "coord_epoch" not in gdf.columns:
        return np.zeros(len(gdf), dtype=bool)
    fe = pd.to_numeric(gdf["frame_epoch"], errors="coerce").to_numpy(dtype="float64")
    ce = pd.to_numeric(gdf["coord_epoch"], errors="coerce").to_numpy(dtype="float64")
    plate_fixed = np.isfinite(fe)
    bad = plate_fixed & np.isfinite(ce) & (np.abs(ce - fe) > tol_yr)
    if bad.any():
        msg = (f"{int(bad.sum())} plate-fixed row(s) have coord_epoch != frame_epoch "
               f"(unreduced position; crs_implementation.md §1 QC)")
        if on_violation == "raise":
            raise ValueError(msg)
        warnings.warn(msg, stacklevel=2)
    return bad


def _harvest_step_epochs(gdf, step_epochs):
    """Per-row earthquake-step epochs for :func:`propagate_epoch`'s guard.

    ``step_epochs="raw"``: read each row's ``raw`` JSON keys ``"eq_steps"``
    (None/absent = not checked) and ``"eq_steps_through"`` (catalog vintage,
    decimal year — an interval extending past it counts as unchecked); a
    mapping: look up by the stringified ``id`` column (keys coerced too).
    Corrupt evidence (non-list, non-finite entries) RAISES naming the row —
    it must never read as a clean check. Returns ``(steps, through)`` lists
    (len(gdf)); mapping mode has no vintage.
    """
    import json

    def _clean(steps, through, who):
        if steps is None:
            return None, None
        if not isinstance(steps, (list, tuple)):
            raise ValueError(
                f"eq_steps for {who} is {type(steps).__name__!r}, expected a "
                "list of decimal years — corrupt step evidence must never "
                "read as a clean check")
        vals = []
        for s in steps:
            # bool/str are corrupt evidence even when float() would accept
            # them (True -> epoch 1.0!; audit r2 finish, 2026-08-30)
            f = float("nan")
            if not isinstance(s, (bool, str)):
                try:
                    f = float(s)
                except (TypeError, ValueError):
                    f = float("nan")
            if not np.isfinite(f):
                raise ValueError(
                    f"eq_steps for {who} contains a non-numeric or non-finite "
                    f"entry {s!r} — corrupt step evidence must never read as a "
                    "clean check")
            vals.append(f)
        t = None
        if through is not None:
            if isinstance(through, (bool, str, list, tuple, dict)):
                raise ValueError(
                    f"eq_steps_through for {who} is {through!r} (non-numeric)")
            t = float(through)
            if not np.isfinite(t):
                raise ValueError(f"eq_steps_through for {who} is non-finite")
        return vals, t

    n = len(gdf)
    ids = (gdf["id"].astype("string").fillna("?").tolist()
           if "id" in gdf.columns else [f"row {i}" for i in range(n)])
    if isinstance(step_epochs, str) and step_epochs == "raw":
        if "raw" not in gdf.columns:
            return [None] * n, [None] * n
        steps_out, through_out = [], []
        for i, v in enumerate(gdf["raw"]):
            d = v if isinstance(v, dict) else {}
            if not isinstance(v, dict) and "eq_steps" in str(v):  # cheap gate before parse
                try:
                    d = json.loads(v)
                except (TypeError, ValueError) as e:
                    raise ValueError(f"raw of {ids[i]} is not JSON: corrupt step evidence") from e
            # an eq_steps key anywhere but the top level is corrupt, not absent
            if not isinstance(d, dict) or ("eq_steps" not in d
                                           and re.search(r"""eq_steps\\*["']""", str(d))):
                raise ValueError(f"raw of {ids[i]} names eq_steps, but not as a key of one "
                                 "JSON object: corrupt step evidence")
            steps, through = d.get("eq_steps"), d.get("eq_steps_through")
            s, t = _clean(steps, through, ids[i])
            steps_out.append(s)
            through_out.append(t)
        return steps_out, through_out
    if hasattr(step_epochs, "get"):  # {id: [decimal_years]}
        if "id" not in gdf.columns:
            raise ValueError("step_epochs mapping needs an 'id' column to join on")
        mapping = {str(k): v for k, v in dict(step_epochs).items()}
        out = [_clean(mapping.get(str(i)), None, str(i))[0] for i in ids]
        return out, [None] * n
    raise ValueError(f"step_epochs must be 'raw', a mapping, or None; "
                     f"got {type(step_epochs).__name__}")


def propagate_epoch(gdf, target_epoch, *, source_crs=None, height_col: str = "height",
                    coord_epoch_col: str = "coord_epoch",
                    vel_cols=("vel_e", "vel_n", "vel_u"), plate_model=None,
                    on_nan_epoch: str = "raise", on_no_velocity: str = "raise",
                    step_epochs="raw", on_step_crossing: str = "skip",
                    residual_rate_m_per_yr: float = PLATE_MOTION_RATE_BOUND,
                    qc_frame_epoch: bool = True,
                    allow_static_frame: bool = False):
    """Stage 2: propagate each point from its ``coord_epoch`` to ``target_epoch``.

    ``x += vel_enu · (target_epoch − coord_epoch)`` (crs_implementation.md §1).
    Operates in the point's own (geographic) dynamic frame — run it before or
    after the stage-1 frame transform (:func:`transform_points` /
    :func:`land_horizontal`); the two orders commute to mm (§8 test 2). Only the
    geometry x/y and ``height_col`` move; ``coord_epoch`` is advanced to
    ``target_epoch`` for every propagated row.

    Velocity source, in priority order (§1):

    1. **per-point** ENU velocities from ``vel_cols`` (all three finite) — MIDAS
       for GNSS;
    2. **plate-motion model** ``plate_model`` (a :class:`PlateMotionModel`, e.g.
       :class:`EulerPoleModel`) for rows lacking per-point velocities;
    3. **none** — ``on_no_velocity='raise'`` (default): a row that WOULD move
       (finite, nonzero Δt) but lacks a velocity, a position or a height raises, naming the count
       (and, with no velocity, the ``velocity·Δt`` bound it would carry). ``'warn'``: the row is left
       at its own epoch and the bound is surfaced (WARNING log +
       ``gdf.attrs['epoch_propagation']`` report + the per-row
       ``epoch_residual_m`` column) — the pre-v0.3 behavior, which a delivery
       pipeline then transformed with everyone else at the target epoch, 0.15-
       0.2 m wrong per point at 2024, because nothing read the report.

    Parameters
    ----------
    gdf : GeoDataFrame with 2D geographic point geometry (lon/lat degrees) and a
        numeric ``height_col`` (ellipsoidal). Its CRS (or ``source_crs``) must be
        **geographic** — projected input raises (project *after* stage 2).
    target_epoch : scalar decimal year to propagate every row to.
    source_crs : geographic CRS to use when ``gdf.crs`` is None (e.g. NGL native
        frames land un-set); supplies the ellipsoid for the ENU→geodetic step.
    plate_model : optional :class:`PlateMotionModel` fallback (priority 2).
    on_nan_epoch : ``'raise'`` (default) — a row with a usable velocity but NaN
        ``coord_epoch`` raises (a NaN Δt would propagate to NaN coordinates);
        ``'skip'`` leaves it un-propagated with a warning (§8 test 9 policy flag).
    on_no_velocity : ``'raise'`` (default) or ``'warn'`` for rows with a nonzero
        Δt and no velocity from any tier (see tier 3 above), in a DYNAMIC frame.
        Rows with zero or NaN Δt never trip it. In a plate-fixed frame
        (NAD83(2011), ...) plate motion is ~zero by construction, so a row
        without a velocity needs no propagation and does not trip it either
        (it still carries the ITRF-rate ``epoch_residual_m`` bound and the
        warning, as before) — unless ``allow_static_frame=True``, which asserts
        the velocities express real intra-frame motion, so a row lacking one is
        un-modeled motion again. Step-blocked rows are tier 1 rows and are
        governed by ``on_step_crossing``, also where the position or height is missing.
    residual_rate_m_per_yr : reporting-only rate for the un-propagated
        ``velocity·Δt`` bound (see :data:`PLATE_MOTION_RATE_BOUND`).
    step_epochs : evidence for the earthquake-step guard. ``"raw"``
        (default): each row's ``raw`` JSON key ``"eq_steps"`` (decimal-year
        list; the ngl source attaches it — ``[]`` = checked-none, null/absent
        = not checked); or a ``{id: [decimal_years]}`` mapping; or ``None``
        to disable the guard entirely.
    on_step_crossing : what to do when a row's ``[coord_epoch,
        target_epoch]`` interval strictly contains an earthquake step —
        secular velocity misses the coseismic displacement entirely
        (Gorkha-class steps are 0.1-2 m; rasuwa 2026-08-29). ``'skip'``
        (default): leave the row at its own epoch with
        ``epoch_residual_m=NaN`` (an un-modeled step CANNOT be bounded) and
        a WARNING; ``'raise'``: fail loud naming the stations/events;
        ``'propagate'``: expert override — move the row anyway (the step
        lands in dz) with a WARNING and a report count. Owner deferred the
        default to the library (2026-08-30): skip matches the no-velocity
        tier's honesty pattern. Rows whose step evidence is absent are
        propagated and counted as ``n_step_unchecked``.
    qc_frame_epoch : run :func:`check_frame_epoch_reduced` (warn) first.
    allow_static_frame : stage 2 is intra-DYNAMIC-frame motion; in a
        plate-fixed frame (NAD83(2011), ...) plate motion is ~zero by
        construction, so moving points there fabricates displacement while
        reporting ``epoch_residual_m=0`` — the guard raises instead. Pass
        True only when the velocities deliberately express intra-frame motion
        (e.g. local subsidence rates in NAD83(2011)). WGS84-named frames and
        ensembles pass the guard (ITRF-aliased); plate-fixed ensembles like
        ETRS89 are guarded. No-op rows (zero Δt, zero velocity, or a plate
        model that would never be consulted) never trip it.

    Returns a copy: propagated geometry/height, advanced ``coord_epoch``,
    ``transform_id`` appended with a ``prop:`` tag, a durable per-row
    ``epoch_residual_m`` column (the schema column that survives export/concat;
    0.0 = epoch-reconciled, >0 = velocity·Δt bound for rows left un-propagated,
    NaN = not assessable — NaN ``coord_epoch`` under ``on_nan_epoch='skip'``,
    or a row whose interval crossed an earthquake step: the un-modeled step
    displacement cannot be bounded, in BOTH step modes — a propagated
    crossing additionally carries ``prop:per_point[STEP-UNMODELED]`` in
    ``transform_id``),
    and a ``gdf.attrs['epoch_propagation']`` report (counts, models used, max
    applied displacement, and the surfaced residual-bound array).
    """
    import geopandas as gpd

    target_epoch = float(target_epoch)
    if not np.isfinite(target_epoch):
        raise ValueError(f"target_epoch must be finite, got {target_epoch!r}")

    out = gdf.copy()
    crs_like = out.crs if out.crs is not None else source_crs
    if crs_like is None:
        raise ValueError(
            "propagate_epoch needs a geographic CRS: gdf.crs is None and "
            "source_crs was not given (the ENU→geodetic step needs the ellipsoid)")
    crs_obj = pyproj.CRS.from_user_input(crs_like)   # keeps a CRS object's datum id
    if not crs_obj.is_geographic:
        raise ValueError(
            f"propagate_epoch expects geographic lon/lat coordinates; got "
            f"{crs_obj.name!r} (projected). Run stage 2 before projecting.")
    a, e2 = _ellipsoid_params(crs_obj)
    static_frame = _plate_fixed_datum(crs_obj)

    if qc_frame_epoch:
        check_frame_epoch_reduced(out)

    n = len(out)
    report = {
        "target_epoch": target_epoch, "crs": str(crs_obj.to_authority() or crs_obj.name),
        "n_total": n, "n_propagated": 0, "n_noop": n, "n_unassessable": 0,
        "models": {"per_point": 0, "plate": 0, "none": n},
        "plate_model": getattr(plate_model, "name", None),
        "max_applied_displacement_m": 0.0,
        "residual_rate_m_per_yr": float(residual_rate_m_per_yr),
        "max_residual_bound_m": 0.0,
        "residual_bound_m": [0.0] * n if n <= PER_ROW_PROVENANCE_MAX else None,
        "on_step_crossing": (None if step_epochs is None else on_step_crossing),
        "n_step_skipped": 0, "n_step_propagated": 0, "n_step_unchecked": 0,
        "step_events": {},
    }
    if n == 0:
        out["epoch_residual_m"] = np.zeros(0)
        out.attrs["epoch_propagation"] = report
        return out

    def _col(name):
        if name in out.columns:
            # copy=True: pandas>=3 CoW returns read-only zero-copy views and
            # ve/vn/vu are filled in place at the plate-model step below
            return pd.to_numeric(out[name], errors="coerce").to_numpy(
                dtype="float64", copy=True)
        return np.full(n, np.nan)

    lon = out.geometry.x.to_numpy(dtype="float64")
    lat = out.geometry.y.to_numpy(dtype="float64")
    h = pd.to_numeric(out[height_col], errors="raise").to_numpy(dtype="float64")
    ve, vn, vu = (_col(c) for c in vel_cols)

    has_vel = np.isfinite(ve) & np.isfinite(vn) & np.isfinite(vu)
    partial = (np.isfinite(ve) | np.isfinite(vn) | np.isfinite(vu)) & ~has_vel
    if partial.any():
        warnings.warn(
            f"{int(partial.sum())} row(s) have a partial ENU velocity (some but not "
            "all of vel_e/n/u finite); treating them as having no per-point velocity",
            stacklevel=2)

    ce = _col(coord_epoch_col)
    dt = target_epoch - ce
    if static_frame and not allow_static_frame:
        # mover-aware: rows that would actually be displaced. Zero Δt, zero
        # velocity, and a plate model that would never be consulted are no-ops
        # and must not trip the guard.
        would_move = np.isfinite(dt) & (dt != 0.0)
        mover = has_vel & ((ve != 0.0) | (vn != 0.0) | (vu != 0.0)) & would_move
        if mover.any():
            raise ValueError(
                f"{int(mover.sum())} row(s) carry per-point velocities and a "
                f"nonzero Δt in the plate-fixed frame {crs_obj.name!r}. "
                "MIDAS/ITRF velocities are expressed in a dynamic frame — "
                "propagating them here double-counts plate motion. If the "
                "velocities deliberately express intra-frame motion (e.g. local "
                "subsidence rates in NAD83(2011)), pass allow_static_frame=True.")
        if plate_model is not None and (~has_vel & would_move).any():
            raise ValueError(
                f"plate_model={getattr(plate_model, 'name', plate_model)!r} would "
                f"be consulted for {int((~has_vel & would_move).sum())} row(s) in "
                f"the plate-fixed frame {crs_obj.name!r}: plate motion is ~zero "
                "by construction in a static frame, so an ITRF plate-motion "
                "model here fabricates cm/yr displacement while reporting "
                "epoch_residual_m=0. Run stage 2 in the dynamic frame (before "
                "land_horizontal), or pass allow_static_frame=True only for a "
                "model that deliberately expresses intra-frame motion.")

    model_label = np.where(has_vel, "per_point", "none").astype(object)
    if plate_model is not None:
        need = ~has_vel
        if static_frame and not allow_static_frame:
            # the guard above passed only because no consulted row would move
            # (zero/NaN Δt) — skip the fill entirely so durable provenance
            # (transform_id, models counts) never records an ITRF plate model
            # applied inside a plate-fixed frame; rows stay prop:noop
            need &= np.isfinite(dt) & (dt != 0.0)
        if need.any():
            pe, pn, pu = plate_model.velocity_enu(lon[need], lat[need], np.where(np.isfinite(h[need]), h[need], 0.0))  # a missing height is not a missing velocity
            ve[need], vn[need], vu[need] = pe, pn, pu
            filled = need.copy()
            filled[need] = np.isfinite(pe) & np.isfinite(pn) & np.isfinite(pu)
            model_label[filled] = "plate"

    movable = np.isfinite(ve) & np.isfinite(vn) & np.isfinite(vu)
    model_label[~np.isfinite([lon, lat, h]).all(axis=0)] = "none"  # cannot move; refused or kept after the step guard
    if on_no_velocity not in ("raise", "warn"):
        raise ValueError(f"on_no_velocity must be 'raise' or 'warn', got {on_no_velocity!r}")
    # a plate-fixed frame has ~zero plate motion by construction: a row without a
    # velocity there needs no propagation (the ITRF-rate bound the report records for
    # it is a pre-existing overstatement, left as is). allow_static_frame=True asserts
    # the velocities express real intra-frame motion (subsidence), so a row lacking
    # one there IS un-modeled motion and the guard applies again.
    no_vel_mover = (~movable & np.isfinite(dt) & (np.abs(dt) > 1e-6)
                    & (not (static_frame and not allow_static_frame)))
    if no_vel_mover.any() and on_no_velocity == "raise":
        bound = np.abs(dt[no_vel_mover]).max() * float(residual_rate_m_per_yr)
        raise ValueError(
            f"{int(no_vel_mover.sum())} of {n} row(s) have a nonzero Δt (up to "
            f"{np.abs(dt[no_vel_mover]).max():.2f} yr) and no usable velocity from any tier "
            f"(per-point {vel_cols}, plate_model={getattr(plate_model, 'name', plate_model)!r}); "
            f"leaving them at their own epoch would carry up to {bound:.3f} m of un-modeled "
            "motion into whatever is transformed next. Fill velocities "
            "(groundcontrol.velocity.fill_velocities), pass a plate_model, drop the rows, or "
            "pass on_no_velocity='warn' to keep them at their epoch with epoch_residual_m set.")

    nan_epoch = movable & ~np.isfinite(ce)
    if nan_epoch.any():
        if on_nan_epoch == "raise":
            raise ValueError(
                f"{int(nan_epoch.sum())} row(s) have a usable velocity but NaN "
                f"{coord_epoch_col!r}; a NaN Δt would propagate to NaN coordinates. "
                "Fix the epoch or pass on_nan_epoch='skip' to leave them un-propagated.")
        if on_nan_epoch != "skip":
            raise ValueError(f"on_nan_epoch must be 'raise' or 'skip', got {on_nan_epoch!r}")
        warnings.warn(
            f"{int(nan_epoch.sum())} row(s) with velocity but NaN {coord_epoch_col!r} "
            "left un-propagated (on_nan_epoch='skip')", stacklevel=2)
        movable = movable & ~nan_epoch
        model_label[nan_epoch] = "none"

    # ---- earthquake-step guard (see on_step_crossing) --------------------
    step_crossed = np.zeros(n, dtype=bool)
    step_unchecked = np.zeros(n, dtype=bool)
    step_events: dict = {}
    if on_step_crossing not in ("skip", "raise", "propagate"):
        raise ValueError("on_step_crossing must be 'skip', 'raise' or "
                         f"'propagate', got {on_step_crossing!r}")
    if step_epochs is not None:
        would_move = movable & np.isfinite(dt) & (dt != 0.0)
        if would_move.any():
            row_steps, row_through = _harvest_step_epochs(out, step_epochs)
            ids = (out["id"].astype("string").fillna("?").tolist()
                   if "id" in out.columns else [str(i) for i in range(n)])
            lo = np.minimum(ce, target_epoch)
            hi = np.maximum(ce, target_epoch)
            for i in np.flatnonzero(would_move):
                if row_steps[i] is None:
                    step_unchecked[i] = True
                    continue
                crossed = [s for s in row_steps[i] if lo[i] < s < hi[i]]
                if crossed:
                    step_crossed[i] = True
                    step_events[ids[i]] = sorted(
                        set(step_events.get(ids[i], [])) | set(crossed))
                elif row_through[i] is not None and hi[i] > row_through[i]:
                    # the catalog only covers events through its vintage: an
                    # interval extending past it is CHECKED only partially
                    # (audit r1 M-3: a fresh event would read as clean)
                    step_unchecked[i] = True
        if step_crossed.any():
            named = ", ".join(f"{k} ({', '.join(f'{e:.2f}' for e in v)})"
                              for k, v in list(step_events.items())[:8])
            more = "" if len(step_events) <= 8 else f" (+{len(step_events) - 8} more)"
            msg = (f"{int(step_crossed.sum())} row(s) would be propagated across "
                   f"earthquake step(s) in steps.txt: {named}{more} — secular "
                   "velocity misses the coseismic displacement entirely")
            if on_step_crossing == "raise":
                raise ValueError(
                    msg + ". Use a position window on the target side of the "
                    "event, apply an event displacement model, or pass "
                    "on_step_crossing='skip'/'propagate'.")
            if on_step_crossing == "skip":
                warnings.warn(
                    msg + "; left at their own epoch with epoch_residual_m=NaN "
                    "(an un-modeled step cannot be bounded). "
                    "on_step_crossing='propagate' overrides.", stacklevel=2)
                movable = movable & ~step_crossed
                # distinct tier label: these rows HAVE a usable velocity —
                # counting them as "none" made the closing no-velocity
                # warning lie (audit r1 M-1)
                model_label[step_crossed] = "step_blocked"
            else:  # 'propagate' (expert override)
                warnings.warn(msg + "; propagated anyway (on_step_crossing='propagate'), except a row with no position or height — the un-modeled step lands in dz.", stacklevel=2)
    moved = movable & np.isfinite([lon, lat, h]).all(axis=0)  # a NaN position or height cannot move
    stuck = movable & ~moved & (np.abs(dt) > 1e-6) & (allow_static_frame or not static_frame)
    if stuck.any() and on_no_velocity == "raise":
        raise ValueError(f"{int(stuck.sum())} of {n} row(s) would have to move and have no finite position and height; fill or drop them, or pass on_no_velocity='warn' to keep them at their own epoch.")
    lon2, lat2, h2 = lon.copy(), lat.copy(), h.copy()
    disp = np.zeros(n)
    if moved.any():
        d_e = ve[moved] * dt[moved]
        d_n = vn[moved] * dt[moved]
        d_u = vu[moved] * dt[moved]
        lo, la, hh = _apply_enu_displacement(
            lon[moved], lat[moved], h[moved], d_e, d_n, d_u, a, e2)
        lon2[moved], lat2[moved], h2[moved] = lo, la, hh
        disp[moved] = np.sqrt(d_e ** 2 + d_n ** 2 + d_u ** 2)

    ce_out = ce.copy()
    ce_out[moved] = target_epoch

    # velocity·Δt bound for the rows we could NOT propagate (surface, don't hide)
    noop = ~moved
    bound = np.zeros(n)
    finite_dt_noop = noop & np.isfinite(dt)
    bound[finite_dt_noop] = np.abs(dt[finite_dt_noop]) * float(residual_rate_m_per_yr)

    # write coordinates / epoch back
    out[out.geometry.name] = gpd.points_from_xy(lon2, lat2)
    out[height_col] = h2
    if coord_epoch_col in out.columns:
        out[coord_epoch_col] = ce_out
    # durable per-row residual (schema column) — survives export/concat where
    # attrs evaporate. Tri-state: 0.0 = epoch-reconciled, >0 = bounded
    # un-propagated velocity·Δt, NaN = not assessable (NaN coord_epoch under
    # on_nan_epoch='skip' — never claim 0.0 for an unknowable Δt; matches
    # schema.normalize's NaN for never-propagated frames)
    col_bound = bound.copy()
    col_bound[noop & ~np.isfinite(dt)] = np.nan
    # a step-crossing row's displacement is UNKNOWN, not bounded by
    # velocity x delta-t — never fabricate a bound (skip mode) or claim
    # epoch-reconciled 0.0 (propagate mode: the un-modeled step just landed
    # in the coordinates; audit r1 HIGH — the durable column must say so)
    col_bound[step_crossed] = np.nan
    out["epoch_residual_m"] = col_bound

    # transform_id: append a compact provenance tag (chain-ordered)
    tag = np.where(
        moved,
        np.where(model_label == "plate",
                 f"prop:plate[{getattr(plate_model, 'name', 'plate')}]->{target_epoch:g}",
                 f"prop:per_point->{target_epoch:g}"),
        "prop:noop",
    ).astype(object)  # object dtype: fixed-width <U would silently truncate
    tag[step_crossed & ~moved] = "prop:noop[step]"
    tag[step_crossed & moved] = f"prop:per_point[STEP-UNMODELED]->{target_epoch:g}"
    if "transform_id" in out.columns:
        existing = out["transform_id"].tolist()
        chained = [t if pd.isna(e) else f"{e}+{t}" for e, t in zip(existing, tag)]
        out["transform_id"] = pd.array(chained, dtype="string")

    # report + fail-loud-adjacent surfacing
    report.update(
        n_propagated=int(moved.sum()), n_noop=int(noop.sum()),
        models={
            "per_point": int((model_label == "per_point").sum()),
            "plate": int((model_label == "plate").sum()),
            "none": int((model_label == "none").sum()),
            "step_blocked": int((model_label == "step_blocked").sum()),
        },
        max_applied_displacement_m=float(disp.max()),
        # report mirrors the durable column exactly: NaN = unassessable Δt
        # (on_nan_epoch='skip'), never a claimed-zero bound for unknown Δt
        max_residual_bound_m=(float(np.nanmax(col_bound))
                              if np.isfinite(col_bound).any() else float("nan")),
        residual_bound_m=_per_row(col_bound),
        n_unassessable=int(np.isnan(col_bound).sum()),
        on_step_crossing=(None if step_epochs is None else on_step_crossing),
        n_step_skipped=int((step_crossed & ~moved).sum()),
        n_step_propagated=int((step_crossed & moved).sum()),
        n_step_unchecked=int((step_unchecked & moved).sum()),
        step_events={k: v for k, v in list(step_events.items())[:50]},
    )
    out.attrs["epoch_propagation"] = report

    logger.info(
        "propagate_epoch -> %g: %d/%d propagated (per_point=%d, plate=%d), "
        "%d no-op | max applied %.4f m | max residual bound %.4f m",
        target_epoch, report["n_propagated"], n, report["models"]["per_point"],
        report["models"]["plate"], report["n_noop"],
        report["max_applied_displacement_m"], report["max_residual_bound_m"])
    if report["n_step_unchecked"]:
        # WARNING, not info: unchecked steps mean earthquake displacement
        # (Gorkha-class, decimetres) may have been propagated across — the
        # one alert a bad/absent steps cache leaves behind
        logger.warning(
            "propagate_epoch: %d propagated row(s) had no (or stale) "
            "earthquake-step evidence — steps not checked for them",
            report["n_step_unchecked"])
    n_novel = report["n_noop"] - report["models"]["step_blocked"]
    # step rows carry a deliberate NaN residual (displacement unknown, not
    # velocity-bounded) — they are not "unassessable (NaN Δt)" rows
    n_nan_dt = (report["n_unassessable"] - report["n_step_skipped"]
                - report["n_step_propagated"])
    if report["max_residual_bound_m"] > 1e-4 or n_nan_dt:
        _mb = report["max_residual_bound_m"]
        _mb_txt = (f"{_mb:.3f} m" if np.isfinite(_mb)
                   else "n/a (only step-crossing/NaN-Δt rows)")
        warnings.warn(
            f"{n_novel} row(s) left at their own epoch (no usable velocity, or no finite position and height); "
            f"un-propagated velocity·Δt bound up to {_mb_txt} "
            f"(at rate {residual_rate_m_per_yr} m/yr), {n_nan_dt} row(s) "
            "unassessable (NaN Δt) — see attrs['epoch_propagation']",
            stacklevel=2)
    return out
