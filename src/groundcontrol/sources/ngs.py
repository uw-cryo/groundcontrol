"""NGS datasheet (NDE) and OPUS-shared control points via the NGS API.

Ported from the casagrande NGS/OPUS notebook (plan Appendix A1) with the
Appendix B5 fixes: the ``'error'`` body is retried with backoff (never treated
as "too many"), subdivision has a max depth (accepting a possibly-truncated
500 with a warning), child cells overlap by an epsilon with pid-dedup.

Field names verified live against the API (2026-07): NDE carries
``posDatum``/``vertDatum``, network accuracies ``netAccHz``/``netAccU``,
``lastRecovered`` (YYYYMMDD); OPUS carries ``refFrame`` (e.g. NAD_83(2011)),
``epoch`` (e.g. 2010.0000), and the observation session times.
"""

from __future__ import annotations

import json
import logging
import math
import time
import warnings

import geopandas as gpd
import numpy as np
import pandas as pd
import requests

from groundcontrol.crs import decyear

logger = logging.getLogger(__name__)
logger.addHandler(logging.NullHandler())

NDE_URL = "https://geodesy.noaa.gov/api/nde/bounds"
OPUS_URL = "https://geodesy.noaa.gov/api/opus/bounds"
_API_CAP = 500  # NGS bounds endpoints cap responses at 500 items


def _get_records(params: dict, base_url: str, retries: int = 3) -> list:
    """One bounds request; retries+backoff on the HTTP-200 ``'error'`` body (B5)."""
    for attempt in range(retries):
        r = requests.get(base_url, params=params, timeout=60)
        r.raise_for_status()
        data = r.json()
        if isinstance(data, list):
            return data
        logger.warning("NGS API returned %r (attempt %d/%d)", data, attempt + 1, retries)
        time.sleep(2 ** attempt)
    raise RuntimeError(f"NGS API kept returning an error body for {params}")


def fetch_bbox(bounds_4326, base_url: str = NDE_URL, max_depth: int = 8,
               eps: float = 1e-6) -> list[dict]:
    """All records in a bbox, bypassing the 500-item cap via quad subdivision."""
    minlon, minlat, maxlon, maxlat = bounds_4326
    seen: set = set()
    out: list[dict] = []

    def _recurse(b_minlat, b_maxlat, b_minlon, b_maxlon, depth):
        params = {"minlat": b_minlat, "maxlat": b_maxlat,
                  "minlon": b_minlon, "maxlon": b_maxlon}
        data = _get_records(params, base_url)
        if len(data) >= _API_CAP and depth < max_depth:
            mid_lat = (b_minlat + b_maxlat) / 2
            mid_lon = (b_minlon + b_maxlon) / 2
            # overlap children by eps; seen-pid dedup absorbs the duplicates (B5)
            _recurse(b_minlat, mid_lat + eps, b_minlon, mid_lon + eps, depth + 1)
            _recurse(b_minlat, mid_lat + eps, mid_lon - eps, b_maxlon, depth + 1)
            _recurse(mid_lat - eps, b_maxlat, b_minlon, mid_lon + eps, depth + 1)
            _recurse(mid_lat - eps, b_maxlat, mid_lon - eps, b_maxlon, depth + 1)
            return
        if len(data) >= _API_CAP:
            warnings.warn(
                f"max subdivision depth {max_depth} hit with a full {_API_CAP}-item "
                "response; results may be truncated in this cell", stacklevel=2)
        for rec in data:
            pid = rec.get("pid")
            if pid and pid not in seen:
                seen.add(pid)
                out.append(rec)

    _recurse(minlat, maxlat, minlon, maxlon, 0)
    return out


def fetch_nde(aoi_bounds_4326) -> list[dict]:
    return fetch_bbox(aoi_bounds_4326, base_url=NDE_URL)


def fetch_opus(aoi_bounds_4326) -> list[dict]:
    return fetch_bbox(aoi_bounds_4326, base_url=OPUS_URL)


def _num(records: pd.DataFrame, col: str) -> pd.Series:
    """Numeric coercion; NGS blanks (' ') and '' become NaN."""
    if col not in records:
        return pd.Series(np.nan, index=records.index)
    return pd.to_numeric(records[col].replace(r"^\s*$", None, regex=True), errors="coerce")


def _frame_fields(datum: pd.Series) -> tuple[pd.Series, pd.Series]:
    """(ref_frame, frame_epoch) from an NGS datum/refFrame string column."""
    ref = datum.astype("string").str.replace("_", " ", regex=False).str.strip()
    is2011 = ref.str.contains("2011", na=False)
    frame_epoch = pd.Series(np.where(is2011, 2010.0, np.nan), index=datum.index)
    return ref, frame_epoch


def _parse_recovered(s: pd.Series) -> pd.Series:
    """Parse NGS ``lastRecovered`` dates, which come in mixed precision.

    Real distribution (Casa Grande, 2026-07): 362x ``YYYYMMDD``, 136x ``YYYY``
    (year only), 2x blank. A strict ``%Y%m%d`` parse silently drops 28% of
    measurement dates. Year-only values are assigned **mid-year (July 2)** so
    the derived ``measurement_epoch`` is unbiased (max error ±0.5 yr).
    """
    s = s.astype("string").str.strip()
    out = pd.Series(pd.NaT, index=s.index, dtype="datetime64[ns, UTC]")
    n = s.str.len()
    out[n == 8] = pd.to_datetime(s[n == 8], format="%Y%m%d", utc=True, errors="coerce")
    out[n == 6] = pd.to_datetime(s[n == 6], format="%Y%m", utc=True, errors="coerce")
    out[n == 4] = pd.to_datetime(s[n == 4] + "0702", format="%Y%m%d", utc=True,
                                 errors="coerce")
    return out


#: NGS ``vertDatum`` strings (upper case, spaces removed) -> EPSG vertical
#: CRS (meters). The territory datums are the ones NGS publishes on their
#: datasheets (PRVD02 in Puerto Rico, GUVD04 and GUVD63 on Guam, NMVD03 on
#: Saipan, ...). LMSL (local mean sea level) has no EPSG vertical CRS and
#: stays NA.
NGS_VERTICAL_DATUMS = {
    "NAVD88": "EPSG:5703",
    "NGVD29": "EPSG:7968",
    "PRVD02": "EPSG:6641",
    "VIVD09": "EPSG:6642",
    "GUVD04": "EPSG:6644",
    "GUVD63": "EPSG:6639",
    "NMVD03": "EPSG:6640",
    "ASVD02": "EPSG:6643",
}


def _vert_crs(vert_datum: pd.Series) -> pd.Series:
    """Honest per-row vertical CRS from the NGS ``vertDatum`` string
    (:data:`NGS_VERTICAL_DATUMS`); blank/unknown -> NA (never assumed —
    downstream vertical reconciliation must refuse NA, not guess).
    """
    s = vert_datum.astype("string").str.upper().str.replace(" ", "", regex=False)
    out = pd.Series(pd.NA, index=vert_datum.index, dtype="string")
    for name, code in NGS_VERTICAL_DATUMS.items():
        out[s.str.contains(name, na=False, regex=False)] = code
    return out


def _map_realizations_quarantine(ref_frame: pd.Series, pids: pd.Series):
    """Per-row realization -> EPSG with QUARANTINE of unmapped rows (#21).

    ``ngs_datum_to_epsg`` raises on unrecognized realization strings —
    fail-loud per DATUM by intent — but mapping a whole column through it
    made one exotic mark (e.g. a CORS ARP tagged ``NAD 83(CORS)``) zero
    out the entire source via the dispatcher catch (Mt. Rainier: 2 marks
    cost a 739-record AOI). Unmappable rows are dropped LOUDLY instead:
    returns ``(h_crs, keep_mask, skipped)`` with ``skipped`` mapping the
    realization string -> row count; callers report it in
    ``gdf.attrs['skipped']`` (surfaced as ``n_skipped`` in the dispatcher
    status). Owner decision 2026-08-13: quarantine, no silent mapping —
    a ``NAD 83(CORS)`` mapping needs its own geodesy decision first.
    """
    from groundcontrol.crs import ngs_datum_to_epsg

    mapped, keep, skipped = [], [], {}
    for v in ref_frame:
        # missing posDatum/refFrame -> pd.NA, which raises TypeError (not
        # ValueError) inside the mapper — handle it explicitly or one null
        # row still kills the source (Copilot review, PR #26)
        if pd.isna(v):
            mapped.append(pd.NA)
            keep.append(False)
            skipped["(missing)"] = skipped.get("(missing)", 0) + 1
            continue
        try:
            mapped.append(ngs_datum_to_epsg(v))
            keep.append(True)
        except ValueError:
            mapped.append(pd.NA)
            keep.append(False)
            skipped[str(v)] = skipped.get(str(v), 0) + 1
    keep = np.asarray(keep, dtype=bool)
    if skipped:
        logger.warning(
            "NGS: quarantined %d record(s) with unmapped realization(s) %s "
            "(PIDs %s); kept %d — extend crs.ngs_datum_to_epsg with an "
            "explicit mapping decision to include them",
            int((~keep).sum()), skipped, list(pids[~keep]), int(keep.sum()))
    return pd.Series(mapped, index=ref_frame.index, dtype="string"), keep, skipped


def parse_nde(records: list[dict]) -> gpd.GeoDataFrame:
    """NDE datasheet records -> schema-shaped native-frame GeoDataFrame."""
    df = pd.DataFrame(records)
    if df.empty:
        from groundcontrol import schema
        return schema.empty(crs="EPSG:6318")

    lat, lon = _num(df, "lat"), _num(df, "lon")
    ortho = _num(df, "orthoHt")
    ref_frame, frame_epoch = _frame_fields(df.get("posDatum", pd.Series(index=df.index)))
    # B7: per-row native realization CRS; unmapped realizations are
    # quarantined per-row, never allowed to kill the source (#21)
    h_crs, keep, skipped = _map_realizations_quarantine(ref_frame, df["pid"])
    if skipped:
        if not keep.any():  # EVERY row unmappable: schema-shaped empty,
            from groundcontrol import schema  # not a CRS-less frame that
            out = schema.empty(crs="EPSG:6318")  # would fail landing
            out.attrs["skipped"] = {"n": int(len(keep)), "reasons": skipped}
            return out
        df = df[keep].reset_index(drop=True)
        lat, lon, ortho = (s[keep].reset_index(drop=True)
                           for s in (lat, lon, ortho))
        ref_frame = ref_frame[keep].reset_index(drop=True)
        frame_epoch = frame_epoch[keep].reset_index(drop=True)
        h_crs = h_crs[keep].reset_index(drop=True)
    mdt = _parse_recovered(df.get("lastRecovered", pd.Series(index=df.index)))
    v_crs = _vert_crs(df.get("vertDatum", pd.Series(index=df.index)))
    # the native frame is the mark's own horizontal + its own published
    # vertical. A height on an unknown datum (LMSL, blank) has no native
    # frame and lands nowhere, as in faa.py. Every row used to be labelled
    # +5703, so transform_control re-targeted PRVD02, VIVD09 and LMSL
    # heights as if they were NAVD88.
    native_crs = (h_crs + "+" + v_crs.str.replace("EPSG:", "", regex=False))
    native_crs = native_crs.astype("string")
    no_native = native_crs.isna().to_numpy(dtype=bool)
    nat_x, nat_y, nat_h = (s.astype("float64").copy() for s in (lon, lat, ortho))
    for s in (nat_x, nat_y, nat_h):
        s[no_native] = np.nan
    consumed = {"pid", "lat", "lon", "orthoHt", "lastRecovered"}
    extras = [c for c in df.columns if c not in consumed]
    out = gpd.GeoDataFrame(
        {
            "id": df["pid"].astype("string"),
            "point_type": pd.Series(["monument"] * len(df), dtype="string"),  # TODO(D2)
            # orthoHt is the well-populated height; ellipHeight is often blank.
            # PUBLISHED orthometric heights are vertical-datum quantities and do
            # not change under horizontal realization transforms -> the B7
            # landing is horizontal-only for this path. Ellipsoidal heights are
            # NOT invariant (NADCON5 carries eht shifts; NCAT HARN->2011 moves
            # eht by -0.072 m at Casa Grande) — an ellipHeight path must
            # transform h during landing (B7b).
            "height": ortho,
            "height_datum": df.get("vertDatum", pd.Series(index=df.index)).astype("string"),
            "horizontal_crs": h_crs,
            "vertical_crs": v_crs,
            "ref_frame": ref_frame,
            "frame_epoch": frame_epoch,
            "coord_epoch": _num(df, "epoch").fillna(frame_epoch),
            "measurement_datetime": mdt,
            "measurement_epoch": decyear(mdt),
            # acc_h: netAccHz is NGS-stated circular 95% network accuracy in cm
            # (api/nde/meta; dsdata.pdf p.17) — the one directly usable value.
            # acc_v: deliberately NaN — netAccU/netAccEh describe the ELLIPSOID
            # height, and NGS publishes no network accuracy for orthometric
            # heights (our `height`); orthometric accuracy comes from
            # vertSource/order semantics, pending D3 adjudication.
            # See docs/accuracy_conventions.md (WIP). TODO(D3)
            "acc_h": _num(df, "netAccHz") / 100.0,
            "native_x": nat_x, "native_y": nat_y, "native_h": nat_h,
            "native_crs": native_crs,
            "raw": pd.Series([json.dumps({k: str(df.iloc[i][k]) for k in extras})
                              for i in range(len(df))], dtype="string", index=df.index),
        },
        # geometry values are per-row mixed-realization until the dispatcher
        # lands them (crs.land_horizontal); no single CRS is claimed here.
        geometry=gpd.points_from_xy(lon, lat),
        crs=None,
        index=df.index,
    )
    if skipped:
        out.attrs["skipped"] = {"n": int((~keep).sum()), "reasons": skipped}
    return out


def parse_opus(records: list[dict]) -> gpd.GeoDataFrame:
    """OPUS-shared records -> schema-shaped native-frame GeoDataFrame."""
    df = pd.DataFrame(records)
    if df.empty:
        from groundcontrol import schema
        return schema.empty(crs="EPSG:6318")

    lat, lon = _num(df, "lat"), _num(df, "lon")
    ortho = _num(df, "orthoHt")
    ref_frame, frame_epoch = _frame_fields(df.get("refFrame", pd.Series(index=df.index)))
    # B7 (usually all 2011); unmapped realizations quarantined per-row (#21)
    h_crs, keep, skipped = _map_realizations_quarantine(ref_frame, df["pid"])
    if skipped:
        if not keep.any():  # EVERY row unmappable: schema-shaped empty,
            from groundcontrol import schema  # not a CRS-less frame that
            out = schema.empty(crs="EPSG:6318")  # would fail landing
            out.attrs["skipped"] = {"n": int(len(keep)), "reasons": skipped}
            return out
        df = df[keep].reset_index(drop=True)
        lat, lon, ortho = (s[keep].reset_index(drop=True)
                           for s in (lat, lon, ortho))
        ref_frame = ref_frame[keep].reset_index(drop=True)
        frame_epoch = frame_epoch[keep].reset_index(drop=True)
        h_crs = h_crs[keep].reset_index(drop=True)
    mdt = pd.to_datetime(df.get("obsTimeStart"), utc=True, errors="coerce")
    consumed = {"pid", "lat", "lon", "orthoHt", "obsTimeStart"}
    extras = [c for c in df.columns if c not in consumed]
    out = gpd.GeoDataFrame(
        {
            "id": df["pid"].astype("string"),
            "point_type": pd.Series(["gnss_campaign"] * len(df),
                                    dtype="string"),  # episodic occupation; TODO(D2)
            "height": ortho,
            "height_datum": pd.Series(["NAVD88"] * len(df), dtype="string"),
            "horizontal_crs": h_crs,
            "vertical_crs": pd.Series(["EPSG:5703"] * len(df), dtype="string"),
            "ref_frame": ref_frame,
            "frame_epoch": frame_epoch,
            "coord_epoch": _num(df, "epoch").fillna(frame_epoch),
            "measurement_datetime": mdt,
            "measurement_epoch": decyear(mdt),
            # OPUS peak-to-peak = RANGE (max−min) of the 3 single-CORS baseline
            # solutions, meters (api/opus/meta) — not σ, not 95%. NGS-endorsed
            # conversion σ ≈ P2P/1.6926 (Schwarz 2006) is deferred to D3;
            # native metric carried as-is. orthoHtP2p is already geoid-padded.
            # See docs/accuracy_conventions.md (WIP). TODO(D3)
            "acc_h": pd.concat([_num(df, "latP2p"), _num(df, "lonP2p")], axis=1).max(axis=1),
            "acc_v": _num(df, "orthoHtP2p"),
            "native_x": lon, "native_y": lat, "native_h": ortho,
            "native_crs": (h_crs + "+5703").astype("string"),
            # missing values serialize as JSON null, never the string "nan":
            # raw carries load-bearing evidence here (stabilityCode) and a
            # coded field must not LOOK coded when absent (audit finding).
            # parse_nde's sibling still writes "nan" strings — deliberately
            # untouched pending a check of ngs_class blank-bucketing.
            "raw": pd.Series([json.dumps({k: (None if pd.isna(df.iloc[i][k])
                                              else str(df.iloc[i][k]))
                                          for k in extras})
                              for i in range(len(df))], dtype="string", index=df.index),
        },
        geometry=gpd.points_from_xy(lon, lat),
        crs=None,
        index=df.index,
    )
    if skipped:
        out.attrs["skipped"] = {"n": int((~keep).sum()), "reasons": skipped}
    return out


#: NGS stability code -> monument-quality tier (authoritative code book:
#: geodesy.noaa.gov/marks/descriptors.shtml). A (deep foundation / bedrock)
#: and B (massive structures, deep rods) = expected to hold; C (concrete
#: monument tops, footings, slabs) and D (driven objects, pavement, shallow
#: rods) = commonly subject to movement. Archive-wide OPUS pull (2026-08-14,
#: 50,015 CONUS marks): 49% A/B vs 50% C/D — the tier is a real split, not
#: a corner case.
_STABILITY_TIER = {"A": "A/B", "B": "A/B", "C": "C/D", "D": "C/D"}


def opus_stability_tier(gdf):
    """Per-row monument-stability tier from ``raw``: "A/B", "C/D", or NA.

    Decoded from the ``stabilityCode`` each OPUS-shared record already
    carries in ``raw`` (no refetch; owner taxonomy, 2026-08-22). Codes
    outside A-D — and rows without one, e.g. other sources — return pd.NA:
    no tier is guessed. The ``condition`` code is deliberately NOT
    consulted: its dominant value "S" is undecoded upstream (survey
    2026-08-14), so no condition-based masking until it is.
    """
    codes = expand_attributes(gdf, fields=["stabilityCode"],
                              prefix="_tier_")["_tier_stabilityCode"]
    return codes.map(_STABILITY_TIER).astype("string")


def expand_attributes(gdf, fields=None, prefix="ngs_"):
    """Lift raw datasheet JSON fields into real columns for filtering.

    Every source row keeps its full upstream record in ``raw`` (JSON string);
    systematic monument selection (e.g. isolating a calibration-range
    population by ``stamping``, or quality tiers by ``vertSource``) needs
    those fields as columns. Returns a copy of ``gdf`` with ``<prefix><field>``
    string columns (pd.NA where the field is absent, the row has no ``raw``,
    or the JSON does not parse). Numeric coercion is left to the caller —
    datasheet fields are strings with embedded blanks.

    Parameters
    ----------
    gdf : GeoDataFrame with a ``raw`` column (any source; non-JSON rows -> NA).
    fields : iterable of raw-record keys; default covers the monument
        identification + quality set used by the standard figures.
    prefix : column-name prefix guarding against schema collisions.
    """
    if fields is None:
        fields = ("name", "stamping", "monumentType", "setting", "stability",
                  "condition", "posSource", "posOrder", "vertSource",
                  "vertOrder", "ellipHeight", "geoidModel")
    out = gdf.copy()

    def _parse(r):
        if not isinstance(r, str):
            return {}
        try:
            rec = json.loads(r)
        except (TypeError, ValueError):
            return {}
        return rec if isinstance(rec, dict) else {}

    parsed = out["raw"].apply(_parse) if "raw" in out.columns else pd.Series([{}] * len(out), index=out.index)
    for f in fields:
        # object dtype + per-value str(): a numeric field must format the same
        # ("2", never "2.0") regardless of whether OTHER rows are missing it
        # (apply's dtype inference floats an int column that contains a None)
        vals = pd.Series([rec.get(f) for rec in parsed], index=out.index,
                         dtype=object)
        # json.loads accepts bare NaN — must become NA, never the string "nan"
        vals = vals.map(lambda v: (v.strip() if isinstance(v, str) else str(v))
                        if v is not None and not (isinstance(v, float)
                                                  and math.isnan(v)) else None)
        # pre-null-fix parquets serialized missing values as the literal
        # string "nan" (str(float NaN)); normalizing at the ONE reader keeps
        # old and new parquets bucketing identically (audit round 3)
        out[prefix + f] = (pd.Series(vals, index=out.index, dtype="string")
                           .replace({"": pd.NA, "nan": pd.NA}))
    return out
