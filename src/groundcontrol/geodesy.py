"""Programmatic CRS construction + datum-transform preflight (general geodesy).

Consolidated from ``lidar_tools/src/lidar_tools/geodesy.py`` (c1b9560) per
``docs/consolidation_geodesy.md`` — the general-purpose subset only. The
lidar/raster-specific pieces (EPT null-tie compound builders, GDAL raster
epoch stamping) deliberately stay in lidar_tools; groundcontrol remains
GDAL-free. Function names and signatures match the lidar_tools originals so
a future re-point is mechanical.

Two capabilities here overlap :mod:`groundcontrol.crs` by design (see the
consolidation map): :func:`preflight_vertical_transform` is the
provenance-returning superset of ``crs.get_transformer`` (grid download,
``prefer_grids``, area-of-use containment), and the UTM builders complement
``crs.transform_points`` for constructing explicit 3D target frames.
"""

from __future__ import annotations

import logging
import math
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pyproj
import pyproj.network
from pyproj import CRS, Transformer
from pyproj.aoi import AreaOfInterest
from pyproj.crs import ProjectedCRS
from pyproj.crs.coordinate_operation import UTMConversion
from pyproj.transformer import TransformerGroup

logger = logging.getLogger(__name__)
logger.addHandler(logging.NullHandler())

__all__ = [
    "DEFAULT_COORDINATE_EPOCH",
    "WGS84_G2139_EPSG",
    "NAD83_2011_EPSG",
    "WGS84_G1674_EPSG",
    "ITRF2020_EPSG",
    "ITRF2008_EPSG",
    "ITRF2014_EPSG",
    "NAD83_FAMILY_GEOGRAPHIC",
    "GEOID_GRID_HINTS",
    "OUTPUT_DATUM_BUILDERS",
    "geographic_base_epsg",
    "geoid_grid_hint",
    "utm_zone_label",
    "build_utm_realization_3d",
    "build_utm_g2139_3d",
    "build_utm_nad83_2011_3d",
    "build_utm_g1674_3d",
    "build_utm_itrf2020_3d",
    "build_utm_itrf2008_3d",
    "build_utm_itrf2014_3d",
    "build_utm_target",
    "epoch_pinned_pipeline",
    "navd88_offset",
    "write_crs_file",
    "library_versions",
    "preflight_vertical_transform",
]

#: 3DEP lidar sources are NAD83(2011), epoch-reduced to 2010.0. With no
#: coordinate epoch, PROJ evaluates a time-dependent Helmert at its
#: reference epoch. That is 2010.0 for NAD83(2011)<->ITRF2014 and
#: <->ITRF2020, so 3DEP-derived outputs on the itrf2014, itrf2020 and
#: wgs84_g2139 targets are coordinates at epoch 2010.0
#: (docs/crs_implementation.md §1). It is 1997.0 for
#: NAD83(2011)<->ITRF2008, which the itrf2008 and wgs84_g1674 targets use:
#: with no coordinate epoch those outputs are at epoch 1997.0, 0.23 m
#: horizontally from the epoch-2010.0 position at Las Vegas.
DEFAULT_COORDINATE_EPOCH = 2010.0

#: WGS 84 (G2139) geographic 2D
WGS84_G2139_EPSG = 9755
#: NAD83(2011) geographic 2D
NAD83_2011_EPSG = 6318
WGS84_G1674_EPSG = 9056
ITRF2020_EPSG = 9990
ITRF2008_EPSG = 8999
ITRF2014_EPSG = 9000

#: Geographic 2D bases of the NAD83 family (North America plate): the only
#: datums for which the 3DEP EPT null-tie treatment and the ITRF Helmert at
#: epoch 2010.0 are valid. PA11/MA11 (Pacific/Mariana plates) are
#: deliberately excluded — a North-America Helmert is the wrong
#: transformation there.
NAD83_FAMILY_GEOGRAPHIC = {
    4269,  # NAD83(1986)
    4152,  # NAD83(HARN)
    4759,  # NAD83(NSRS2007)
    6318,  # NAD83(2011)
    6783,  # NAD83(CORS96)
}

#: Survey geoid declaration -> PROJ grid-name fragment, for selecting the
#: transformation that uses the survey's production geoid model.
GEOID_GRID_HINTS = {
    "GEOID18": "g2018",
    "GEOID12B": "g2012b",
    "GEOID12A": "g2012a",
    "GEOID09": "geoid09",
    "GEOID06": "geoid06",
    "GEOID03": "geoid03",
    "GEOID99": "geoid99",
}


def geographic_base_epsg(crs_input) -> int:
    """Geographic 2D base EPSG of a declared horizontal CRS, validated as
    NAD83-family (e.g. 7131 NAD83(2011)/SP CA-3 ftUS -> 6318; 26910
    NAD83/UTM 10N -> 4269).

    Complements :func:`groundcontrol.crs.ngs_datum_to_epsg` (which maps NGS
    datum *strings*); this takes a CRS object/code and extracts + validates
    the base datum.

    Raises ``ValueError`` if the base cannot be identified or is not
    NAD83-family (including Pacific/Mariana-plate PA11/MA11 realizations).
    """
    s = str(crs_input).strip()
    crs = CRS.from_epsg(int(s)) if s.isdigit() else CRS.from_user_input(crs_input)
    base = crs.geodetic_crs
    code = base.to_epsg() if base is not None else None
    if code is not None and code not in NAD83_FAMILY_GEOGRAPHIC:
        # projected CRSs may report a 3D/other variant: try name matching
        if (base is not None and base.name.startswith("NAD83")
                and "PA11" not in base.name and "MA11" not in base.name):
            for cand in NAD83_FAMILY_GEOGRAPHIC:
                if CRS.from_epsg(cand).name == base.name:
                    return cand
    if code in NAD83_FAMILY_GEOGRAPHIC:
        return code
    raise ValueError(
        f"Declared horizontal CRS '{crs.name}' has base "
        f"'{base.name if base is not None else None}' (EPSG:{code}), which is "
        "not a supported NAD83-family (North America plate) datum. The EPT "
        "null-tie treatment and the epoch-2010.0 Helmert do not apply — "
        "handle this survey explicitly."
    )


def geoid_grid_hint(geoid_name) -> str | None:
    """PROJ grid-name fragment for a survey's declared geoid model
    (e.g. 'GEOID12B' -> 'g2012b'), or None when unknown/absent."""
    if geoid_name is None:
        return None
    key = str(geoid_name).upper().replace(" ", "")
    return GEOID_GRID_HINTS.get(key)


def utm_zone_label(utm_epsg: int) -> str:
    """UTM zone label (e.g. '10N' or '19S') for a WGS84 UTM EPSG code
    (326xx northern, 327xx southern)."""
    prefix, zone = divmod(utm_epsg, 100)
    if prefix == 326:
        return f"{zone}N"
    if prefix == 327:
        return f"{zone}S"
    raise ValueError(
        f"EPSG:{utm_epsg} is not a WGS84 UTM CRS (expected 326xx or 327xx)")


def build_utm_realization_3d(utm_epsg: int, base_epsg: int, base_name: str) -> CRS:
    """Build a 3D UTM CRS on an arbitrary geographic realization.

    UTM conversion (zone/hemisphere from ``utm_epsg``, e.g. from
    ``gdf.estimate_utm_crs().to_epsg()``) on the given geographic 2D base,
    promoted to 3D (ellipsoidal heights). Programmatic construction keeps the
    hemisphere's false northing correct — the WKT-template text substitution
    this replaced silently kept the northern false northing (0) for
    southern-hemisphere zones.
    """
    label = utm_zone_label(utm_epsg)
    zone, hemisphere = label[:-1], label[-1]
    return ProjectedCRS(
        conversion=UTMConversion(zone, hemisphere=hemisphere),
        geodetic_crs=CRS.from_epsg(base_epsg),
        name=f"{base_name} / UTM zone {label}",
    ).to_3d()


def build_utm_g2139_3d(utm_epsg: int) -> CRS:
    """3D UTM CRS on WGS 84 (G2139) (dynamic — stamp an epoch)."""
    return build_utm_realization_3d(utm_epsg, WGS84_G2139_EPSG, "WGS 84 (G2139)")


def build_utm_nad83_2011_3d(utm_epsg: int) -> CRS:
    """3D UTM CRS on static NAD83(2011) — the most native output for 3DEP
    sources: no time-dependent Helmert, no coordinate epoch; ellipsoidal
    heights on GRS 1980."""
    return build_utm_realization_3d(utm_epsg, NAD83_2011_EPSG, "NAD83(2011)")


def build_utm_g1674_3d(utm_epsg: int) -> CRS:
    """3D UTM CRS on WGS 84 (G1674) (~ITRF2008; dynamic — stamp an epoch)."""
    return build_utm_realization_3d(utm_epsg, WGS84_G1674_EPSG, "WGS 84 (G1674)")


def build_utm_itrf2020_3d(utm_epsg: int) -> CRS:
    """3D UTM CRS on ITRF2020 (dynamic — stamp an epoch)."""
    return build_utm_realization_3d(utm_epsg, ITRF2020_EPSG, "ITRF2020")


def build_utm_itrf2008_3d(utm_epsg: int) -> CRS:
    """3D UTM CRS on ITRF2008 (≡ WGS 84 (G1674) to ~cm; dynamic).

    With GDAL selecting the operation (no -ct), this target and wgs84_g1674
    give the same position for some source declarations and positions more
    than 1 m apart for others. The same holds for itrf2014 and wgs84_g2139.
    The distances below are horizontal, from a null relabel of the source,
    with no coordinate epoch and with epochs 2005.0 and 2020.0:

    - Source declared on NAD83(2011) (geographic, UTM or Pseudo-Mercator;
      NAVD88 or ellipsoidal heights): both targets get the
      NAD83(2011)<->ITRF Helmert (1.2-1.5 m) and agree to 0.1 mm.
    - Source declared on the WGS 84 ensemble without NAVD88 (EPSG:3857 in
      2D or 3D, EPSG:4979): the G1674 and G2139 targets get a null
      operation (0 m). The itrf2008 target gets the Helmert (1.2-1.5 m,
      heights 0.72-0.75 m lower) after the null NAD83(2011) to WGS 84
      operation. In gdal.Warp from EPSG:3857 the itrf2014 target is
      1.6-1.9 m from the relabel (a route through NAD27), and the itrf2020
      target is 1.3-1.5 m on GDAL 3.12.0 / PROJ 9.7.1 but 0-0.16 m on
      GDAL 3.13.3 / PROJ 9.9.0.
    - Source declared as EPSG:3857 + NAVD88 (EPSG:5703): the G1674 and
      G2139 targets get the Helmert (1.2-1.5 m). The ITRF targets are
      0.08-0.41 m from the relabel, because the top-ranked route applies
      the inverse of NAD83(HARN) to WGS 84 (3) (1.14 m, with NADCON5 and
      GEOID03 grids) before the Helmert.

    From a G1150 source (EPSG:9055 + EGM2008) the paired targets differ by
    up to 12 mm horizontally and 5 cm vertically.

    3DEP EPT data are NAD83(2011) coordinates (for older surveys, an earlier
    NAD83 realization) labelled EPSG:3857. Declared on that datum they get
    the same position on both targets; declared as labelled they do not. So
    declare the source on its true datum, or fix the operation with
    :func:`epoch_pinned_pipeline`, and do not choose between this target and
    wgs84_g1674 to work around the selection.

    Measured at Las Vegas with gdal.Warp and gdaltransform on GDAL 3.12.0 /
    PROJ 9.7.1 and on GDAL 3.13.3 / PROJ 9.9.0 (2026-12-09). The two give
    the same numbers except for the itrf2020 case above.
    """
    return build_utm_realization_3d(utm_epsg, ITRF2008_EPSG, "ITRF2008")


def build_utm_itrf2014_3d(utm_epsg: int) -> CRS:
    """3D UTM CRS on ITRF2014 (≡ WGS 84 (G2139) to ~cm; dynamic).

    For a NAD83(2011)-declared source, gives the same position as
    wgs84_g2139 to 0.1 mm. For a source declared on WGS 84 the two targets
    can differ by more than 1 m; :func:`build_utm_itrf2008_3d` gives the
    measurements.
    """
    return build_utm_realization_3d(utm_epsg, ITRF2014_EPSG, "ITRF2014")


#: Selectable output-datum realizations for an auto-built local-UTM target.
#: key -> (3D UTM builder, filename datum label). Arbitrary output CRSs
#: beyond these are still supported by passing an explicit dst_crs WKT file.
OUTPUT_DATUM_BUILDERS = {
    "wgs84_g2139": (build_utm_g2139_3d, "WGS84_G2139"),
    "nad83_2011": (build_utm_nad83_2011_3d, "NAD83_2011"),
    "wgs84_g1674": (build_utm_g1674_3d, "WGS84_G1674"),
    "itrf2020": (build_utm_itrf2020_3d, "ITRF2020"),
    "itrf2008": (build_utm_itrf2008_3d, "ITRF2008"),
    "itrf2014": (build_utm_itrf2014_3d, "ITRF2014"),
}


def is_wgs84_ensemble(crs) -> bool:
    """True when the CRS's geodetic datum is the WGS 84 ENSEMBLE — the
    ~2 m-ambiguity umbrella over Transit..G2296 that EPSG:326xx/327xx and
    EPSG:4326 carry. An ensemble is not a realization: transforms to it
    are member-agnostic (PROJ's best CONUS candidate routes through
    NAD83(HARN) + a GEOID99 grid (us_noaa_g1999u*.tif) at 1.14 m
    accuracy, measured 2026-08-30) and heights against it are ambiguous
    by construction."""
    crs = CRS.from_user_input(crs)
    d = crs.datum
    if d is None:
        return False
    n = (d.name or "").lower()
    if "ensemble" in n:
        # Only WGS 84's ensemble. ETRS89 (66 CRSs) and GR96 (32) are also
        # EPSG datum ensembles, but their intra-ensemble ambiguity is
        # ~0.1 m while their offset from ITRF2014 is decimetres-and-
        # growing (0.76 m at Berlin, epoch 2020) — "ambiguous" does not
        # license a rebase to ITRF.
        return "world geodetic system 1984" in n or "wgs" in n
    # GeoTIFF/WKT1 round-trips drop the ENSEMBLE node (rasterio-written
    # EPSG:32610 reads back as plain 'World Geodetic System 1984'): a
    # bare WGS 84 datum with no realization suffix IS the ensemble
    # semantically; realized members carry it ('... 1984 (G2139)').
    return n in ("world geodetic system 1984", "wgs 84", "wgs_1984",
                 "wgs84")


#: --vdatum "ellipsoid:<realization>" tokens -> (geographic base EPSG,
#: base name): the escape hatch for WGS84-ensemble products whose heights
#: are really realization-specific ellipsoidal (SETSM EarthDEM/ArcticDEM/
#: REMA, Vantor Precision3D). Applied by rebasing the product's OWN map
#: projection onto the realized base (works for UTM and the polar
#: stereographic grids alike).
ELLIPSOID_REALIZATIONS = {
    "itrf2020": (ITRF2020_EPSG, "ITRF2020"),
    "itrf2014": (ITRF2014_EPSG, "ITRF2014"),
    "itrf2008": (ITRF2008_EPSG, "ITRF2008"),
    "g2139": (WGS84_G2139_EPSG, "WGS 84 (G2139)"),
    "g1674": (WGS84_G1674_EPSG, "WGS 84 (G1674)"),
}


def rebase_projection_3d(horizontal, base_epsg: int, base_name: str) -> CRS:
    """The product's own map projection rebuilt on a REALIZED geographic
    base, promoted to 3D (ellipsoidal heights) — the general form behind
    the ``ellipsoid:<realization>`` tokens. ``horizontal``: a 2D projected
    CRS (any conversion: UTM, the NSIDC/Antarctic polar stereographic
    grids, ...) or a 2D geographic CRS (rebased directly)."""
    h = CRS.from_user_input(horizontal)
    base = CRS.from_epsg(base_epsg)
    if h.is_geographic:
        return base.to_3d()
    if not h.is_projected or h.coordinate_operation is None:
        raise ValueError(
            f"rebase_projection_3d: '{h.name}' is not a plain projected "
            "or geographic 2D CRS")
    return ProjectedCRS(
        conversion=h.coordinate_operation,
        geodetic_crs=base,
        # without this, pyproj substitutes its default metre Cartesian CS
        # and a ftUS grid (six BLM/WGS84-ensemble codes) rebases to metres
        # while the name still says "(US survey foot)" — 3.28x
        cartesian_cs=h.coordinate_system,
        name=f"{base_name} / {h.coordinate_operation.name}",
    ).to_3d()


def rebase_projection_2d(horizontal, base_epsg: int, base_name: str) -> CRS:
    """2D companion to :func:`rebase_projection_3d`: the product's own map
    projection (or geographic graticule) on a realized base, kept 2D — the
    horizontal member for a compound with an orthometric vertical
    (COP30: EGM2008 heights on an ensemble EPSG:4326 grid)."""
    h = CRS.from_user_input(horizontal)
    base = CRS.from_epsg(base_epsg)
    if h.is_geographic:
        return base
    if not h.is_projected or h.coordinate_operation is None:
        raise ValueError(
            f"rebase_projection_2d: '{h.name}' is not a plain projected "
            "or geographic 2D CRS")
    return ProjectedCRS(
        conversion=h.coordinate_operation,
        geodetic_crs=base,
        # keep the source Cartesian CS (units) — see rebase_projection_3d
        cartesian_cs=h.coordinate_system,
        name=f"{base_name} / {h.coordinate_operation.name}",
    )


def with_vdatum(horizontal, vdatum: str) -> CRS:
    """Attach a vertical datum to a 2D horizontal CRS -> a full 3D target.

    The CLI's ``--vdatum`` resolver (owner 2026-08-31): most products ship
    a bare 2D projected CRS (``EPSG:32610``, "NAD83(2011) / UTM zone 10N")
    and the height datum lives only in the product report — this builds the
    unambiguous 3D frame from the two pieces instead of making the user
    hand-write compound strings or WKT.

    ``horizontal``: any pyproj-resolvable strictly-2D geographic/projected
    CRS. A 3D, compound, vertical-only, or geocentric input is refused —
    it already declares (or cannot take) a height axis.
    ``vdatum``: the literal ``"ellipsoid"`` -> the horizontal datum's own
    ellipsoidal height (``CRS.to_3d()``); ``"ellipsoid:<realization>"``
    (:data:`ELLIPSOID_REALIZATIONS`: itrf2020/itrf2014/itrf2008/g2139/
    g1674) -> the same UTM conversion rebuilt on that realized base — the
    REQUIRED form when the horizontal datum is the WGS 84 ENSEMBLE
    (:func:`is_wgs84_ensemble`), which is refused bare: the ensemble is
    ~2 m of deliberate ambiguity, and every transform to it inherits a
    meter-class member-agnostic chain. Anything else must resolve to a
    pyproj VERTICAL CRS (``"EPSG:5703"``, ``"NAVD88 height"``,
    ``"EPSG:3855"`` EGM2008, ...) -> the compound horizontal + vertical
    (also refused on an ensemble horizontal — the horizontal legs carry
    the same chain). Anything else raises — never a guess. A geoid MODEL
    name ("GEOID18", "G1764") is not a CRS; pass the vertical CRS it
    realizes.
    """
    h = CRS.from_user_input(horizontal)
    dirs = [a.direction.lower() for a in h.axis_info]
    strictly_2d = (not h.is_compound and not h.is_vertical
                   and not h.is_geocentric and len(dirs) == 2
                   and not any(d in ("up", "down") for d in dirs))
    if not strictly_2d:
        raise ValueError(
            f"with_vdatum: horizontal CRS '{h.name}' is not a plain 2D "
            "horizontal CRS — it already declares (or cannot take) a "
            "height axis; pass the full 3D frame as target_crs instead")
    spec = vdatum.strip().lower()
    _vr = spec.rsplit(":", 1) if ":" in spec else None
    if (_vr is not None and not spec.startswith("ellipsoid")
            and _vr[1] in ELLIPSOID_REALIZATIONS):
        # "<vertical>:<realization>" — an orthometric vertical on a
        # REBASED horizontal (COP30's EGM2008 heights on an ensemble
        # EPSG:4326 grid): the realization disambiguates the horizontal
        # legs; the vertical is datum-defined regardless. A plain
        # "EPSG:5703" also contains a colon: the branch keys on the
        # right-hand part being a KNOWN realization token.
        vpart, token = vdatum.strip().rsplit(":", 1)
        token = token.lower()
        if not is_wgs84_ensemble(h):
            raise ValueError(
                f"with_vdatum: '{vdatum}' re-bases an ensemble "
                f"horizontal, but '{h.name}' already names a realization "
                f"— use plain {vpart!r}")
        base_epsg, base_name = ELLIPSOID_REALIZATIONS[token]
        h2 = rebase_projection_2d(h, base_epsg, base_name)
        try:
            v = CRS.from_user_input(vpart)
        except Exception as e:
            raise ValueError(
                f"with_vdatum: {vpart!r} does not resolve as a CRS "
                f"({e})") from e
        if not v.is_vertical:
            raise ValueError(
                f"with_vdatum: {vpart!r} resolves to '{v.name}', which "
                "is not a vertical CRS")
        from pyproj.crs import CompoundCRS
        return CompoundCRS(name=f"{h2.name} + {v.name}",
                           components=[h2, v])
    if spec.startswith("ellipsoid:"):
        token = spec.split(":", 1)[1]
        if token not in ELLIPSOID_REALIZATIONS:
            raise ValueError(
                f"with_vdatum: unknown realization {token!r}; choose one "
                f"of {sorted(ELLIPSOID_REALIZATIONS)} (or pass the full "
                "3D frame as target_crs)")
        if not is_wgs84_ensemble(h):
            raise ValueError(
                f"with_vdatum: 'ellipsoid:{token}' re-bases an ensemble "
                f"horizontal, but '{h.name}' already names a realization "
                "— use plain 'ellipsoid', or pass target_crs to change "
                "the frame deliberately")
        base_epsg, base_name = ELLIPSOID_REALIZATIONS[token]
        return rebase_projection_3d(h, base_epsg, base_name)
    if spec == "ellipsoid":
        if is_wgs84_ensemble(h):
            raise ValueError(
                f"with_vdatum: '{h.name}' sits on the WGS 84 ENSEMBLE — "
                "~2 m of deliberate ambiguity, not a realization, and for "
                "ELLIPSOIDAL heights the realization IS the height datum; "
                "a bare 'ellipsoid' would silently accept a meter-class "
                "member-agnostic transform chain. State the realization "
                "the heights are actually on: 'ellipsoid:itrf2014' (SETSM "
                "EarthDEM/ArcticDEM/REMA and most modern satellite "
                "photogrammetry), 'ellipsoid:itrf2020', 'ellipsoid:g2139' "
                "— or pass the full 3D frame as target_crs")
        return h.to_3d()
    try:
        v = CRS.from_user_input(vdatum)
    except Exception as e:
        hint = ""
        if spec.startswith("ellipsoid"):
            # "ellipsoidal", "ellipsoid-itrf2014", ...: before the vertical
            # was resolved ahead of the ensemble fallback, these recursed
            # forever appending ':itrf2014'
            hint = (" — did you mean the literal 'ellipsoid' or "
                    "'ellipsoid:<realization>' "
                    f"({'/'.join(sorted(ELLIPSOID_REALIZATIONS))})?")
        raise ValueError(
            f"with_vdatum: {vdatum!r} is not 'ellipsoid' and does not "
            f"resolve as a CRS ({e}). Pass a VERTICAL CRS (e.g. EPSG:5703 "
            "for NAVD88, EPSG:3855 for EGM2008); a geoid model name is "
            f"not a CRS{hint}") from e
    if not v.is_vertical:
        raise ValueError(
            f"with_vdatum: {vdatum!r} resolves to '{v.name}', which is not "
            "a vertical CRS — heights need a gravity-related or "
            "ellipsoidal vertical member (e.g. EPSG:5703, EPSG:3855, or "
            "the literal 'ellipsoid')")
    if is_wgs84_ensemble(h):
        # an ORTHOMETRIC vertical on an ensemble grid (owner 2026-08-30,
        # EGM2008 COP30 derivative): the heights are datum-defined by the
        # vertical whichever WGS84 member the grid sits on — the
        # realization only cleans OUR horizontal transform legs, which is
        # not information the user has. Pick the modern realization,
        # loudly, instead of refusing.
        logger.warning(
            "with_vdatum: horizontal '%s' is the WGS 84 ensemble; using "
            "ITRF2014 for the transform legs ('%s:itrf2014') — heights "
            "are %s regardless of the WGS84 member", h.name, vdatum,
            vdatum)
        return with_vdatum(h, f"{vdatum.strip()}:itrf2014")
    from pyproj.crs import CompoundCRS
    return CompoundCRS(name=f"{h.name} + {v.name}", components=[h, v])


def _height_operation_exists(geodetic_2d: CRS, vertical: CRS,
                             aoi: AreaOfInterest) -> bool:
    """True when PROJ has a non-ballpark operation from ellipsoidal heights
    on ``geodetic_2d`` to ``vertical`` heights over ``aoi``: one it can
    run, or one whose only problem is grid files that PROJ can download
    (each has a URL). EPSG's ``WGS 84 to MSL height (1)``, for example,
    needs an EGM2008 grid that PROJ does not distribute, so it does not
    count."""
    from pyproj.crs import CompoundCRS
    compound = CompoundCRS(name=f"{geodetic_2d.name} + {vertical.name}",
                           components=[geodetic_2d, vertical])
    try:
        tg = TransformerGroup(geodetic_2d.to_3d(), compound, always_xy=True,
                              area_of_interest=aoi, allow_ballpark=False)
    except pyproj.exceptions.ProjError:
        return False
    if tg.transformers:
        return True
    return any(op.grids and all(g.available or g.url for g in op.grids)
               for op in tg.unavailable_operations)


def local_vertical_crs(geodetic_2d, aoi_bounds) -> list[tuple[str, str]]:
    """Gravity-related vertical CRSs that PROJ can relate to ellipsoidal
    heights on ``geodetic_2d`` over ``aoi_bounds`` (west, south, east,
    north, degrees), as ``("EPSG:<code>", name)`` pairs.

    EPSG vertical CRSs whose area of use spans 180° of longitude or more
    (EGM96, EGM2008, MSL) are left out: they are defined almost
    everywhere and say nothing about the datum of a regional product.
    Depth CRSs and deprecated codes are left out too.
    """
    from pyproj.database import query_crs_info
    from pyproj.enums import PJType

    geodetic_2d = CRS.from_user_input(geodetic_2d)
    w, s, e, n = aoi_bounds
    aoi = AreaOfInterest(w, s, e, n)
    found = []
    for info in query_crs_info(auth_name="EPSG", pj_types=PJType.VERTICAL_CRS,
                               area_of_interest=aoi, contains=True,
                               allow_deprecated=False):
        a = info.area_of_use
        if a is None:
            continue
        span = a.east - a.west if a.east > a.west else a.east + 360 - a.west
        if span >= 180:
            continue
        v = CRS.from_epsg(int(info.code))
        if any(ax.direction.lower() == "down" for ax in v.axis_info):
            continue
        if _height_operation_exists(geodetic_2d, v, aoi):
            found.append((f"EPSG:{info.code}", info.name))
    return found


def check_vertical_reachable(target, aoi_bounds, *, label=None) -> None:
    """Raise ``ValueError`` when PROJ cannot relate the gravity-related
    heights of ``target`` to ellipsoidal heights over ``aoi_bounds``
    (west, south, east, north, degrees).

    Control heights reach a product's frame through such an operation. A
    vertical CRS used outside the region where it is defined has none
    (NAVD88 in Hawaii or Puerto Rico), and a target built on it would
    compare control in another height datum, or with no geoid step, as if
    it were on the target datum. The error lists the regional vertical
    CRSs that PROJ can use over ``aoi_bounds``
    (:func:`local_vertical_crs`). A target with no gravity-related
    vertical (ellipsoidal heights) passes.
    """
    target = CRS.from_user_input(target)
    vertical = next((c for c in (target.sub_crs_list or [])
                     if c.is_vertical), None)
    if vertical is None:
        return
    horizontal = next(c for c in target.sub_crs_list if not c.is_vertical)
    geodetic_2d = horizontal.geodetic_crs
    w, s, e, n = aoi_bounds
    if _height_operation_exists(geodetic_2d, vertical,
                                AreaOfInterest(w, s, e, n)):
        return
    local = local_vertical_crs(geodetic_2d, aoi_bounds)
    where = f"longitude {w:.2f} to {e:.2f}, latitude {s:.2f} to {n:.2f}"
    if local:
        alt = ("Vertical CRSs PROJ can use here: "
               + ", ".join(f"{c} ({nm})" for c, nm in local)
               + ". If the product's heights are on one of them, pass it "
               "instead.")
    else:
        alt = ("EPSG defines no regional vertical CRS that PROJ can use "
               "here; pass the product's full 3D frame with --target-crs.")
    raise ValueError(
        f"{label or vertical.name}: PROJ has no operation between "
        f"{vertical.name} and ellipsoidal heights on {geodetic_2d.name} "
        f"over the product ({where}), so control heights cannot be placed "
        f"on {vertical.name} there. {alt}")


def build_utm_target(utm_epsg: int, output_datum: str = "wgs84_g2139") -> tuple[CRS, str]:
    """Auto-target 3D UTM CRS and its canonical WKT basename for a UTM zone
    and a selectable output datum realization.

    Returns the 3D UTM CRS and a basename like 'UTM_10N_NAD83_2011_3D.wkt'
    (caller joins it with the run directory).
    """
    try:
        builder, label = OUTPUT_DATUM_BUILDERS[output_datum]
    except KeyError:
        raise ValueError(
            f"Unknown output_datum '{output_datum}'; choose from "
            f"{sorted(OUTPUT_DATUM_BUILDERS)} or pass an explicit dst_crs WKT file.")
    return builder(utm_epsg), f"UTM_{utm_zone_label(utm_epsg)}_{label}_3D.wkt"


def epoch_pinned_pipeline(src_crs, dst_crs, coord_epoch: float,
                          aoi_bounds=None, require_substrings=()) -> str:
    """Resolve ONE explicit PROJ pipeline with the target coordinate epoch
    baked in (``projinfo --t_epoch``), for enforcement via gdalwarp ``-ct``.

    With GDAL selecting the operation, the result changes with the source
    declaration and the target, with or without ``-t_coord_epoch``: some
    pairs get a null operation and some a second Helmert
    (:func:`build_utm_itrf2008_3d` gives the measurements). An explicit
    pipeline pins one operation for the warp and records it.

    The pinned pipeline is projinfo's top-ranked operation for the CRSs as
    declared, so it does not correct a source declared on the wrong datum.
    At Las Vegas on PROJ 9.9.0, EPSG:3857 + NAVD88 to an ITRF2008 UTM target
    pins two Helmerts and the GEOID03 grid, and 3D EPSG:3857 to a G1674 UTM
    target pins no Helmert; Pseudo-Mercator on NAD83(2011) + NAVD88 pins
    one Helmert and ``us_noaa_g2018u0.tif`` on both targets (2026-12-11).
    Declare the source on its true datum, and name the expected grid in
    ``require_substrings`` so that another route raises.

    projinfo emits the operation with ``+proj=set +v_4=<epoch>`` bookends,
    so the time-dependent Helmert is evaluated at the requested epoch
    without 4D input — usable as a static ``-ct`` string and recordable as
    provenance.

    This is groundcontrol's only subprocess call: ``projinfo`` ships with
    PROJ builds (conda ``proj`` package; system PROJ). pip-wheel-only envs
    may lack the CLI — this fails loud with a clear error rather than
    guessing a pipeline.

    Parameters
    ----------
    src_crs, dst_crs
        CRS object, WKT string, or path to a WKT file.
    coord_epoch
        Target coordinate epoch (decimal year).
    aoi_bounds
        Optional (west, south, east, north) degrees — passed as ``--bbox``
        so area-appropriate operations rank first.
    require_substrings
        Substrings that MUST appear in the selected pipeline (e.g.
        ``["+proj=helmert", "vgridshift"]``) — fail loud on a null or
        wrong-geoid route instead of producing silently shifted rasters.
    """
    def _wkt(c):
        if isinstance(c, CRS):
            return c.to_wkt()
        p = Path(str(c))
        if p.exists():
            return p.read_text()
        return str(c)

    exe = Path(sys.executable).parent / "projinfo"
    projinfo = str(exe) if exe.exists() else shutil.which("projinfo")
    if projinfo is None:
        raise RuntimeError(
            "projinfo executable not found (ships with PROJ builds, e.g. the "
            "conda-forge 'proj' package); cannot resolve an explicit pipeline")
    cmd = [projinfo, "-s", _wkt(src_crs), "-t", _wkt(dst_crs),
           "--t_epoch", str(coord_epoch), "--hide-ballpark",
           "--spatial-test", "intersects", "-o", "PROJ", "--single-line"]
    if aoi_bounds is not None:
        w, s, e, n = aoi_bounds
        cmd += ["--bbox", f"{w},{s},{e},{n}"]
    try:
        out = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
    except subprocess.TimeoutExpired as e:
        raise RuntimeError(
            f"projinfo did not finish within 60 s for {src_crs!r} -> "
            f"{dst_crs!r}; check the CRS inputs and the PROJ installation"
        ) from e
    if out.returncode != 0:
        raise RuntimeError(f"projinfo failed: {out.stderr[-500:]}")
    pipelines = [ln.strip() for ln in out.stdout.splitlines()
                 if ln.strip().startswith("+proj=pipeline")]
    if not pipelines:
        raise RuntimeError(
            f"projinfo returned no pipeline for {coord_epoch=}: "
            f"{out.stdout[-500:]}")
    pipe = pipelines[0]
    # projinfo echoes the epoch with its own formatting — compare numerically,
    # not as a formatted substring (a ':g' tag spuriously rejects e.g. 2020.15625)
    epoch_match = re.search(r"\+proj=set \+v_4=([0-9.]+)", pipe)
    missing = []
    if epoch_match is None or abs(float(epoch_match.group(1)) - float(coord_epoch)) > 1e-6:
        missing.append(f"+proj=set +v_4={coord_epoch}")
    missing += [s for s in require_substrings if s not in pipe]
    if missing:
        raise RuntimeError(
            f"selected pipeline lacks required component(s) {missing}: {pipe}")
    return pipe


def navd88_offset(lon: float, lat: float) -> float:
    """Local NAVD88-to-NAD83(2011)-ellipsoidal offset N (meters): the
    ellipsoidal height of the zero-orthometric surface. N is -28.18 at Las
    Vegas and -12.96 at Leadville, CO. The GEOID18 grid
    (us_noaa_g2018u0.tif), which extends offshore to 24-58°N, 130-60°W,
    spans -50.7 to +3.3. Used as the expected signature of an
    already-ellipsoidal source in a vertical datum check. Requires the geoid
    grid (verify with the preflight first).
    """
    t = Transformer.from_crs("EPSG:6318+5703", "EPSG:6319", always_xy=True,
                             allow_ballpark=False)
    h = float(t.transform(lon, lat, 0.0, errcheck=True)[2])
    if not math.isfinite(h):
        # belt over errcheck: a missing geoid grid must never read as N = 0
        # (that asserts geoid == ellipsoid — the exact silent fallback the
        # preflight exists to prevent)
        raise RuntimeError(
            "navd88_offset: geoid grid unavailable (install proj-data or set "
            "PROJ_NETWORK=ON); refusing to return a fake 0.0 offset")
    return h


def write_crs_file(crs: CRS, outfn: str | Path) -> str:
    """Write a CRS definition as pretty WKT2:2019 (provenance sidecar for the
    exact CRS used). Returns the filename, usable as a gdal/PDAL SRS argument.
    """
    outfn = Path(outfn)
    logger.info("writing CRS definition to %s", outfn)
    outfn.write_text(crs.to_wkt(version="WKT2_2019", pretty=True))
    return str(outfn)


def library_versions() -> dict:
    """Versions of the geodesy-relevant libraries, for provenance metadata.

    The ``gdal`` key is present only when the GDAL Python bindings are
    importable — groundcontrol itself does not depend on them.
    """
    versions = {
        "proj": pyproj.proj_version_str,
        "pyproj": pyproj.__version__,
        "proj_data_dir": pyproj.datadir.get_data_dir(),
    }
    try:  # optional: report it when the env has GDAL (lidar_tools parity)
        from osgeo import gdal
        versions["gdal"] = gdal.__version__
    except ImportError:
        pass
    return versions


def preflight_vertical_transform(
    src_crs: CRS | str,
    dst_crs: CRS | str,
    download: bool = True,
    aoi_bounds: tuple = None,
    prefer_grids: str = None,
) -> dict:
    """Verify PROJ can rigorously transform src_crs -> dst_crs before compute.

    The provenance-returning superset of
    :func:`groundcontrol.crs.get_transformer` (same fail-loud
    ``TransformerGroup``/``allow_ballpark=False`` core; see
    ``docs/consolidation_geodesy.md``): adds missing-grid auto-download,
    ``prefer_grids`` selection, an AOI area-of-use containment assert, and
    returns a provenance dict instead of a Transformer. Despite the
    historical name it validates the full 3D path, not only the vertical.

    With required datum-shift grids missing (e.g. GEOID18 us_noaa_g2018u0.tif)
    and PROJ networking off, a warp can silently fall back to a null vertical
    transformation, leaving heights wrong by the geoid undulation (~31 m in
    CONUS) with no error. Run this first: if the best transformation is
    unavailable, it tries to download the missing grids (when networking is
    enabled), then raises rather than continuing toward a silently wrong
    product.

    Parameters
    ----------
    src_crs, dst_crs
        Source/target CRS (anything pyproj accepts).
    download
        Attempt to download missing grids to the PROJ user data directory
        when pyproj networking is enabled, by default True.
    aoi_bounds
        (west, south, east, north) degrees. Scopes transformation selection
        to the AOI and asserts the selected operation's area-of-use contains
        it — without this, the accuracy-ranked best operation can belong to
        another region (e.g. a CONUS geoid grid selected for a Puerto
        Rico/Alaska AOI), then applied out-of-area when enforced via -ct.
    prefer_grids
        Substring (e.g. 'g2012b') selecting the first available
        transformation whose pipeline uses a matching grid — for honoring a
        survey's production geoid model instead of PROJ's default ranking.

    Returns
    -------
    dict
        Provenance record: selected transformation description, PROJ
        pipeline, grids used, and stated accuracy.
    """
    src_crs = CRS.from_user_input(src_crs)
    dst_crs = CRS.from_user_input(dst_crs)
    aoi = (
        AreaOfInterest(
            west_lon_degree=aoi_bounds[0],
            south_lat_degree=aoi_bounds[1],
            east_lon_degree=aoi_bounds[2],
            north_lat_degree=aoi_bounds[3],
        )
        if aoi_bounds is not None
        else None
    )

    def make_group():
        # ballpark operations are the silent-fallback failure mode this
        # preflight exists to prevent: never consider them
        return TransformerGroup(
            src_crs,
            dst_crs,
            always_xy=True,
            area_of_interest=aoi,
            allow_ballpark=False,
        )

    group = make_group()
    if not group.best_available and download and pyproj.network.is_network_enabled():
        logger.info(
            "best available transformation requires datum-shift grids; "
            "downloading to the PROJ user-writable data directory")
        group.download_grids(verbose=True)
        group = make_group()
    if not group.best_available or not group.transformers:
        missing = sorted(
            {
                grid.short_name or grid.full_name
                for op in group.unavailable_operations
                for grid in op.grids
                if not grid.available
            }
        )
        aoi_note = (
            f" within the AOI {aoi_bounds} (no non-ballpark operation covers "
            "its area of use)" if aoi_bounds is not None else "")
        grid_note = (
            f": missing datum-shift grids {missing}. Install them (e.g. "
            "'pyproj sync --file <grid>' or the conda-forge proj-data "
            "package) or set PROJ_NETWORK=ON to allow on-demand grid "
            "download" if missing else
            " (no candidate operation at all — check that the source and "
            "target CRS are correct and share a documented datum tie)")
        raise RuntimeError(
            f"PROJ cannot rigorously transform '{src_crs.name}' -> "
            f"'{dst_crs.name}'{aoi_note}{grid_note}. Refusing to "
            "continue: a silent fallback would leave output heights wrong by "
            "the geoid undulation (~31 m in CONUS).")
    best = group.transformers[0]
    if prefer_grids is not None:
        matching = [
            t for t in group.transformers if prefer_grids in (t.definition or "")
        ]
        if not matching:
            raise RuntimeError(
                f"No available transformation '{src_crs.name}' -> "
                f"'{dst_crs.name}' uses a grid matching '{prefer_grids}' "
                f"(candidates: {[t.description for t in group.transformers[:5]]})")
        best = matching[0]
    # never enforce a pipeline outside its stated validity area
    if aoi_bounds is not None and best.area_of_use is not None:
        a = best.area_of_use
        west, south, east, north = aoi_bounds

        def lon_in(lon):
            # areas of use spanning the antimeridian (e.g. CONUS+Alaska)
            # have west > east
            if a.west <= a.east:
                return a.west <= lon <= a.east
            return lon >= a.west or lon <= a.east

        if not (
            a.south <= south and north <= a.north and lon_in(west) and lon_in(east)
        ):
            raise RuntimeError(
                f"Selected transformation '{best.description}' has area of use "
                f"'{a.name}' ({a.bounds}), which does not contain the AOI "
                f"{aoi_bounds}. Refusing to enforce an out-of-area pipeline.")
    definition = best.definition or ""
    grids = sorted(
        {name for match in re.findall(r"grids=(\S+)", definition)
         for name in match.split(",")})
    logger.info(
        "transform preflight OK: '%s' -> '%s' via %s (accuracy %s m, grids %s)",
        src_crs.name, dst_crs.name, best.description, best.accuracy,
        grids or "none")
    return {
        "source_crs": src_crs.name,
        "target_crs": dst_crs.name,
        "description": best.description,
        "proj_pipeline": definition,
        "grids": grids,
        "accuracy_m": best.accuracy,
        "area_of_use": best.area_of_use.name if best.area_of_use else None,
    }
