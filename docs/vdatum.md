# Vertical datum field guide

`groundcontrol-assess --vdatum` joins a stated vertical datum to a product's
own 2D horizontal CRS to build the unambiguous 3D target frame. A 2D CRS is
never trusted for heights (it says nothing about them), and for ELLIPSOIDAL
heights the **WGS 84 ensemble** (`EPSG:326xx`/`327xx`, `EPSG:4326`) is
refused outright: it is ~2 m of deliberate ambiguity spanning realizations
from Transit to G2296, PROJ's best transform chains to it are meter-class
and member-agnostic — and for ellipsoidal heights the realization IS the
height datum, so state what the heights are actually on. An ORTHOMETRIC
vertical on an ensemble grid (`--vdatum EPSG:3855` on a COP30 derivative)
is different: the vertical defines the heights whichever member the grid
sits on, so the horizontal is rebased to ITRF2014 automatically, with a
logged note. This page records what that is for
common products, with the evidence.

## Presets

One preset per product **line**; strip-vs-mosaic and version nuances are
registration questions, recorded in the notes and the sections below (the
frame token is the same either way today — the printed note tells you what
the preset does and does not claim).

| `--vdatum` | resolves to | rationale |
|---|---|---|
| `3dep` | `EPSG:5703` | USGS 3DEP lidar as delivered: NAVD88 orthometric (PROJ's transform chain currently uses GEOID18 in CONUS and GEOID12B in Alaska). CONUS and Alaska only: see "Outside CONUS and Alaska" below |
| `cop30` | `EPSG:3855:itrf2014` | Copernicus GLO-30/90: EGM2008 heights on an ensemble-labeled grid, rebased to ITRF2014 for the horizontal legs |
| `srtm` | `EPSG:5773:itrf2014` | SRTM v3 (SRTMGL1/GL3): the user guide (2015, §2.1.4) gives heights "referenced to the WGS84/EGM96 geoid" and names no WGS 84 realization, so the grid is rebased to ITRF2014 as for `cop30`. Not for SRTM DEMs converted to ellipsoidal heights, such as OpenTopography's SRTM GL1 Ellipsoidal |
| `nasadem` | `EPSG:5773:itrf2014` | NASADEM_HGT: the user guide (§3) puts the void-filled integer heights (`hgt`) on the EGM96 geoid and the SRTM-only floating-point heights on the WGS84 ellipsoid. The preset is for `hgt` only |
| `precision3d` | `ellipsoid:g1674` | Vantor states WGS84 G1674 explicitly for Precision3D products; G1674 is aligned to ITRF2008 @ epoch 2005.0 |
| `earthdem` | `ellipsoid:itrf2014` | see below — **unregistered** at every level; expect meters-level vertical bias, coregistration still required |
| `arcticdem` | `ellipsoid:itrf2014` | strips unregistered (~4 m absolute, PGC's figure); mosaic v4.1 anchored to GrIMP v2 (→ IS2/ITRF2014) over Greenland, **Copernicus GLO-30 elsewhere** |
| `rema` | `ellipsoid:itrf2014` | strips unregistered; mosaic v2 aligned to ICESat-2 ATL06 (ITRF2014, ~2019–2021) |

`ellipsoid:<realization>` rebuilds the product's own map projection (UTM or
the polar stereographic grids) on the realized geographic base;
`<vertical>:<realization>` does the same for an orthometric vertical
(`EPSG:3855:itrf2014` = EGM2008 heights on an ITRF2014-rebased grid) —
the two general mechanisms behind every preset.

## Outside CONUS and Alaska

The USGS Lidar Base Specification (2025 rev. A, section
[Datums](https://www.usgs.gov/core-science-systems/ngp/ss/lidar-base-specification-data-processing-and-handling-requirements#datums))
names NAVD88 with GEOID18 for CONUS. For Alaska, Hawaii, Puerto Rico, the
US Virgin Islands, Guam, the Northern Mariana Islands and American Samoa,
it says the horizontal and vertical datums, ellipsoids and geoids are
agreed for each project before data collection, so the delivered datum
there has to come from the project's metadata.

PROJ has NAVD88 operations in CONUS (GEOID18) and Alaska (GEOID12B) only.
`--vdatum` therefore checks that PROJ can relate the stated vertical to
ellipsoidal heights over the product's footprint, and stops with an error
when it cannot. The error lists the regional vertical CRSs that PROJ can
use there:

| region | vertical CRS | geoid grid |
|---|---|---|
| Puerto Rico | `EPSG:6641` PRVD02 | GEOID18 |
| US Virgin Islands | `EPSG:6642` VIVD09 | GEOID18 |
| Guam | `EPSG:6644` GUVD04 | GEOID12B |
| Northern Mariana Islands | `EPSG:6640` NMVD03 | GEOID12B |
| American Samoa | `EPSG:6643` ASVD02 | GEOID12B |
| Hawaii | none in EPSG | — |

For Hawaii, pass the product's full 3D frame with `--target-crs`. The check
applies to every `--vdatum` vertical, not only `3dep`: EGM96 and EGM2008
pass anywhere.

With a regional vertical CRS as the target, NGS marks published on that
datum keep their heights. Control labelled NAVD88 (FAA runway points, OPUS
solutions) and marks on local mean sea level get no height there, because
PROJ has no operation from them to the regional datum. In Guam, the
Northern Mariana Islands, American Samoa and Hawaii, NGS and FAA control
also stop at landing: the default landing frame, `EPSG:6318`, has no
operation to NAD83(MA11) or NAD83(PA11).

## Plain NAD83 (EPSG:4269)

The two USGS 3DEP seamless tiles checked on 2026-12-10,
`USGS_13_n34w085` (1/3 arc-second) and `USGS_1_n37w116` (1 arc-second),
carry a 2D `EPSG:4269` ("NAD83") CRS, and their metadata gives the
horizontal datum only as "North American Datum of 1983". The metadata
abstract says the seamless data "are processed to a common coordinate
system" in conformance with NAD 83. The
[seamless DEM specification](https://pubs.usgs.gov/tm/11b9/tm11B9.pdf)
(TM 11-B9, 2017, section "Spatial Reference System";
[Wayback copy](https://web.archive.org/web/20261118234238/https://pubs.usgs.gov/tm/11b9/tm11B9.pdf))
says that as realizations of datum and geoid models are updated, "these
references will differ across component collections within the overall
seamless DEM products", and that the metadata "shall identify the datum
realization and specific geoid model for each tile". The metadata of the
two tiles does not.

PROJ reads `EPSG:4269` as NAD83(1986), so control, landed on NAD83(2011),
is moved by the NADCON5 shift between the two (PROJ 9.7.1, 2026-12-10):
0.07 m at Boston, 0.24 m at Atlanta, 0.41 m at Las Vegas, 0.82 m at
Anchorage and 0.84 m at San Francisco. Heights do not change.
`groundcontrol-assess` keeps the label and prints a warning with the shift
at the products' center. If you know the realization of the source data,
pass the full frame with `--target-crs` (for NAD83(2011):
`EPSG:6318+5703`).

On a subset of `USGS_13_n34w085` near Atlanta with 85 NGS marks (PROJ
9.7.1, 2026-12-10), declaring the product as NAD83(2011) instead of
`EPSG:4269` changed dz by 0.004 m at the median and 0.105 m at most.

## Presets are dated snapshots

Every preset records the **source-delivery default as of the date in its
note** (2026-08, or 2026-12 for `srtm` and `nasadem`), and the resolve-time
note prints that date. These will move:

- **NSRS 2022 modernization**: NAVD88 and the NAD83 realizations are being
  replaced (NATRF2022 + NAPGD2022/GEOID2022). Once 3DEP products start
  shipping in the modernized frames, `3dep` stops being a single answer and
  the product's own vintage decides.
- **PGC registration policy changes per release** (ICESat-2 strip
  registration is promised; ICESat-2 itself moved to ITRF2020 at Release
  007), so `earthdem`/`arcticdem`/`rema` are version-dependent statements.
- **Converted products lie**: many tools convert delivered orthometric
  heights to ellipsoidal (or vice versa) without updating metadata. A
  preset describes the *source delivery*; if your copy has been through a
  conversion pipeline, state what it actually is — and when in doubt, the
  control-based dz itself is the diagnostic (a ~geoid-magnitude offset
  means the vertical datum assumption is wrong).

When product metadata eventually carries version/datum fields worth
trusting, version-aware presets (or reading the product's own declaration)
are the intended upgrade path.

## Why "WGS84 ellipsoid height" is not an answer

**Maxar/DigitalGlobe/Vantor imagery** metadata has said only "WGS 84" since
the 2007 QuickBird product guide; the wording is unchanged in the governing
ISD spec (v1.1.2, 2014) and the XML carries no frame tag at all. The
effective realization is set by the GPS orbit products behind the ephemeris
processing (JPL GIPSY, licensed 2004) and has silently tracked the IGS
frame of the processing era: ITRF2000 → ITRF2005 (2006) → ITRF2008 (2011) →
ITRF2014 (2017) → ITRF2020 (Nov 2022), at cm level between neighbors, with
coordinate epoch = image acquisition date. RPCs — and every DEM built from
them — inherit this. The one place a realization is stated unambiguously is
**Precision3D: WGS84 G1674** (current Vantor product help).

**PGC SETSM products** (EarthDEM / ArcticDEM / REMA) declare
`verticalCoordSys = "WGS84 Ellipsoidal Height"` and an ensemble horizontal;
"ITRF" appears nowhere in PGC's documentation or code. What pins the frame
is *registration*, which differs by product and version:

- ArcticDEM v1–v3 / REMA v1 mosaics: registered to ICESat-1 (GLAS Release-34
  is ITRF2008; epochs 2003–2009).
- REMA v2 mosaic: aligned to ICESat-2 + TanDEM-X PolarDEM → effectively
  ITRF2014 at the IS2 epochs (~2019–2021).
- ArcticDEM v4.1 mosaic: GrIMP v2 (→ IS2/ITRF2014) over Greenland;
  **Copernicus GLO-30** elsewhere.
- Strip DEMs (s2s040/s2s041, current): **no registration**; ICESat-2
  translation vectors are promised but unshipped. s2s030-era strips carried
  optional ICESat-1 offsets in metadata, never applied to the rasters.
- **EarthDEM (v1, v1.1): no ground control or altimetry registration at
  any level** (PGC's words) — heights sit purely in the inherited imagery
  frame, with per-pixel epoch ≈ the median contributing-strip date (the
  tile `mindate`/`maxdate` rasters bound it).

## What the preset does and does not fix

The preset removes the *frame* ambiguity (≤ ~1 dm once a realization is
named) so the transform budget is honest — it does **not** remove the
product's absolute geolocation error. Unregistered strips are ~4 m absolute;
an EarthDEM mosaic averages that down but keeps a spatially correlated
meters-level vertical bias. The control-based dz this package produces is
the measurement of exactly that bias; plan on coregistration afterward. For
multi-year composites, plate motion between contributing strips (~cm/yr ×
year span) is baked into the blend and no single epoch choice can remove
it; when you build your own mosaics from strips, account for per-strip
epochs before or during coregistration and declare one target frame + epoch
for the composite.

ICESat-2 products moved from ITRF2014 to **ITRF2020 at Release 007** (2025):
any future PGC registration release must be checked for the ATL release used
before assuming ITRF2014.
