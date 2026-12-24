# Control-point accuracy conventions — WORK IN PROGRESS (D3)

**Status: NOT ADJUDICATED.** This captures the 2026-07 research findings (two web-research
agents, all claims cited) plus the owner's review notes. The proposed mappings below are
**provisional** — reliable per-point accuracies are core to this library (and must support
user-side filtering by accuracy), so nothing here is frozen until reviewed against more than
the three initial test sites. Native source metrics are always preserved in `raw`;
`acc_h`/`acc_v` carry only values whose semantics are certain (see "Currently implemented").

## Owner review notes (to resolve in the next research round)
- **NGS acc_v from netAccU (owner, 2026-07):** geoid-model error is limited (hybrid GEOID18 is
  fitted to NAVD88 benchmarks, relative error ~1–2 cm), so the 1σ ellipsoid-height `netAccU`
  RSS'd with an expected geoid/NAVD88 error term may be a reasonable orthometric acc_v —
  **conditional on `vertSource`**: valid when the orthoHt derives from the ellipsoid height
  (`GPS OBS`), irrelevant for leveled/VERTCON3 heights that never touched the ellipsoid.
  Candidate: `acc_v(GPS OBS) = sqrt((2·netAccU/100)² + σ_geoid²)` at 95%.
- **GPS OBS heights:** horizontal accuracy should be ~2× better than vertical for GNSS —
  but depends on single-point vs differential fix; the source class alone may not determine it.
- **Casa Grande calibration range:** many of the NGS ADJUSTED marks there should have
  excellent *horizontal* network accuracy documented in the old calibration-range/baseline
  reports — consult those before assigning generic order-based defaults to such sites.
- The posOrder 1/2/3 → absolute-meters defaults force *relative* specs into absolute values;
  review carefully (alternative: NaN + carry order as a QC label only).
- Convention choice (95% vs 1σ meters) not yet decided.

## Verified field semantics (authoritative — safe to rely on)

### NGS datasheet API (`/api/nde`) — from api/nde/meta + dsdata.pdf
| field | meaning | units/confidence |
|---|---|---|
| `netAccHz` | horizontal network accuracy, **circular 95%** ("2-sigma in 2-dimensions") | **cm** |
| `netAccN`/`netAccE` | per-axis network accuracy | cm, **1σ** |
| `netAccU` | **ellipsoid-height** network accuracy | cm, **1σ** |
| `netAccEh` | ellipsoid-height network accuracy | cm, **95%** (= 2×netAccU) |
| `posOrder` | FGCS-1984 horizontal order — **frozen pre-2007 legacy label**, *relative* accuracy (1st = 1:100,000 …); NGS ceased using orders with NAD83(NSRS2007) | — |
| `posSource=SCALED` | map-scaled position: **"±6 seconds" / "±180 meters Scaled"** (printed on datasheets); no accurate-SCALED exceptions exist; empirically these are bench marks (vertical control) | — |
| `vertOrder`/`vertClass` | FGCS-1984 leveling order/class — "remains the only accuracy measure" for orthometric heights (dsdata p.13); spec is *relative* (0.5–2.0 mm·√km) | — |
| `vertSource=VERTCON3` | NAVD88 = NGVD29 + VERTCON 3.0 shift; NGS prints "(±2cm)"; CONUS σ = 2.4 cm (TR NOS NGS 68 Table 8-1); per-point 1σ error grids exist via NCAT | — |
| `vertSource=GPS OBS` | 2 cm / 5 cm ellipsoid-height standards + geoid model (NOS NGS 59) when cm-published; dm-published = coarser procedures | — |

**Critical:** `netAcc*` describe the **ellipsoid height**, never the orthometric height — NGS
publishes **no** network accuracy for orthometric heights. Orthometric accuracy must come from
`vertSource`/order semantics.

### OPUS shared (`/api/opus`) — from api/opus/meta + OPUS About + Schwarz 2006
- `latP2p`/`lonP2p`/`ellHtP2p` = **peak-to-peak**: the **range (max−min) of the 3
  single-CORS-baseline solutions**, meters. Not σ, not FWHM.
- `orthoHtP2p` = ellipsoid-height range **already padded with a geoid error estimate**.
- NGS-endorsed conversion: **σ ≈ P2P / 1.6926** (Schwarz 2006; OPUS Projects UG §4.3:
  "approximately 1.7 times the expected standard deviation"); 95% ≈ 1.16 × P2P. A σ estimated
  from 3 samples is itself noisy (var = 0.2755 σ²).
- Good-solution rules of thumb (OPUS About): overall RMS < 3 cm, P2P < 5 cm.

### USGS 3DEP checkpoints (ScienceBase 67075e6bd34e969edc59c3e7)
- `accuracy` column: **all 145,299 values are Null by design** — "USGS did not require an
  accuracy attribute during the data collection time frame" (FGDC metadata, verbatim). Future
  LBS-Online-era points will populate it (units/confidence still unspecified upstream).
  Treat 0.0 as null artifact, never "perfect".
- `point_type=BVA` = **Bathymetry** Vertical Accuracy (submerged/water-edge; 718 nationally)
  — exclude from topographic control by default. `Unknown` (12,144) = valid survey point,
  land cover unverifiable.
- `source_geoid=UNK` (1,254 points): **not harmonized** by the VDatum update —
  `z_meter_vdatum_update` is stale for these.
- Spec basis for defaults: ASPRS 2014 §7.9 (checkpoints ≥ **3×** better than tested product;
  Ed. 2 2023 relaxed to 2×) + LBS Table 4 (QL1/QL2 RMSEz ≤ 0.10 m) ⇒ post-2014 checkpoints
  ≤ 3.3 cm RMSEz; NGS-58 (2/5 cm @95%) is the survey standard ASPRS Annex C.5 invokes.
- `z_meter_vdatum_update`: VDatum-harmonized to GEOID18 (CONUS/PR) / GEOID12B (HI/AK);
  harmonization noise ~1–2 cm (inference; example shift 1.7 cm).
- **Known errors in the published table** (2026-11): the `3dep` source reads `z_meter_qc`, which
  repairs or blanks known height errors, and `qc_height_flag` / `qc_horizontal_flag` (in `raw`) flag
  heights and positions to treat with care. Flag reference: [3DEP checkpoints](checkpoints_3dep.md);
  evidence: [quality assessment notebook](checkpoints_quality_assessment.ipynb).

## Proposed mapping (PROVISIONAL — do not implement without owner sign-off)
Convention candidate: meters at 95% (FGDC-STD-007 reporting standard). Priority: measured
network accuracy → measured P2P → NGS source-type statement → order/class convention.
[N] = NGS/USGS-stated; [C] = convention requiring review.

| source / condition | acc_h (95%) | acc_v (95%) | basis |
|---|---|---|---|
| NGS `netAccHz` present | netAccHz/100 | — | [N] |
| NGS `vertSource=VERTCON3` | — | 0.05 (or per-point NCAT grid) | [N] σ=2.4 cm |
| NGS ADJUSTED leveling | — | 0.02 | [C] NGS-anchored |
| NGS `GPS OBS` | (owner: ~acc_v/2? fix-type dependent) | 0.05 cm-published / 0.2 dm | [N]+[C] |
| NGS `posSource=SCALED` | NaN (±180 m — not horizontal control) | — | [N] |
| NGS `posSource=HD_HELD1/2` | 3 / 10 | — | [N] value, [C] confidence |
| NGS ADJUSTED posOrder 1/2/3 | 0.5/1.0/2.0 (⚠ relative→absolute) | — | [C] ⚠ review |
| OPUS | 2.45·σ̄, σ=P2P/1.6926 | 1.16×orthoHtP2p | [N] factor, [C] combination |
| 3DEP ≥2014 | 0.05 | 0.065 (ASPRS 3× ÷ QL2) | spec |
| 3DEP <2014 | 0.05 | 0.121 | spec |
| `vertSource=SCALED` / BVA / UNK-geoid | — | NaN + QC flag | [N] semantics |

Caveat for reports: all NGS accuracies are *as-adjusted* — they do not track mark motion
(Casa Grande is a documented subsidence area; leveling-era heights on unreleveled marks can
err far beyond their class).

## Currently implemented (until D3 is adjudicated)
- `acc_h` (NGS): `netAccHz`/100 — the one directly NGS-stated 95% circular value.
- `acc_v` (NGS): **NaN** — `netAccU`/`netAccEh` describe the ellipsoid height, not our
  orthometric `height`; populating it was wrong and has been removed.
- `acc_h`/`acc_v` (OPUS): **raw P2P values** (max of lat/lon P2P; orthoHtP2p) — the native
  metric, conversion deferred; semantics documented here.
- `acc_*` (3DEP): NaN (`accuracy` column is authoritatively null).
- All native fields preserved in `raw` for later re-derivation.

## Sources
dsdata.pdf (geodesy.noaa.gov/DATASHEET/dsdata.pdf) · api/nde/meta · api/opus/meta ·
OPUS About (geodesy.noaa.gov/OPUS/about.jsp) · OPUS Projects UG §4.3 · Schwarz 2006
(geodesy.noaa.gov/CORS/Articles/SchwarzJSE.pdf) · FGCS 1984 Standards & Specifications ·
FGDC-STD-007.1/.2 · NOAA TR NOS NGS 68 (VERTCON 3.0) · NOAA TM NOS NGS 58 / NGS 59 ·
NGS HARN pages · ASPRS Positional Accuracy Standards Ed.1 (2014) & Ed.2 (2023) ·
USGS Lidar Base Specification 2022 rev. A + LBS Online · ScienceBase 67075e6bd34e969edc59c3e7
(FGDC metadata + data dictionary) · live datasheets CZ1515, CZ0993, DU1581.

## Reporting conventions for figures and tables (owner decision, 2026-07-16)

Dual-track reporting on every standard figure and stats table, so both the robust-stats and
the cal/val communities see the numbers they expect:

1. **Robust set over ALL finite residuals**: median, NMAD (`accuracy.med_nmad`) and the
   robust RMSE, sqrt(median² + NMAD²) (defined below). This is the set we display most of
   the time. It is unfamiliar to much of the accuracy community, so never alone.
2. **Parametric set over ALL finite residuals** (`accuracy.error_report`): mean error
   (bias), std (1σ, ddof=1), **RMSE** — the sole accuracy measure of ASPRS Positional
   Accuracy Standards Edition 2 (2023), which dropped the 95%-confidence multipliers and the
   VVA 95th-percentile pass/fail and requires the mean error reported separately — plus
   empirical **LE90/LE95** (|error| percentiles) for NGA-style audiences. No outlier is
   removed by default (since 2026-12-03; before that this set was computed after a 3·NMAD
   gate). `n_flagged` counts the residuals beyond 3·NMAD of the median: ASPRS Ed. 2 asks
   that checkpoints over 3 × the target RMSE be investigated, not discarded, and this count
   is the robust analogue. A gate before the parametric statistics is an option that must be
   asked for by name (see "RMSE with and without outlier removal"). Horizontal picks use
   `accuracy.ce90`.
3. **Stated 3D transform budget** (`xform_acc_m`, PROJ per-operation accuracy of the applied
   chain; NaN = unknown, never fake zero) rides along in tables and as a figure footer so
   observed biases can be partitioned against transformation/datum uncertainty.
   Chains audited 2026-07: GEOID18 compound→NAD83(2011)3D 0.015 m; NADCON5 HARN→2011 0.15 m
   (stated; ~0.026 m empirically at Casa Grande); NAD83(1986)→2011 0.2 m; ITRF→NAD83(2011)
   Helmert "unknown" (defining tie, physical realization ~1–2 cm).
4. Checkpoint-count context: USGS Lidar Base Specification 2024 Rev. A requires ≥30
   checkpoints per assessment class (max 120) and QL1 ≤10 cm RMSEz — small-n segments on our
   figures (n<30) are below the spec's minimum and should be read as indicative.

### Robust single-number measures (added 2026-12-03)

RMSE is the accuracy measure of ASPRS Positional Accuracy Standards Edition 2, and it stays the
headline number of the parametric track. RMSE is also sensitive to a few large errors, so the
standard asks that discrepancies over three times the target RMSE be investigated as blunders.
The standard does not accept "over 3σ" as a reason to discard a checkpoint, so the parametric
track removes nothing by default and reports the count beyond 3·NMAD in `n_flagged`. An
optional 3·NMAD gate is our convention and not an ASPRS procedure, and `n_outliers` is always
reported with gated numbers. `accuracy.error_report` and
`accuracy.error_report_3d` also return values that need no gate. They use every finite row of
the block they are in (table below) and do not change with `nmad_mult`.

- `rmse_robust` = sqrt(median² + NMAD²). RMSE² equals mean² plus the variance, and this replaces
  the mean by the median and the standard deviation by NMAD. For a large sample of normally
  distributed errors, biased or not, it estimates the ungated RMSE. For a large sample of normal
  errors an `rmse` gated at 3·NMAD is about 1.3 % below the ungated RMSE at zero mean, and less
  with a bias, because the gate truncates the tails. In a small sample the gated `rmse` is lower
  still: at 31 points it is on average about 3 % below the ungated RMSE and about 2 % below
  the `rmse_robust` of the same sample. When NMAD is 0, which happens when more than half the residuals are identical
  (quantized heights), it reduces to |median| and understates the error. Check the NMAD of the
  same rows before reporting it: `nmad` for a per-axis report, and `nmad_e`, `nmad_n` and
  `nmad_u` of the same block for the horizontal and combined blocks. **This is our
  definition.** We found no published source that combines the median and NMAD into one
  number: Höhle and Höhle (2009) report them separately, and ASPRS Ed. 2 lists robust
  statistics among the needs it does not address. Call it
  "robust RMSE" (robust RMSE_r, robust RMSE_3D), give the formula at first use in every
  document, table or figure, and never write plain RMSE for it: ASPRS-style accuracy statements
  use RMSE itself.
  `error_report_3d` combines the axes as RMSE does: `rmse_r_robust` is the root sum of squares
  of the E and N terms and `rmse_3d_robust` adds the U term, each term recomputed on the rows
  of its block.
- `q683_abs` and `q95_abs`: the 68.3 % and 95 % quantiles of the absolute error. These are the
  published robust accuracy measures (Höhle and Höhle 2009, ISPRS Journal of Photogrammetry and
  Remote Sensing 64, 398–406, Table 2, with the median and NMAD). `q683_abs` estimates the
  ungated RMSE for normal errors with zero mean; with a bias it does not.
- `q632_r`: the 63.2 % quantile of the radial error hypot(dE, dN). A zero-mean circular normal
  error has the fraction 1 − exp(−1) = 63.2 % of its points inside RMSE_r, so this quantile, and
  not the 68.3 % one, is the radial counterpart of `q683_abs`. This choice of percentile is
  also ours.

Which rows each number uses, so that `n` can be stated beside it:

| statistic | rows |
|---|---|
| per-axis `median`, `nmad`, `rmse_robust`, `q683_abs`, `q95_abs` | all finite values of that axis (`n`) |
| per-axis `mean`, `std`, `rmse`, `le90`, `le95` | values passing that axis's gate (`n_used`); all finite values when no gate is asked for, as in every "gated" row below |
| `combined` gated keys (`rmse_r`, `rmse_3d`, `ce90_empirical`, `le90_empirical`, ...) | rows passing all three per-axis gates (`combined.n_used`) |
| `combined` robust keys (`rmse_r_robust`, `rmse_3d_robust`, `q632_r`) | rows finite in all three axes (`combined.n`) |
| `horizontal` gated keys (`rmse_r`, `ce90_empirical`, `ce95_empirical`, `bias_2d`) | rows finite in E and N that pass the E and N gates, each gate computed on those rows (`horizontal.n_used`) |
| `horizontal` robust keys (`rmse_r_robust`, `q632_r`, `median_e`, `median_n`, `nmad_e`, `nmad_n`) | rows finite in E and N (`horizontal.n`) |
| `combined` medians and NMADs (`median_e`, `median_n`, `median_u`, `nmad_e`, `nmad_n`, `nmad_u`) | rows finite in all three axes (`combined.n`) |
| `ce90_about_median`, `le90_about_median` | the gated rows of their block (`n_used`), about medians taken over all finite rows of that block (`n`) |

For a horizontal-only accuracy statement, report the `horizontal` block: a vertical outlier or a
missing height does not remove a point from it. Use `combined` when horizontal and vertical
numbers must describe one set of points. `ce90_empirical` and `le90_empirical` are percentiles
of the error about zero (product minus reference), so they include any bias. This is the
conventional meaning of CE90 and LE90. ASPRS Ed. 2 Appendix B.6, which converts to the legacy
National Map Accuracy Standards, equates CE90 with the Circular Map Accuracy Standard and LE90
with the Vertical Map Accuracy Standard and derives both from RMSE, and RMSE is computed against
an independent source of higher accuracy. (The conversion factors used here are those of
`error_report_3d`: 1.5175 × RMSE_r for equal axes and 1.6449 × RMSE_V. Edition 2 Version 1.0
prints the per-axis factor 2.1460 beside "RMSE_H" in its Example 3.) The same standard asks
that biases be removed from a data set before the accuracy assessment. Its Section 7.2 asks
that a mean error over 25 % of the target RMSE be investigated and the findings reported in
the metadata. So a large mean or median offset is itself a finding to
report, not a reason to quote only the bias-removed values.

`ce90_about_median` and `le90_about_median` are the same percentiles after bias removal: the
radial distance from the median vector (median dE, median dN), and |dU − median dU|, over the
gated rows of the block, with the medians taken over all finite rows of the block. Call them
"CE90 about the median" and "LE90 about the median", or "after bias removal". They describe
precision, the spread that would remain if the median offset were corrected (ASPRS Ed. 2
Section 5: precision, "unlike RMSE, ... does not show the systematic error, or bias"), and they
are never reported as CE90 or LE90 without that qualifier. Report the medians they remove
beside them: `median_e`, `median_n` and `median_u` of the same block for the horizontal and
combined blocks, and `median` for a per-axis report. A block's medians differ from the
per-axis `median` when the axes are missing in different rows.
`resid_stats` is the older ungated helper and returns the population standard deviation
(ddof=0); `error_report` returns the sample value (ddof=1).

#### RMSE with and without outlier removal

The ungated RMSE, the RMSE after an outlier gate and the robust RMSE are different numbers
whenever the errors have outliers. All of them are kept, each under its own name.
`error_report`, `error_report_3d` and `ce90` take a `gate` argument:

| `gate` | rows kept | use |
|---|---|---|
| `"none"` (default) | every finite value | the parametric track of this package; the RMSE of an ASPRS-style accuracy statement |
| `"nmad_median"` | \|x − median\| ≤ `nmad_mult` · NMAD (3 unless given) | an optional filter before the parametric statistics |
| `"std_zero"` | \|x\| ≤ `nmad_mult` · std, one pass, std about the mean, cutoff centered on zero | a blunder filter used by some figures, for errors with little bias |

`nmad_mult` is the multiplier of the gate that is named. Passing `nmad_mult` without `gate`
selects the `"nmad_median"` gate with that multiplier, which is what the argument meant
before `gate` existed, so older calls that pass it return what they always returned
(`nmad_mult=np.inf` is ungated). A call with neither argument used to apply the 3·NMAD gate
and now applies none. Every report returns `n_flagged`, the number of values the
`"nmad_median"` gate would remove, whether or not a gate is applied. It is 0 when NMAD is 0
(more than half the values identical), where that gate is not defined, even if blunders are
present.

Outliers inflate the standard deviation, so on unbiased errors the `"std_zero"` gate removes
fewer values than the `"nmad_median"` gate. A bias does not widen its cutoff, because the standard deviation is taken about the mean
while the cutoff is centered on zero. The gate then removes good values: for normal errors
with a bias of `nmad_mult` standard deviations it removes about half of them, and the share
grows with the bias (for a multiplier of 3, about 84 % at 4 and 98 % at 5 standard
deviations). When every value lies beyond the cutoff it removes all of them and the gated
statistics are NaN. Do
not use it on errors with a bias that is large beside their spread, such as elevation
differences before co-registration. ASPRS Ed. 2 (Appendix C.9) does not accept "over 3σ" as a
reason to discard a checkpoint, so an ASPRS-style statement uses the default, no gate.
`rmse_robust` uses no gate and does not change with `gate`. For the vertical errors of one set of 113 surveyed
checkpoints, the four values were 0.359 m with no gate, 0.243 m after the 3·std gate (107
kept), 0.133 m after the 3·NMAD gate (88 kept) and 0.130 m for the robust RMSE. Report the
ungated RMSE and the count kept beside any gated value. The `combined` and `horizontal`
blocks return the gate name in `gate` and its multiplier in `gate_mult`; the per-axis reports
hold statistics only.

#### Display names

`accuracy.STAT_LABELS` holds the display name of every statistic these reports return (the
flags `gate`, `gate_mult` and `ce_form` have no row). `accuracy.stat_label(key)` and
`accuracy.format_stat(key, value, unit="m", decimals=2)` read it. Use them in figures, tables
and reports instead of writing a label by hand, so that every consumer prints one statistic
under one name. The table encodes the naming rules above: `rmse` is "RMSE" and `rmse_robust`
is "robust RMSE"; `ce90_empirical` is "CE90" and `ce90_about_median` is "CE90 about the
median". A key that is not in the table raises `KeyError`.

A name alone does not identify the block or the gate. The same key holds different values in
the `combined` and `horizontal` blocks, and under different gates. Both functions take
`block=` and `gate=` (with `nmad_mult=`) and add them to the name:
`stat_label("rmse", block="u", gate="std_zero")` gives "dU RMSE (3*std gate about zero)".
The gate is added only to the keys in `accuracy.GATED_STATS`, the values computed on the
rows that pass the gate. Pass both whenever values from more than one block or gate appear
together.

TODO next round: `epoch_acc_m` from the stage-2 propagate_epoch tiers (MIDAS σ·Δt / field
quality / PMM bound), kept separate from the fail-loud `epoch_residual_m` (unmodeled motion).
