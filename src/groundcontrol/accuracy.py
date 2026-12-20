"""Robust accuracy/residual statistics for DEM assessment.

Port of the accuracy primitives in docs/plan.md Appendix A5 with the B8 fix:
:func:`med_nmad` has a pinned contract — 1-D Series/array in, ``(float, float)``
out — and is the single source of truth for the 1.4826 NMAD constant
(:func:`resid_stats` calls it directly, :func:`robust_normalize` via
:func:`robust_mask`, the single outlier gate). Conventions (NMAD vs std, raw vs filtered reporting)
are documented in docs/accuracy_conventions.md.
"""

from __future__ import annotations

import logging
from types import MappingProxyType

import numpy as np

logger = logging.getLogger(__name__)
logger.addHandler(logging.NullHandler())

#: NMAD scale factor: MAD -> sigma-equivalent for a normal distribution.
NMAD_CONSTANT = 1.4826

#: Normal-theory accuracy factors. Sources: NSSDA (FGDC-STD-007.3-1998,
#: Appendix 3-A) and ASPRS Positional Accuracy Standards Ed. 1 (2014) Annex D
#: for the 95% conversions and the 0.6 axis-ratio rule; NGA circular/linear
#: error (Greenwalt & Schultz 1962) for the 90% factors. ASPRS Ed. 2 (2023)
#: eliminated the 95% confidence level as an accuracy measure (Change #2) and
#: reports RMSE_H, RMSE_V and RMSE_3D = sqrt(RMSE_H^2 + RMSE_V^2) directly;
#: the CE/LE conversions here are the legacy NSSDA/NGA statements a reader
#: may still ask for, never the headline accuracy. Horizontal, for a
#: circular bivariate normal: CE90 = 2.1460*sigma, CE95 = 2.4477*sigma with
#: sigma = RMSE_r/sqrt(2), i.e. CE90 = 1.5175*RMSE_r (NGA-rounded; exact
#: 1.51743) and CE95 = 1.7308*RMSE_r. Vertical: LE90 = 1.6449*RMSE_z,
#: LE95 = 1.9600*RMSE_z. All applied to RMSE (not bias-removed sigma) per
#: NSSDA, so bias inflates the reported CE/LE. The unit tests recompute
#: every constant from the Rayleigh/normal quantiles.
CE90_PER_SIGMA = 2.1460
CE95_PER_SIGMA = 2.4477
CE90_PER_RMSE_R = 1.5175
CE95_PER_RMSE_R = 1.7308
LE90_PER_RMSE_Z = 1.6449
LE95_PER_RMSE_Z = 1.9600
#: NSSDA App. 3-A: for unequal per-axis RMSE the approximation
#: CE = k_sigma * 0.5 * (RMSE_x + RMSE_y) holds only when
#: min(RMSE_x, RMSE_y) / max >= 0.6; below that NSSDA gives no closed form
#: (it defers to elliptical-error methods), so the formula CE is reported as
#: NaN rather than a number biased low (fail-loud; see error_report_3d).
NSSDA_RMSE_RATIO_MIN = 0.6
#: Minimum checkpoint count for a fully compliant product accuracy
#: assessment, ASPRS Ed. 2 (2023) Change #5 (raised from Ed. 1's 20; projects
#: over 1000 km^2 need more, up to 120; very small projects report per
#: Ed. 2 section 7.15).
ASPRS_MIN_CHECKPOINTS = 30

#: Percentiles for the robust single-number measures. 68.3 %: quantile of the
#: absolute error that equals RMSE for zero-mean normal errors (Hohle and Hohle
#: 2009, Table 2). 63.2 % = 100*(1 - exp(-1)): quantile of the radial error that
#: equals RMSE_r for a zero-mean circular normal error.
Q683 = 68.3
Q632 = 100.0 * (1.0 - float(np.exp(-1.0)))


def med_nmad(series, s: float = NMAD_CONSTANT) -> tuple[float, float]:
    """Median and normalized MAD (robust spread) of a 1-D Series/array.

    Contract (plan B8): input must be 1-D (pandas Series, numpy array, or
    array-like); returns ``(median, nmad)`` as floats. Non-finite values are
    ignored; an all-NaN/empty input returns ``(nan, nan)``.
    """
    a = np.asarray(series, dtype="float64")
    if a.ndim != 1:
        raise ValueError(
            f"med_nmad expects a 1-D Series/array (plan B8 contract), got ndim={a.ndim}"
        )
    a = a[np.isfinite(a)]
    if a.size == 0:
        return (float("nan"), float("nan"))
    med = float(np.median(a))
    return med, float(s * np.median(np.abs(a - med)))


def _check_nmad_mult(nmad_mult) -> float:
    """Validate an outlier-gate multiplier: > 0 (``+inf`` allowed), else ValueError.

    The gate keeps |x - median| <= nmad_mult*NMAD. ``nmad_mult=np.inf``
    switches a gate OFF — every finite value passes an infinite gate. (The
    reports apply no gate unless asked, see ``_resolve_gate``; ASPRS Ed. 2
    wants outliers investigated, not silently dropped.) A
    non-positive or NaN multiplier is a caller bug (NaN comparisons keep
    nothing), so fail loud. Note that any nmad_mult below 1/NMAD_CONSTANT
    (~0.674) can still legitimately reject every value — the MAD only
    guarantees that at least half survive a gate of one MAD — and the gated
    reports return the NaN block with ``n_used=0`` in that case.
    """
    m = float(nmad_mult)
    if np.isnan(m) or m <= 0:
        raise ValueError(f"nmad_mult must be > 0 (np.inf disables the gate), got {nmad_mult!r}")
    return m


def robust_mask(values, nmad_mult: float = 3.0) -> np.ndarray:
    """THE outlier gate: boolean array, True where ``values`` is finite and
    |x - median| <= ``nmad_mult``*NMAD (median/NMAD from the finite values).

    One implementation for every gated statistic in this module (and the
    figure helpers): ``robust_normalize``, ``error_report``, ``ce90`` and
    ``error_report_3d`` all call it, so membership at the boundary is
    identical everywhere. No gate is applied (every finite value is True)
    when NMAD == 0 — more than half the values identical, routine for quantized heights,
    where any gate floor would keep only the majority value and report
    fake-perfect stats — or when ``nmad_mult`` is ``np.inf``, the documented
    ungated ("raw") spelling. Non-finite values are always False.

    Raises ``ValueError`` for non-1-D input (including scalars) and for a
    NaN or non-positive ``nmad_mult``.
    """
    nmad_mult = _check_nmad_mult(nmad_mult)
    a = np.asarray(values, dtype="float64")
    if a.ndim != 1:
        raise ValueError(f"robust_mask expects a 1-D array, got ndim={a.ndim}")
    fin = np.isfinite(a)
    keep = np.zeros(a.size, dtype=bool)
    if not fin.any():
        return keep
    med, nmad = med_nmad(a[fin])
    if nmad > 0 and np.isfinite(nmad_mult):
        keep[fin] = np.abs(a[fin] - med) <= nmad_mult * nmad
    else:
        keep[fin] = True
    return keep


GATES = ("nmad_median", "std_zero", "none")
DEFAULT_FLAG_MULT = 3.0


def _resolve_gate(nmad_mult, gate) -> tuple[float, str]:
    """(multiplier, gate name) of a report call.

    The reports apply NO outlier gate by default: the parametric set (mean,
    std, RMSE, LE/CE percentiles) describes every finite value, and the robust
    set beside it describes the core of the distribution. A gate is applied
    only when asked for:

    - neither argument: ``("none")``, multiplier 3 (used for ``n_flagged`` only);
    - ``gate`` named: that gate, multiplier ``nmad_mult`` or 3;
    - ``nmad_mult`` alone: the 3*NMAD-about-the-median gate with that
      multiplier. This is the spelling every caller used before the ``gate``
      argument existed, so those calls return what they always returned
      (``np.inf`` = ungated).
    """
    if gate is None:
        gate = "none" if nmad_mult is None else "nmad_median"
    elif gate not in GATES:
        raise ValueError(f"gate must be one of {GATES}, got {gate!r}")
    return _check_nmad_mult(DEFAULT_FLAG_MULT if nmad_mult is None else nmad_mult), gate


def gate_mask(values, mult: float = 3.0, gate: str = "nmad_median") -> np.ndarray:
    """Outlier gate by name: boolean array, True where ``values`` is finite and
    passes the gate. Non-finite values are always False.

    - ``"nmad_median"`` (what a report applies when given ``nmad_mult``
      alone): :func:`robust_mask`,
      |x - median| <= ``mult``*NMAD.
    - ``"std_zero"``: |x| <= ``mult``*std, one pass. std is the population
      standard deviation (ddof=0) of the finite values, taken about their
      MEAN, and the cutoff is centered on ZERO. Outliers inflate std and so
      widen the cutoff. A bias does not widen it and moves the values toward
      its edge: for normal errors a bias of ``mult``*std removes about half
      of the good values, and the share grows with the bias (for ``mult`` 3,
      about 84 % at 4 std and 98 % at 5 std). When every value lies beyond the
      cutoff all are removed. Use it only on errors whose bias is small beside
      their spread. No gate is
      applied when the standard deviation is 0.
    - ``"none"``: every finite value. ``mult=np.inf`` gives the same result
      with either other gate.

    Raises ``ValueError`` for an unknown gate name, non-1-D input, and a NaN
    or non-positive ``mult``.
    """
    if gate not in GATES:
        raise ValueError(f"gate must be one of {GATES}, got {gate!r}")
    mult = _check_nmad_mult(mult)
    if gate == "nmad_median":
        return robust_mask(values, mult)
    a = np.asarray(values, dtype="float64")
    if a.ndim != 1:
        raise ValueError(f"gate_mask expects a 1-D array, got ndim={a.ndim}")
    keep = np.isfinite(a)
    if gate == "std_zero" and keep.any() and np.isfinite(mult):
        sig = a[keep].std()
        if sig > 0:
            keep[keep] = np.abs(a[keep]) <= mult * sig
    return keep


def robust_normalize(gdf, col: str, nmad_mult: float = 3.0):
    """Boolean mask of rows within ± ``nmad_mult``·NMAD of the median of ``col``.

    Returns a boolean Series aligned to ``gdf.index`` (NaN rows are ``False``).
    Thin wrapper over :func:`robust_mask` (inclusive boundary; NMAD == 0 and
    ``np.inf`` mean no gate — before the consolidation this function used a
    strict boundary and returned all-False on NMAD == 0). Use it to filter
    blunders before computing
    standard statistics — report both raw and filtered results
    (docs/accuracy_conventions.md).
    """
    import pandas as pd  # gdf is a (Geo)DataFrame, so pandas is already loaded
    return pd.Series(robust_mask(gdf[col].to_numpy(), nmad_mult), index=gdf.index)


def resid_stats(series) -> dict:
    """Robust + standard residual stats: n, median, mean, nmad, std, rmse.

    Non-finite values are ignored; ``std`` is the population standard
    deviation (ddof=0). Empty/all-NaN input returns ``n=0`` with NaN stats.
    """
    a = np.asarray(series, dtype="float64")
    a = a[np.isfinite(a)]
    if a.size == 0:
        return dict(n=0, median=np.nan, mean=np.nan, nmad=np.nan, std=np.nan, rmse=np.nan)
    med, nmad = med_nmad(a)  # single source of truth for the NMAD constant (B8)
    return dict(
        n=int(a.size),
        median=med,
        mean=float(a.mean()),
        nmad=nmad,
        std=float(a.std()),
        rmse=float(np.sqrt((a**2).mean())),
    )


def error_report(series, nmad_mult: float | None = None, gate: str | None = None) -> dict:
    """Cal/val-standard error report: robust AND parametric stats, dual-track.

    Both sets describe ALL finite residuals by default. The robust set is
    median, NMAD and the keys listed further down. The parametric set is the
    one the accuracy community expects (ASPRS Positional Accuracy Standards
    Ed. 2, 2023: RMSE is the accuracy measure, mean error reported separately,
    and "over 3 sigma" is not a reason to discard a checkpoint; USGS Lidar
    Base Specification 2024; NGA-style LE90/LE95 as empirical |error|
    percentiles). Report both sets. No value is removed unless a gate is asked
    for; ``n_flagged`` counts the values beyond 3*NMAD of the median, the
    candidates to investigate. It is 0 when NMAD is 0 (more than half the
    values identical), where the NMAD gate is not defined, even if blunders
    are present.

    Returns: n, median, nmad, n_flagged (all finite values); n_used,
    n_outliers, mean, std (1-sigma, ddof=1), rmse, le90, le95 (the values
    that pass the gate: all of them by default, so ``n_used == n`` and
    ``n_outliers == 0``).

    An outlier gate is opt-in (see :func:`gate_mask`). ``gate="nmad_median"``
    keeps |x - median| <= ``nmad_mult``*NMAD (multiplier 3 unless given);
    ``gate="std_zero"`` keeps |x| <= ``nmad_mult``*std with the cutoff
    centered on zero, and also removes good values when the errors are
    biased; ``gate="none"`` is the default. Passing ``nmad_mult`` alone
    selects the ``"nmad_median"`` gate with that multiplier, which is what
    that argument meant before ``gate`` existed (``np.inf`` = no gate).
    ``n_flagged`` uses the same multiplier and does not depend on the gate:
    under ``"nmad_median"`` it equals ``n_outliers``. The ungated RMSE, the RMSE after each gate and
    ``rmse_robust`` are different numbers on data with outliers, so never
    print a gated value without its gate
    (:func:`stat_label` appends it). This report stays all-numeric and does
    not return the name; :func:`error_report_3d` returns it in its
    ``combined`` and ``horizontal`` blocks.

    Three more robust values, all on ALL finite residuals like median/nmad
    (``nmad_mult`` does not change them):

    - ``rmse_robust`` = sqrt(median^2 + NMAD^2). RMSE^2 = mean^2 + variance,
      so this replaces each term by its robust estimate. For a large sample of
      normally distributed errors it estimates the UNGATED RMSE
      (the default ``rmse``); for a large sample of normal errors an ``rmse``
      gated at 3*NMAD is about 1.3 % below the ungated RMSE at zero mean (less with a
      bias) because the gate truncates the tails, and more than that in small
      samples. It is this package's definition, not a published one: call it
      "robust RMSE" with the formula at first use, never plain "RMSE". When
      NMAD is 0 (more than half the values identical, routine for quantized
      residuals) it reduces to abs(median) and understates the error: check
      ``nmad`` before reporting it.
    - ``q683_abs``, ``q95_abs``: the 68.3 % and 95 % quantiles of the absolute
      error, the robust accuracy measures of Hohle and Hohle (2009, ISPRS J.
      Photogramm. Remote Sens. 64, Table 2). ``q683_abs`` estimates the
      ungated RMSE for zero-mean normal errors.

    And one gated value: ``le90_about_median``, the 90th percentile of
    abs(error - median) over the gated values (median of all finite values).
    This is LE90 after bias removal, a precision measure; ``le90`` is the
    conventional accuracy value and includes the bias.
    """
    nmad_mult, gate = _resolve_gate(nmad_mult, gate)
    a = np.asarray(series, dtype="float64")
    a = a[np.isfinite(a)]
    if a.size == 0:
        return dict(n=0, median=np.nan, nmad=np.nan, n_flagged=0, n_used=0, n_outliers=0,
                    mean=np.nan, std=np.nan, rmse=np.nan, le90=np.nan,
                    le95=np.nan, rmse_robust=np.nan, q683_abs=np.nan, q95_abs=np.nan,
                    le90_about_median=np.nan)
    med, nmad = med_nmad(a)
    robust = dict(
        rmse_robust=float(np.hypot(med, nmad)),
        q683_abs=float(np.percentile(np.abs(a), Q683)),
        q95_abs=float(np.percentile(np.abs(a), 95)),
    )
    n_flagged = int(a.size - robust_mask(a, nmad_mult).sum())  # NMAD == 0 / inf -> 0
    f = a[gate_mask(a, nmad_mult, gate)]  # NMAD == 0 / inf -> no gate, see robust_mask
    if f.size == 0:
        # reachable for nmad_mult < 1/NMAD_CONSTANT (see _check_nmad_mult), and for
        # gate="std_zero" when the bias is large beside the spread or the
        # multiplier is below 1 (see gate_mask); the robust pair still
        # describes the input, the parametric set does not exist
        logger.warning("error_report: the %s rejected all %d residuals; "
                       "parametric stats are NaN", gate_label(gate, nmad_mult), a.size)
        return dict(n=int(a.size), median=med, nmad=nmad, n_flagged=n_flagged, n_used=0,
                    n_outliers=int(a.size), mean=np.nan, std=np.nan, rmse=np.nan,
                    le90=np.nan, le95=np.nan, **robust, le90_about_median=np.nan)
    return dict(
        n=int(a.size), median=med, nmad=nmad, n_flagged=n_flagged,
        n_used=int(f.size), n_outliers=int(a.size - f.size),
        mean=float(f.mean()),
        std=float(f.std(ddof=1)) if f.size > 1 else float("nan"),
        rmse=float(np.sqrt((f ** 2).mean())),
        le90=float(np.percentile(np.abs(f), 90)),
        le95=float(np.percentile(np.abs(f), 95)),
        **robust,
        le90_about_median=float(np.percentile(np.abs(f - med), 90)),
    )


def ce90(dx, dy, nmad_mult: float | None = None, gate: str | None = None) -> float:
    """Empirical CE90 (m): 90th percentile of the horizontal radial error
    (NGA-style circular error) over the rows finite in both axes. No outlier
    gate by default; ``gate`` / ``nmad_mult`` select one as in
    :func:`error_report`, applied per axis."""
    nmad_mult, gate = _resolve_gate(nmad_mult, gate)
    dx = np.asarray(dx, dtype="float64")
    dy = np.asarray(dy, dtype="float64")
    fin = np.isfinite(dx) & np.isfinite(dy)
    dx, dy = dx[fin], dy[fin]
    if not dx.size:
        return float("nan")
    keep = gate_mask(dx, nmad_mult, gate) & gate_mask(dy, nmad_mult, gate)
    r = np.hypot(dx[keep], dy[keep])
    return float(np.percentile(r, 90)) if r.size else float("nan")


def error_report_3d(de, dn, du, nmad_mult: float | None = None,
                    gate: str | None = None) -> dict:
    """Three-axis accuracy report from per-point error vectors (product minus
    reference, meters, in a local E/N/U frame).

    Per axis (``"e"``, ``"n"``, ``"u"``): :func:`error_report` on that axis
    alone (dual-track, its own outlier gate). ``"combined"``: the horizontal,
    vertical and 3-D summary an NSSDA/NGA-style accuracy statement needs,
    computed on ONE point set — rows finite in all three axes that pass all
    three per-axis gates (each gate computed exactly as the per-axis report
    computes it, on that axis's own finite values) — so every combined number
    describes the same points. Because of the joint gate, ``combined``
    horizontal/vertical values can differ from the per-axis ones (e.g.
    ``u.le90`` vs ``combined.le90_empirical``) whenever another axis rejected
    a row; ``n_used`` says how many rows each block used.

    - ``n`` (rows finite in all three axes), ``n_used``, ``n_outliers``;
    - ``bias_2d`` = hypot(mean_e, mean_n); ``bias_3d`` likewise with mean_u;
    - ``rmse_r`` = sqrt(RMSE_e^2 + RMSE_n^2) (NSSDA RMSE_r = ASPRS Ed. 2 RMSE_H);
      ``rmse_3d`` adds RMSE_u^2 (= ASPRS Ed. 2 RMSE_3D, with RMSE_u = RMSE_V);
    - ``ce90_empirical``/``ce95_empirical``: percentiles of the radial error
      hypot(de, dn) (the standalone :func:`ce90` gates on E and N only, so it
      can differ in the presence of U-only outliers);
    - ``ce90_formula``/``ce95_formula``: NSSDA App. 3-A normal-theory
      approximation ``k_sigma * 0.5 * (RMSE_e + RMSE_n)`` (k_sigma = 2.1460 /
      2.4477; equal axes reduce it to ``1.5175 / 1.7308 * RMSE_r``), valid only
      when min(RMSE_e, RMSE_n)/max >= 0.6 (``ce_form="nssda"``); below that
      NSSDA has no closed form and the values are NaN
      (``ce_form="elliptical_unsupported"``) — use the empirical CE;
    - ``le90_empirical``/``le95_empirical``: percentiles of |du|;
      ``le90_formula``/``le95_formula`` = 1.6449 / 1.9600 * RMSE_u.

    - ``rmse_r_robust`` = sqrt(R_e^2 + R_n^2) and ``rmse_3d_robust`` (adds
      R_u^2), where each axis term R = sqrt(median^2 + NMAD^2) is recomputed on
      this block's rows (so it can differ from the per-axis ``rmse_robust``
      when the axes are missing in different rows), and ``q632_r``, the
      63.2 % quantile of the radial error hypot(de, dn). ``nmad_e``,
      ``nmad_n``, ``nmad_u`` are the NMAD values inside those terms: when one
      is 0 its term reduces to abs(median), so check them (not the per-axis
      ``nmad``) before reporting the block's robust RMSE. These use the ``n`` rows finite in all
      three axes, WITHOUT the gate (robust statistics need none), so they do
      not change with ``nmad_mult``. 63.2 % = 1 - exp(-1) is the fraction of a
      zero-mean circular normal error inside RMSE_r, so ``q632_r`` is the
      radial counterpart of ``q683_abs``; the 68.3 % radial quantile is not.

    - ``ce90_about_median``, ``le90_about_median``: CE90 and LE90 after bias
      removal. The 90th percentile, over the gated rows, of the radial distance
      from the median vector (median_e, median_n), and of abs(du - median_u);
      the medians are those of the ``n`` rows finite in all three axes. These
      are precision measures. ``ce90_empirical`` and ``le90_empirical`` are
      the conventional accuracy values, about zero, and include the bias.
      ``median_e``, ``median_n``, ``median_u`` are the medians removed (they
      differ from the per-axis ``median`` when the axes are missing in
      different rows): report them beside the about-median values.

    ``"horizontal"``: the same horizontal statistics for a horizontal-only
    statement, on rows finite in E and N and gated on E and N only, so a U
    outlier or a missing U does not remove a row. The gates are computed on
    the rows finite in both E and N, which is the row selection of the
    standalone :func:`ce90` (the per-axis reports gate on each axis's own
    finite values, so they can differ when E and N are missing in different
    rows). Keys: ``n``, ``n_used``, ``n_outliers``, ``bias_2d``, ``rmse_r``,
    ``ce90_empirical``, ``ce95_empirical``, ``ce90_about_median`` (gated rows;
    medians from all ``n`` rows), and ``rmse_r_robust``, ``q632_r``,
    ``median_e``, ``median_n``, ``nmad_e``, ``nmad_n`` (all ``n`` rows).
    ``combined`` is not affected by this block and stays the block to use
    when horizontal and vertical numbers must describe one point set.

    No gate is applied by default: per-axis, combined and horizontal
    statistics then use all rows finite in the respective axes, and "gate"
    and "gated rows" above read as "all rows of the block". ``gate`` and
    ``nmad_mult`` select a gate for every block exactly as in
    :func:`error_report` (``nmad_mult`` alone = the ``"nmad_median"`` gate),
    with the row selections described above. Each block returns
    ``n_flagged``, the rows that the ``"nmad_median"`` gate with this
    multiplier would remove from it, whatever gate is applied. ``combined`` and ``horizontal``
    return the name in ``gate`` and the multiplier in ``gate_mult`` (the
    multiplier behind ``n_flagged`` when the gate is ``"none"``), so a saved report can state its
    own gate; the per-axis blocks stay all-numeric.

    Logs a warning when ``combined.n_used`` — the rows left after the joint
    gate, the sample every combined statistic is computed on — is below
    ``ASPRS_MIN_CHECKPOINTS`` (30, ASPRS Ed. 2), including zero. ``n`` (rows
    finite in all three axes, before the gate) is deliberately not the
    threshold count. Raises
    ``ValueError`` on mismatched lengths or non-1-D input. Empty/all-NaN
    input returns ``n_used=0`` with NaN statistics and ``ce_form=None``.
    """
    nmad_mult, gate = _resolve_gate(nmad_mult, gate)
    de = np.asarray(de, dtype="float64")
    dn = np.asarray(dn, dtype="float64")
    du = np.asarray(du, dtype="float64")
    if not (de.shape == dn.shape == du.shape) or de.ndim != 1:
        raise ValueError(
            "error_report_3d expects three 1-D arrays of equal length, got shapes "
            f"{de.shape}, {dn.shape}, {du.shape}"
        )
    axes = {k: error_report(v, nmad_mult=nmad_mult, gate=gate)
            for k, v in (("e", de), ("n", dn), ("u", du))}

    fin = np.isfinite(de) & np.isfinite(dn) & np.isfinite(du)
    # each axis gated on its own finite values (== the per-axis report's gate)
    keep = (gate_mask(de, nmad_mult, gate) & gate_mask(dn, nmad_mult, gate)
            & gate_mask(du, nmad_mult, gate))
    e, n, u = de[keep], dn[keep], du[keep]
    flag_keep = robust_mask(de, nmad_mult) & robust_mask(dn, nmad_mult) & robust_mask(du, nmad_mult)
    nan = float("nan")
    combined = dict(
        gate=gate, gate_mult=nmad_mult,
        n=int(fin.sum()), n_flagged=int(fin.sum() - flag_keep.sum()),
        n_used=int(e.size), n_outliers=int(fin.sum() - e.size),
        bias_2d=nan, bias_3d=nan, rmse_r=nan, rmse_3d=nan,
        ce90_empirical=nan, ce95_empirical=nan, ce90_formula=nan, ce95_formula=nan,
        ce_form=None,
        le90_empirical=nan, le95_empirical=nan, le90_formula=nan, le95_formula=nan,
        rmse_r_robust=nan, rmse_3d_robust=nan, q632_r=nan,
        ce90_about_median=nan, le90_about_median=nan,
        median_e=nan, median_n=nan, median_u=nan,
        nmad_e=nan, nmad_n=nan, nmad_u=nan,
    )
    if fin.any():
        # robust set: every row finite in all three axes, no gate
        mm = [med_nmad(v[fin]) for v in (de, dn, du)]
        rr = [float(np.hypot(*m)) for m in mm]
        combined.update(
            nmad_e=mm[0][1], nmad_n=mm[1][1], nmad_u=mm[2][1],
            rmse_r_robust=float(np.hypot(rr[0], rr[1])),
            rmse_3d_robust=float(np.sqrt(rr[0] ** 2 + rr[1] ** 2 + rr[2] ** 2)),
            q632_r=float(np.percentile(np.hypot(de[fin], dn[fin]), Q632)),
            median_e=float(np.median(de[fin])), median_n=float(np.median(dn[fin])),
            median_u=float(np.median(du[fin])),
        )
    if e.size < ASPRS_MIN_CHECKPOINTS:
        # post-gate count (n_used), the sample the combined stats describe; placed
        # before the size guard so zero usable rows (empty input, all non-finite,
        # disjoint per-axis gates) is reported loudly, not just as NaNs
        gated = gate != "none" and np.isfinite(nmad_mult)
        logger.warning(
            "error_report_3d: %d joint checkpoints%s (n_used), "
            "below the ASPRS Ed. 2 minimum of %d for a formal accuracy statement",
            e.size, " after the outlier gate" if gated else "", ASPRS_MIN_CHECKPOINTS)
    if e.size:
        rmse_e, rmse_n, rmse_u = (float(np.sqrt((v ** 2).mean())) for v in (e, n, u))
        r = np.hypot(e, n)
        hi, lo = max(rmse_e, rmse_n), min(rmse_e, rmse_n)
        nssda_ok = hi == 0 or lo / hi >= NSSDA_RMSE_RATIO_MIN
        if nssda_ok:
            half_sum = 0.5 * (rmse_e + rmse_n)
            ce90_f, ce95_f = CE90_PER_SIGMA * half_sum, CE95_PER_SIGMA * half_sum
        else:
            ce90_f = ce95_f = nan
        combined.update(
            bias_2d=float(np.hypot(e.mean(), n.mean())),
            bias_3d=float(np.sqrt(e.mean() ** 2 + n.mean() ** 2 + u.mean() ** 2)),
            rmse_r=float(np.hypot(rmse_e, rmse_n)),
            rmse_3d=float(np.sqrt(rmse_e ** 2 + rmse_n ** 2 + rmse_u ** 2)),
            ce90_empirical=float(np.percentile(r, 90)),
            ce95_empirical=float(np.percentile(r, 95)),
            ce90_formula=float(ce90_f), ce95_formula=float(ce95_f),
            ce_form="nssda" if nssda_ok else "elliptical_unsupported",
            le90_empirical=float(np.percentile(np.abs(u), 90)),
            le95_empirical=float(np.percentile(np.abs(u), 95)),
            le90_formula=LE90_PER_RMSE_Z * rmse_u, le95_formula=LE95_PER_RMSE_Z * rmse_u,
        )
        # after bias removal: about the medians of the rows finite in all three axes
        me, mn, mu = combined["median_e"], combined["median_n"], combined["median_u"]
        combined.update(
            ce90_about_median=float(np.percentile(np.hypot(e - me, n - mn), 90)),
            le90_about_median=float(np.percentile(np.abs(u - mu), 90)),
        )
    axes["combined"] = combined
    axes["horizontal"] = _horizontal_report(de, dn, nmad_mult, gate)
    return axes


def _horizontal_report(de, dn, nmad_mult: float, gate: str) -> dict:
    """Horizontal block of :func:`error_report_3d`: rows finite in E and N,
    each axis gate computed on those rows (the row selection of :func:`ce90`)."""
    nan = float("nan")
    fin = np.isfinite(de) & np.isfinite(dn)
    # gates computed on the rows finite in BOTH axes, exactly as ce90() does: a row
    # with E but no N is not part of a horizontal statement and must not set its gate
    ef, nf = de[fin], dn[fin]
    keep = gate_mask(ef, nmad_mult, gate) & gate_mask(nf, nmad_mult, gate)
    e, n = ef[keep], nf[keep]
    out = dict(
        gate=gate, gate_mult=nmad_mult,
        n=int(fin.sum()),
        n_flagged=int(fin.sum() - (robust_mask(ef, nmad_mult) & robust_mask(nf, nmad_mult)).sum()),
        n_used=int(e.size), n_outliers=int(fin.sum() - e.size),
        bias_2d=nan, rmse_r=nan, ce90_empirical=nan, ce95_empirical=nan,
        rmse_r_robust=nan, q632_r=nan, ce90_about_median=nan,
        median_e=nan, median_n=nan, nmad_e=nan, nmad_n=nan,
    )
    if fin.any():
        mm = [med_nmad(v) for v in (ef, nf)]
        rr = [float(np.hypot(*m)) for m in mm]
        out.update(nmad_e=mm[0][1], nmad_n=mm[1][1], rmse_r_robust=float(np.hypot(rr[0], rr[1])),
                   q632_r=float(np.percentile(np.hypot(de[fin], dn[fin]), Q632)),
                   median_e=float(np.median(ef)), median_n=float(np.median(nf)))
    if e.size:
        r = np.hypot(e, n)
        out.update(
            bias_2d=float(np.hypot(e.mean(), n.mean())),
            rmse_r=float(np.hypot(np.sqrt((e ** 2).mean()), np.sqrt((n ** 2).mean()))),
            ce90_empirical=float(np.percentile(r, 90)),
            ce95_empirical=float(np.percentile(r, 95)),
            ce90_about_median=float(np.percentile(
                np.hypot(e - out["median_e"], n - out["median_n"]), 90)),
        )
    return out


# Display names for the keys of error_report and error_report_3d: ONE table, so
# every figure, table and report prints a statistic under the same name. Each row
# is (display name, kind); kind is "count" (integer, no unit), "signed" (a length
# that can be negative, printed with its sign) or "length". Definitions and the
# rules on which name may be used for which value: docs/accuracy_conventions.md.
# The flags ``gate``, ``gate_mult`` and ``ce_form`` describe how a block was
# computed; they are not statistics and have no row.
STAT_LABELS = MappingProxyType({
    "n": ("n", "count"),
    "n_used": ("n used", "count"),
    "n_outliers": ("n outliers", "count"),
    "n_flagged": ("n flagged", "count"),
    "median": ("median", "signed"),
    "nmad": ("NMAD", "length"),
    "mean": ("mean", "signed"),
    "std": ("std", "length"),
    "rmse": ("RMSE", "length"),
    "le90": ("LE90", "length"),
    "le95": ("LE95", "length"),
    "rmse_robust": ("robust RMSE", "length"),
    "q683_abs": ("68.3% quantile of |error|", "length"),
    "q95_abs": ("95% quantile of |error|", "length"),
    "le90_about_median": ("LE90 about the median", "length"),
    "bias_2d": ("horizontal bias", "length"),
    "bias_3d": ("3D bias", "length"),
    "rmse_r": ("RMSE_r", "length"),
    "rmse_3d": ("RMSE_3D", "length"),
    "ce90_empirical": ("CE90", "length"),
    "ce95_empirical": ("CE95", "length"),
    "ce90_formula": ("CE90 from RMSE", "length"),
    "ce95_formula": ("CE95 from RMSE", "length"),
    "le90_empirical": ("LE90", "length"),
    "le95_empirical": ("LE95", "length"),
    "le90_formula": ("LE90 from RMSE", "length"),
    "le95_formula": ("LE95 from RMSE", "length"),
    "rmse_r_robust": ("robust RMSE_r", "length"),
    "rmse_3d_robust": ("robust RMSE_3D", "length"),
    "q632_r": ("63.2% quantile of radial error", "length"),
    "ce90_about_median": ("CE90 about the median", "length"),
    "median_e": ("median dE", "signed"),
    "median_n": ("median dN", "signed"),
    "median_u": ("median dU", "signed"),
    "nmad_e": ("NMAD dE", "length"),
    "nmad_n": ("NMAD dN", "length"),
    "nmad_u": ("NMAD dU", "length"),
})

# Keys whose value depends on the outlier gate (computed on the rows that pass
# it). Every other key uses all finite rows of its block.
GATED_STATS = frozenset({
    "n_used", "n_outliers", "mean", "std", "rmse", "le90", "le95", "le90_about_median",
    "bias_2d", "bias_3d", "rmse_r", "rmse_3d", "ce90_empirical", "ce95_empirical",
    "ce90_formula", "ce95_formula", "le90_empirical", "le95_empirical", "le90_formula",
    "le95_formula", "ce90_about_median",
})

BLOCK_LABELS = MappingProxyType({
    "e": "dE", "n": "dN", "u": "dU", "combined": "combined", "horizontal": "horizontal",
})


def gate_label(gate: str = "nmad_median", mult: float = 3.0) -> str:
    """Display name of an outlier gate: ``"3*NMAD gate about the median"``,
    ``"3*std gate about zero"`` or ``"no gate"`` (also for ``mult=np.inf``)."""
    if gate not in GATES:
        raise ValueError(f"gate must be one of {GATES}, got {gate!r}")
    mult = _check_nmad_mult(mult)
    if gate == "none" or not np.isfinite(mult):
        return "no gate"
    scale = "NMAD gate about the median" if gate == "nmad_median" else "std gate about zero"
    return f"{mult:g}*{scale}"


def stat_label(key: str, block: str | None = None, gate: str | None = None,
               nmad_mult: float = 3.0) -> str:
    """Display name of an :func:`error_report` / :func:`error_report_3d` key.

    A name alone does not say which block a value came from or which gate was
    applied, and the same key holds different values in the ``combined`` and
    ``horizontal`` blocks and under different gates. ``block`` (``"e"``,
    ``"n"``, ``"u"``, ``"combined"``, ``"horizontal"``) prefixes the block;
    ``gate`` (the report's ``gate`` value, with the ``nmad_mult`` it was called
    with) appends the gate to the keys that depend on it:
    ``stat_label("rmse", block="u", gate="std_zero")`` gives
    ``"dU RMSE (3*std gate about zero)"``. Keys that use all rows
    (``median``, ``rmse_robust``, ...) never get a gate suffix.

    Raises ``KeyError`` for a key with no row in ``STAT_LABELS``: a statistic
    this module does not define has no name here, and guessing one is how an
    about-median CE90 gets printed as "CE90".
    """
    try:
        name = STAT_LABELS[key][0]
    except KeyError:
        raise KeyError(f"{key!r} is not a statistic of groundcontrol.accuracy "
                       "(see STAT_LABELS)") from None
    if block is not None:
        if block not in BLOCK_LABELS:
            raise ValueError(f"block must be one of {tuple(BLOCK_LABELS)}, got {block!r}")
        name = f"{BLOCK_LABELS[block]} {name}"
    if gate is not None:
        suffix = gate_label(gate, nmad_mult)  # validates the gate name for every key
        if key in GATED_STATS:
            name = f"{name} ({suffix})"
    return name


def format_stat(key: str, value, unit: str = "m", decimals: int = 2, label: bool = True,
                block: str | None = None, gate: str | None = None,
                nmad_mult: float = 3.0) -> str:
    """One statistic as text: ``format_stat("rmse_robust", 0.1523)`` gives
    ``"robust RMSE 0.15 m"``.

    Counts print as integers without a unit (a non-integer or infinite count
    raises ``ValueError``); medians and the mean print with their sign; ``None`` and
    NaN print as ``n/a`` and an infinite value as ``inf``. ``unit`` is
    appended with surrounding whitespace stripped (the reports do not know
    the unit of their input).
    ``block``, ``gate`` and ``nmad_mult`` go to :func:`stat_label`.
    ``label=False`` returns the value and unit alone, for table cells under a
    :func:`stat_label` header.
    """
    name = stat_label(key, block=block, gate=gate, nmad_mult=nmad_mult)
    kind = STAT_LABELS[key][1]
    v = float("nan") if value is None else float(value)
    if np.isnan(v):
        text = "n/a"
    elif kind == "count":
        if not np.isfinite(v) or v != int(v):
            raise ValueError(f"{key} is a count, got {value!r}")
        text = f"{int(v)}"
    else:
        num = f"{v:{'+' if kind == 'signed' else ''}.{decimals}f}"
        if float(num) == 0:  # no "-0.00"
            num = f"{0.0:{'+' if kind == 'signed' else ''}.{decimals}f}"
        text = f"{num} {unit.strip()}".rstrip()
    return f"{name} {text}" if label else text
