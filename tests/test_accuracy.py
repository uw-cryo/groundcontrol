"""accuracy.py tests — hand-computed fixtures for the plan A5 primitives (B8 contract)."""

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest

import groundcontrol.accuracy as accuracy
from groundcontrol.accuracy import med_nmad, resid_stats, robust_normalize


# ---------------------------------------------------------------------------
# med_nmad — pinned contract: 1-D Series/array in, (float, float) out (B8)
# ---------------------------------------------------------------------------

def test_med_nmad_hand_computed():
    # [1,2,3,4,100]: median 3; |a-3| = [2,1,0,1,97] -> MAD 1 -> NMAD 1.4826
    med, nmad = med_nmad([1.0, 2.0, 3.0, 4.0, 100.0])
    assert med == 3.0
    assert nmad == pytest.approx(1.4826)


def test_med_nmad_returns_float_tuple():
    out = med_nmad(pd.Series([1.0, 2.0, 3.0]))
    assert isinstance(out, tuple) and len(out) == 2
    assert isinstance(out[0], float) and isinstance(out[1], float)


def test_med_nmad_ignores_nonfinite():
    med, nmad = med_nmad([1.0, np.nan, 2.0, np.inf, 3.0, 4.0, 100.0])
    assert med == 3.0 and nmad == pytest.approx(1.4826)


def test_med_nmad_empty_and_all_nan():
    assert all(np.isnan(v) for v in med_nmad([]))
    assert all(np.isnan(v) for v in med_nmad([np.nan, np.nan]))


def test_med_nmad_rejects_2d_input():
    """B8: the Series-vs-DataFrame ambiguity is resolved by rejecting non-1-D."""
    with pytest.raises(ValueError, match="1-D"):
        med_nmad(np.ones((3, 2)))
    with pytest.raises(ValueError, match="1-D"):
        med_nmad(pd.DataFrame({"a": [1.0], "b": [2.0]}))


# ---------------------------------------------------------------------------
# resid_stats — hand-computed, and single-source-of-truth for the constant
# ---------------------------------------------------------------------------

def test_resid_stats_hand_computed():
    # a = [1,2,3,4,100]: mean 22; std = sqrt(1522); rmse = sqrt(2006)
    st = resid_stats([1.0, 2.0, 3.0, 4.0, 100.0])
    assert st["n"] == 5
    assert st["median"] == 3.0
    assert st["mean"] == pytest.approx(22.0)
    assert st["nmad"] == pytest.approx(1.4826)
    assert st["std"] == pytest.approx(np.sqrt(1522.0))
    assert st["rmse"] == pytest.approx(np.sqrt(2006.0))


def test_resid_stats_symmetric_case():
    # [-1, 0, 1]: median 0, mean 0, MAD 1 -> NMAD 1.4826, std = rmse = sqrt(2/3)
    st = resid_stats([-1.0, 0.0, 1.0])
    assert st["median"] == 0.0 and st["mean"] == 0.0
    assert st["nmad"] == pytest.approx(1.4826)
    assert st["std"] == pytest.approx(np.sqrt(2.0 / 3.0))
    assert st["rmse"] == pytest.approx(np.sqrt(2.0 / 3.0))


def test_resid_stats_ignores_nan_and_empty():
    st = resid_stats([np.nan, 1.0, np.nan])
    assert st["n"] == 1 and st["median"] == 1.0
    st0 = resid_stats([])
    assert st0["n"] == 0
    assert all(np.isnan(st0[k]) for k in ("median", "mean", "nmad", "std", "rmse"))


def test_resid_stats_calls_med_nmad(monkeypatch):
    """B8: one source of truth for the 1.4826 constant — resid_stats must delegate."""
    sentinel = (123.0, 456.0)
    monkeypatch.setattr(accuracy, "med_nmad", lambda s: sentinel)
    st = accuracy.resid_stats([1.0, 2.0, 3.0])
    assert st["median"] == 123.0 and st["nmad"] == 456.0


# ---------------------------------------------------------------------------
# robust_normalize — the outlier filter
# ---------------------------------------------------------------------------

def _gdf(values):
    return gpd.GeoDataFrame(
        {"dh": values},
        geometry=gpd.points_from_xy(np.arange(len(values)), np.zeros(len(values))),
        crs="EPSG:4326",
    )


def test_robust_normalize_filters_outlier():
    # inliers ~0; 30 m blunder is way beyond 3*NMAD
    gdf = _gdf([0.1, -0.2, 0.05, -0.05, 0.15, 30.0])
    mask = robust_normalize(gdf, "dh", nmad_mult=3.0)
    assert mask.dtype == bool
    assert list(mask) == [True, True, True, True, True, False]


def test_robust_normalize_nan_rows_excluded():
    gdf = _gdf([0.1, np.nan, 0.05, 25.0])
    mask = robust_normalize(gdf, "dh")
    assert not mask.iloc[1] and not mask.iloc[3]
    assert mask.iloc[0] and mask.iloc[2]


def test_robust_normalize_preserves_index():
    gdf = _gdf([0.0, 0.1, 40.0]).set_index(pd.Index([10, 20, 30]))
    mask = robust_normalize(gdf, "dh")
    assert list(mask.index) == [10, 20, 30]
    assert bool(mask.loc[10]) and not bool(mask.loc[30])


def test_robust_normalize_inclusive_boundary_matches_error_report():
    """One gate: robust_normalize keeps a value exactly AT the bound, like
    error_report (was strict < before the consolidation)."""
    # median 0.0, MAD 1.0 -> NMAD exactly 1.4826; last value sits exactly at 3*NMAD
    v = [0.0, 1.0, -1.0, 2.0, -2.0, 0.0, 0.0, 3 * 1.4826]
    med, nmad = accuracy.med_nmad(v)
    assert med == 0.0 and nmad == 1.4826
    mask = robust_normalize(_gdf(v), "dh", nmad_mult=3.0)
    assert bool(mask.iloc[-1])  # strict '<' (pre-consolidation) rejected it
    assert accuracy.error_report(v, gate="nmad_median")["n_outliers"] == 0


def test_robust_normalize_inf_with_zero_nmad_keeps_all(caplog):
    """Copilot, PR #33: inf * 0 gave NaN bounds and an all-False mask."""
    mask = robust_normalize(_gdf([1.0, 1.0, 1.0, 2.0, np.nan]), "dh", nmad_mult=np.inf)
    assert list(mask) == [True, True, True, True, False]
    mask3 = robust_normalize(_gdf([1.0, 1.0, 1.0, 2.0]), "dh", nmad_mult=3.0)
    assert mask3.all()  # NMAD == 0 -> no gate, same as error_report


def test_robust_mask_contract():
    a = np.array([0.0, 0.1, -0.1, np.nan, 50.0, np.inf])
    m = accuracy.robust_mask(a)
    assert m.dtype == bool and m.shape == a.shape
    assert list(m) == [True, True, True, False, False, False]
    assert list(accuracy.robust_mask(a, nmad_mult=np.inf)) == [True, True, True, False, True, False]
    assert not accuracy.robust_mask([np.nan, np.nan]).any()
    assert accuracy.robust_mask([]).size == 0
    with pytest.raises(ValueError, match="1-D"):
        accuracy.robust_mask([[1.0, 2.0]])


def test_robust_normalize_uses_med_nmad(monkeypatch):
    """One source of truth (B8): the bounds come from med_nmad."""
    monkeypatch.setattr(accuracy, "med_nmad", lambda s: (0.0, 1.0))
    mask = accuracy.robust_normalize(_gdf([2.9, 3.1, -2.9, -3.1]), "dh", nmad_mult=3.0)
    assert list(mask) == [True, False, True, False]


# ---------------------------------------------------------------------------
# error_report_3d — three-axis / combined report (ASPRS Ed. 2 Annex C factors)
# ---------------------------------------------------------------------------

def test_accuracy_factors_match_normal_theory():
    """Independent recomputation: the module constants are the Rayleigh and
    normal quantiles they claim to be (ASPRS prints 1.5175 for 1.51743, so 1e-4)."""
    from scipy.stats import norm
    ce90_sigma = np.sqrt(-2 * np.log(0.1))   # Rayleigh 90th pct, circular normal
    ce95_sigma = np.sqrt(-2 * np.log(0.05))
    assert accuracy.CE90_PER_SIGMA == pytest.approx(ce90_sigma, abs=1e-4)
    assert accuracy.CE95_PER_SIGMA == pytest.approx(ce95_sigma, abs=1e-4)
    assert accuracy.CE90_PER_RMSE_R == pytest.approx(ce90_sigma / np.sqrt(2), abs=1e-4)
    assert accuracy.CE95_PER_RMSE_R == pytest.approx(ce95_sigma / np.sqrt(2), abs=1e-4)
    assert accuracy.LE90_PER_RMSE_Z == pytest.approx(norm.ppf(0.95), abs=1e-4)
    assert accuracy.LE95_PER_RMSE_Z == pytest.approx(norm.ppf(0.975), abs=1e-4)


def test_error_report_3d_hand_computed_ratio_below_nssda_limit():
    # zero-mean, symmetric; per-axis RMSE 1, 2, 3 -> horizontal ratio 0.5 < 0.6:
    # NSSDA has no closed form, so formula CE is NaN and the empirical CE stands
    de, dn, du = [1, -1, 1, -1], [2, -2, 2, -2], [3, -3, 3, -3]
    rep = accuracy.error_report_3d(de, dn, du)
    assert set(rep) == {"e", "n", "u", "combined", "horizontal"}
    assert rep["e"]["rmse"] == 1.0 and rep["n"]["rmse"] == 2.0 and rep["u"]["rmse"] == 3.0
    c = rep["combined"]
    assert c["n"] == 4 and c["n_used"] == 4 and c["n_outliers"] == 0
    assert c["bias_2d"] == 0.0 and c["bias_3d"] == 0.0
    assert c["rmse_r"] == pytest.approx(np.sqrt(5))
    assert c["rmse_3d"] == pytest.approx(np.sqrt(14))
    assert c["ce_form"] == "elliptical_unsupported"
    assert np.isnan(c["ce90_formula"]) and np.isnan(c["ce95_formula"])
    assert c["ce90_empirical"] == pytest.approx(np.sqrt(5))  # every radial error is sqrt(5)
    assert c["le90_formula"] == pytest.approx(accuracy.LE90_PER_RMSE_Z * 3)
    assert c["le95_formula"] == pytest.approx(accuracy.LE95_PER_RMSE_Z * 3)
    assert c["le90_empirical"] == 3.0


def test_error_report_3d_nssda_half_sum_unequal_axes():
    # RMSE_e 1.0, RMSE_n 0.8 (ratio 0.8, in range): CE = k * 0.5 * (1.0 + 0.8) = k * 0.9,
    # which differs from the circular k_r * rmse_r = k_r * 1.2806 -> pins the half-sum form
    de, dn, du = [1, -1] * 10, [0.8, -0.8] * 10, [0.0] * 20
    c = accuracy.error_report_3d(de, dn, du)["combined"]
    assert c["ce_form"] == "nssda"
    assert c["ce90_formula"] == pytest.approx(2.1460 * 0.9)
    assert c["ce95_formula"] == pytest.approx(2.4477 * 0.9)
    assert c["ce95_formula"] != pytest.approx(1.7308 * np.hypot(1.0, 0.8))


def test_error_report_3d_nssda_ratio_boundary():
    # ratio exactly 0.6 is in range (>=); 0.59 is not
    n = 20
    ok = accuracy.error_report_3d([1, -1] * 10, [0.6, -0.6] * 10, [0.0] * n)["combined"]
    assert ok["ce_form"] == "nssda" and ok["ce95_formula"] == pytest.approx(2.4477 * 0.8)
    bad = accuracy.error_report_3d([1, -1] * 10, [0.59, -0.59] * 10, [0.0] * n)["combined"]
    assert bad["ce_form"] == "elliptical_unsupported" and np.isnan(bad["ce95_formula"])


def test_error_report_3d_circular_form_recovers_ce90_sigma():
    # equal per-axis RMSE 1 -> half-sum 1 -> CE90 = 2.1460 (= 1.5175 * sqrt(2) * 1)
    v = [1, -1] * 10
    c = accuracy.error_report_3d(v, v, v)["combined"]
    assert c["ce_form"] == "nssda"
    assert c["ce90_formula"] == pytest.approx(2.1460, abs=1e-4)
    assert c["ce95_formula"] == pytest.approx(2.4477, abs=1e-4)
    assert c["ce95_formula"] == pytest.approx(accuracy.CE95_PER_RMSE_R * c["rmse_r"], abs=1e-4)


def test_error_report_3d_nssda_formula_vs_exact_bivariate_normal():
    """The module's formula CE95 on a large zero-mean bivariate-normal sample
    (ratio 0.8, inside the NSSDA range) is within 5% of the sample's exact 95%
    radius; at ratio 0.3 (outside) the module reports NaN, not a biased value.
    The 5% bound holds near 0.8 only (round-1 integration: -5.9% at 0.6)."""
    rng = np.random.default_rng(42)
    N = 400_000
    x, y = rng.normal(0, 1.0, N), rng.normal(0, 0.8, N)
    c = accuracy.error_report_3d(x, y, np.zeros(N))["combined"]
    assert c["ce_form"] == "nssda"
    assert abs(c["ce95_formula"] / c["ce95_empirical"] - 1) < 0.05
    y3 = rng.normal(0, 0.3, N)
    c3 = accuracy.error_report_3d(x, y3, np.zeros(N))["combined"]
    assert c3["ce_form"] == "elliptical_unsupported" and np.isnan(c3["ce95_formula"])
    assert np.isfinite(c3["ce95_empirical"])


def test_error_report_3d_warns_below_asprs_minimum(caplog):
    import logging
    assert accuracy.ASPRS_MIN_CHECKPOINTS == 30  # Ed. 2 (2023) Change #5
    with caplog.at_level(logging.WARNING, logger="groundcontrol.accuracy"):
        accuracy.error_report_3d([0.1, -0.1, 0.2], [0.1, 0.0, -0.1], [0.0, 0.1, 0.2])
    assert "below the ASPRS Ed. 2 minimum of 30" in caplog.text


def test_error_report_3d_warning_counts_post_gate_rows(caplog):
    """The threshold is n_used (after the joint gate), not n: 30 finite rows with
    one gated blunder is a 29-point sample and must warn (Copilot, PR #30)."""
    import logging
    base = np.array([0.1, -0.1] * 15)  # median 0, NMAD 0.148, gate +-0.445: all kept
    de, dn, du = base.copy(), base.copy(), base.copy()
    du[0] = 50.0
    with caplog.at_level(logging.WARNING, logger="groundcontrol.accuracy"):
        c = accuracy.error_report_3d(de, dn, du, gate="nmad_median")["combined"]
    assert c["n"] == 30 and c["n_used"] == 29
    assert "29 joint checkpoints after the outlier gate" in caplog.text
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger="groundcontrol.accuracy"):
        c = accuracy.error_report_3d(base, base, base, gate="nmad_median")["combined"]
    assert c["n"] == 30 and c["n_used"] == 30 and "below the ASPRS" not in caplog.text


def test_error_report_3d_bias_inflates_rmse_not_removed():
    # constant offset (1, 0, 2): bias_2d 1, bias_3d sqrt(5); rmse == |bias| per axis
    n = 10
    c = accuracy.error_report_3d([1.0] * n, [0.0] * n, [2.0] * n)["combined"]
    assert c["bias_2d"] == 1.0 and c["bias_3d"] == pytest.approx(np.sqrt(5))
    assert c["rmse_r"] == 1.0 and c["rmse_3d"] == pytest.approx(np.sqrt(5))
    assert c["le90_formula"] == pytest.approx(accuracy.LE90_PER_RMSE_Z * 2)


def test_error_report_3d_joint_gate_uses_one_point_set():
    """A U-only blunder drops out of the combined set but stays in the E report."""
    rng = np.random.default_rng(0)
    de, dn = rng.normal(0, 0.1, 50), rng.normal(0, 0.1, 50)
    du = rng.normal(0, 0.1, 50)
    du[7] = 50.0
    rep = accuracy.error_report_3d(de, dn, du, gate="nmad_median")
    assert rep["u"]["n_outliers"] == 1 and rep["e"]["n_outliers"] == 0
    c = rep["combined"]
    assert c["n_used"] == 49 and c["n_outliers"] == 1
    assert c["le90_empirical"] < 1.0
    # combined horizontal stats exclude the blunder row even though E/N were fine there
    keep = np.ones(50, bool)
    keep[7] = False
    assert c["rmse_r"] == pytest.approx(
        np.hypot(np.sqrt((de[keep] ** 2).mean()), np.sqrt((dn[keep] ** 2).mean())))


def test_error_report_3d_gate_uses_each_axis_own_finite_set():
    """M3 (review round 1): the joint gate must equal the per-axis report's gate,
    computed on that axis's own finite values, not on the finite-in-all subset."""
    de = np.array([0, .1, -.1, .2, -.2, .35, .3, .3, .3])
    dn = np.zeros(9)
    du = np.zeros(9)
    du[[0, 1, 2]] = np.nan
    rep = accuracy.error_report_3d(de, dn, du, gate="nmad_median")
    assert rep["e"]["n_outliers"] == 0
    c = rep["combined"]
    assert c["n"] == 6 and c["n_used"] == 6 and c["n_outliers"] == 0


def test_error_report_3d_nonfinite_rows_dropped_and_counted():
    de = [0.1, np.nan, 0.2, -0.1]
    dn = [0.0, 0.1, np.inf, 0.1]
    du = [0.2, 0.1, 0.0, -0.2]
    c = accuracy.error_report_3d(de, dn, du)["combined"]
    assert c["n"] == 2 and c["n_used"] == 2  # rows 0 and 3 only


def test_error_report_3d_empty_returns_nan(caplog):
    import logging
    with caplog.at_level(logging.WARNING, logger="groundcontrol.accuracy"):
        c = accuracy.error_report_3d([], [], [])["combined"]
    assert "0 joint checkpoints (n_used), below" in caplog.text  # ungated call: no gate named
    assert c["n"] == 0 and c["n_used"] == 0 and c["ce_form"] is None
    assert np.isnan(c["rmse_r"]) and np.isnan(c["ce90_formula"]) and np.isnan(c["le90_empirical"])


def test_error_report_3d_rejects_mismatched_lengths():
    with pytest.raises(ValueError, match="equal length"):
        accuracy.error_report_3d([1.0, 2.0], [1.0], [1.0, 2.0])


# ---------------------------------------------------------------------------
# nmad_mult validation and the empty-gate path (geocalval report, 2026-09-24)
# ---------------------------------------------------------------------------

def test_error_report_empty_gate_returns_nan_block(caplog):
    """nmad_mult below 1/NMAD_CONSTANT can reject every residual: used to raise
    IndexError from np.percentile; now the NaN block with n_used=0 + a warning."""
    import logging
    with caplog.at_level(logging.WARNING, logger="groundcontrol.accuracy"):
        rep = accuracy.error_report(np.array([0.0, 10.0]), nmad_mult=0.1)
    assert rep["n"] == 2 and rep["n_used"] == 0 and rep["n_outliers"] == 2
    assert rep["median"] == 5.0 and rep["nmad"] == pytest.approx(5 * 1.4826)
    assert all(np.isnan(rep[k]) for k in ("mean", "std", "rmse", "le90", "le95"))
    assert "rejected all 2 residuals" in caplog.text


def test_error_report_3d_empty_gate_does_not_raise():
    rep = accuracy.error_report_3d([0.0, 10.0], [0.0, 10.0], [0.0, 10.0], nmad_mult=0.1)
    assert rep["e"]["n_used"] == 0 and rep["combined"]["n_used"] == 0
    assert np.isnan(rep["combined"]["rmse_r"])


@pytest.mark.parametrize("bad", [0.0, -1.0, float("nan")])
def test_gated_functions_reject_bad_nmad_mult(bad):
    v = [0.0, 1.0, 2.0]
    with pytest.raises(ValueError, match="nmad_mult"):
        accuracy.error_report(v, nmad_mult=bad)
    with pytest.raises(ValueError, match="nmad_mult"):
        accuracy.ce90(v, v, nmad_mult=bad)
    with pytest.raises(ValueError, match="nmad_mult"):
        accuracy.error_report_3d(v, v, v, nmad_mult=bad)
    with pytest.raises(ValueError, match="nmad_mult"):
        accuracy.robust_normalize(_gdf(v), "dh", nmad_mult=bad)


def test_small_but_valid_nmad_mult_still_accepted():
    # 0.5 < 1/1.4826 is legal (not rejected): [0..4] has median 2, NMAD 1.4826,
    # gate +-0.741 keeps only the median -> n_used 1, no exception
    rep = accuracy.error_report([0.0, 1.0, 2.0, 3.0, 4.0], nmad_mult=0.5)
    assert rep["n_used"] == 1 and rep["n_outliers"] == 4 and rep["mean"] == 2.0


def test_nmad_mult_inf_disables_gate_everywhere():
    """np.inf is the documented no-gate spelling (geocalval's ungated "raw" row);
    v0.2.1 refused it, which was a regression from v0.2.0."""
    v = np.array([0.0, 0.1, -0.1, 0.2, 50.0])  # 50 is a 3-NMAD outlier
    gated = accuracy.error_report(v, gate="nmad_median")
    raw = accuracy.error_report(v, nmad_mult=np.inf)
    assert gated["n_outliers"] == 1 and raw["n_outliers"] == 0 and raw["n_used"] == 5
    assert raw["rmse"] == pytest.approx(np.sqrt((v ** 2).mean()))
    assert raw["median"] == gated["median"] and raw["nmad"] == gated["nmad"]
    assert accuracy.ce90(v, v, nmad_mult=np.inf) == pytest.approx(np.percentile(np.hypot(v, v), 90))
    assert accuracy.robust_normalize(_gdf(list(v)), "dh", nmad_mult=np.inf).all()
    c = accuracy.error_report_3d(v, v, v, nmad_mult=np.inf)["combined"]
    assert c["n_used"] == 5 and c["n_outliers"] == 0
    assert c["rmse_r"] == pytest.approx(np.hypot(raw["rmse"], raw["rmse"]))


# ---------------------------------------------------------------------------
# robust single-number measures: sqrt(median^2 + NMAD^2) and |error| quantiles
# ---------------------------------------------------------------------------

def test_error_report_robust_keys_hand_computed():
    v = np.array([-1.0, 0.0, 1.0, 2.0, 3.0])  # median 1, MAD 1 -> NMAD 1.4826
    r = accuracy.error_report(v)
    assert r["rmse_robust"] == pytest.approx(np.sqrt(1.0 + 1.4826 ** 2), rel=1e-12)
    assert r["q683_abs"] == pytest.approx(np.percentile([1.0, 0.0, 1.0, 2.0, 3.0], 68.3))
    assert r["q95_abs"] == pytest.approx(np.percentile(np.abs(v), 95))


def test_error_report_robust_keys_equal_rmse_for_normal_errors():
    """Biased normal: sqrt(median^2 + NMAD^2) recovers RMSE = sqrt(mu^2 + sigma^2);
    the 68.3 % |error| quantile does so only without bias."""
    rng = np.random.default_rng(7)
    z = rng.normal(0.0, 2.0, 400_000)
    r0 = accuracy.error_report(z, nmad_mult=np.inf)
    assert r0["rmse_robust"] == pytest.approx(r0["rmse"], rel=0.01)
    assert r0["q683_abs"] == pytest.approx(r0["rmse"], rel=0.01)
    rb = accuracy.error_report(z + 3.0, nmad_mult=np.inf)
    assert rb["rmse"] == pytest.approx(np.sqrt(13.0), rel=0.01)
    assert rb["rmse_robust"] == pytest.approx(rb["rmse"], rel=0.01)
    assert abs(rb["q683_abs"] - rb["rmse"]) > 0.05 * rb["rmse"]


def test_error_report_robust_keys_ignore_gate_and_outliers():
    rng = np.random.default_rng(3)
    z = rng.normal(0.5, 1.0, 20_000)
    dirty = np.concatenate([z, np.full(1000, 500.0), [np.nan]])
    clean, a, b = (accuracy.error_report(x, nmad_mult=m)
                   for x, m in ((z, 3.0), (dirty, 3.0), (dirty, np.inf)))
    for k in ("rmse_robust", "q683_abs", "q95_abs", "median", "nmad"):
        assert a[k] == b[k]  # the gate does not touch the robust set
    assert b["rmse"] > 100 and a["rmse_robust"] == pytest.approx(clean["rmse_robust"], rel=0.08)


def test_error_report_robust_keys_empty_and_all_rejected():
    r = accuracy.error_report([np.nan, np.inf])
    assert r["n"] == 0 and all(np.isnan(r[k]) for k in ("rmse_robust", "q683_abs", "q95_abs"))
    # a gate that rejects every value: no parametric set, the robust set still describes the input
    r = accuracy.error_report([1.0, 2.0, 4.0, 5.0], nmad_mult=1e-6)
    assert r["n_used"] == 0 and np.isnan(r["rmse"])
    assert r["rmse_robust"] == pytest.approx(np.hypot(3.0, 1.4826 * 1.5))
    assert r["q95_abs"] == pytest.approx(np.percentile([1.0, 2.0, 4.0, 5.0], 95))


def test_error_report_3d_robust_combined_and_q632():
    rng = np.random.default_rng(11)
    N = 300_000
    e, n, u = rng.normal(0, 1.5, N), rng.normal(0, 1.5, N), rng.normal(0, 0.7, N)
    rep = accuracy.error_report_3d(e, n, u, nmad_mult=np.inf)
    c = rep["combined"]
    assert c["rmse_r_robust"] == pytest.approx(
        np.hypot(rep["e"]["rmse_robust"], rep["n"]["rmse_robust"]), rel=1e-12)
    assert c["rmse_3d_robust"] == pytest.approx(
        np.sqrt(c["rmse_r_robust"] ** 2 + rep["u"]["rmse_robust"] ** 2), rel=1e-12)
    # zero-mean circular normal: all three agree with RMSE_r; the 68.3 % radial quantile does not
    assert c["rmse_r_robust"] == pytest.approx(c["rmse_r"], rel=0.01)
    assert c["q632_r"] == pytest.approx(c["rmse_r"], rel=0.01)
    assert np.percentile(np.hypot(e, n), 68.3) > 1.04 * c["rmse_r"]
    # gate-independent
    g = accuracy.error_report_3d(e, n, u, gate="nmad_median")["combined"]
    assert all(g[k] == c[k] for k in ("rmse_r_robust", "rmse_3d_robust", "q632_r"))


def test_error_report_3d_horizontal_block_ignores_u():
    rng = np.random.default_rng(5)
    N = 5000
    e, n, u = rng.normal(0.2, 1.0, N), rng.normal(-0.1, 1.0, N), rng.normal(0, 0.3, N)
    u[:400] = 50.0       # U outliers
    u[400:500] = np.nan  # missing U
    rep = accuracy.error_report_3d(e, n, u, gate="nmad_median")
    c, h = rep["combined"], rep["horizontal"]
    assert set(h) == {"gate", "gate_mult", "n", "n_flagged", "n_used", "n_outliers", "bias_2d", "rmse_r", "ce90_empirical",
                      "ce95_empirical", "rmse_r_robust", "q632_r", "ce90_about_median",
                      "median_e", "median_n", "nmad_e", "nmad_n"}
    assert h["n"] == N and c["n"] == N - 100
    assert h["n_used"] - c["n_used"] > 350  # the joint gate drops the U-outlier rows
    # same rows as the standalone ce90 (E/N-only gate)
    assert h["ce90_empirical"] == pytest.approx(accuracy.ce90(e, n, gate="nmad_median"), rel=1e-12)
    keep = accuracy.robust_mask(e) & accuracy.robust_mask(n)
    assert h["n_used"] == int(keep.sum())
    assert h["rmse_r"] == pytest.approx(
        np.hypot(np.sqrt((e[keep] ** 2).mean()), np.sqrt((n[keep] ** 2).mean())), rel=1e-12)
    assert h["rmse_r_robust"] == pytest.approx(
        np.hypot(accuracy.error_report(e, gate="nmad_median")["rmse_robust"],
                 accuracy.error_report(n, gate="nmad_median")["rmse_robust"]), rel=1e-12)
    # with complete, U-clean input the two blocks agree
    rep2 = accuracy.error_report_3d(e, n, np.zeros(N))
    for k in set(rep2["horizontal"]) - {"gate", "gate_mult"}:
        assert rep2["horizontal"][k] == pytest.approx(rep2["combined"][k], rel=1e-12), k


def test_error_report_3d_horizontal_block_empty():
    h = accuracy.error_report_3d([np.nan], [1.0], [1.0])["horizontal"]
    assert h["n"] == 0 and h["n_used"] == 0 and np.isnan(h["rmse_r_robust"])


def test_error_report_3d_horizontal_block_rows_match_ce90_with_mismatched_nan():
    """Rows with E but no N are not part of the horizontal statement and must not
    set the E gate (they did in the first version: n_used 0, NaN statistics)."""
    e = np.r_[[0, .1, -.1, .2, -.2, .05], 10 + np.linspace(-.5, .5, 10)]
    n = np.r_[[0, .1, -.1, .2, -.2, .05], np.full(10, np.nan)]
    rep = accuracy.error_report_3d(e, n, np.zeros_like(e), gate="nmad_median")
    h = rep["horizontal"]
    assert h["n"] == 6 and h["n_used"] == 6
    assert h["ce90_empirical"] == pytest.approx(accuracy.ce90(e, n, gate="nmad_median"), rel=1e-12)
    assert h["rmse_r"] == pytest.approx(np.sqrt(2 * (e[:6] ** 2).mean()))
    assert rep["e"]["n"] == 16  # the per-axis report still describes every finite E


def test_error_report_3d_horizontal_block_without_any_u():
    rng = np.random.default_rng(2)
    e, n = rng.normal(0, 1, 50), rng.normal(0, 1, 50)
    rep = accuracy.error_report_3d(e, n, np.full(50, np.nan))
    assert rep["combined"]["n"] == 0 and np.isnan(rep["combined"]["rmse_r_robust"])
    h = rep["horizontal"]
    assert h["n"] == 50 and h["n_used"] > 40 and np.isfinite(h["rmse_r"])
    assert h["rmse_r_robust"] == pytest.approx(
        np.hypot(rep["e"]["rmse_robust"], rep["n"]["rmse_robust"]), rel=1e-12)


def test_combined_robust_terms_use_the_block_rows():
    rng = np.random.default_rng(4)
    e, n, u = rng.normal(0, 1, 2000), rng.normal(0, 1, 2000), rng.normal(0, 1, 2000)
    u[e > 1.5] = np.nan
    rep = accuracy.error_report_3d(e, n, u)
    fin = np.isfinite(u)
    want = np.hypot(accuracy.error_report(e[fin])["rmse_robust"],
                    accuracy.error_report(n[fin])["rmse_robust"])
    assert rep["combined"]["rmse_r_robust"] == pytest.approx(want, rel=1e-12)
    assert rep["horizontal"]["rmse_r_robust"] > 1.02 * rep["combined"]["rmse_r_robust"]


def test_rmse_robust_reduces_to_abs_median_when_nmad_is_zero():
    """Documented limit: quantized residuals with NMAD == 0."""
    x = np.round(np.random.default_rng(0).normal(0, 0.03, 1000), 1)
    r = accuracy.error_report(x)
    assert r["nmad"] == 0.0 and r["rmse_robust"] == abs(r["median"]) and r["rmse"] > 0.02


# ---------------------------------------------------------------------------
# CE90 / LE90 after bias removal (about the median)
# ---------------------------------------------------------------------------

def test_about_median_keys_remove_a_constant_bias():
    rng = np.random.default_rng(21)
    N = 20_000
    e0, n0, u0 = rng.normal(0, 1, N), rng.normal(0, 1, N), rng.normal(0, 0.5, N)
    base = accuracy.error_report_3d(e0, n0, u0)
    rep = accuracy.error_report_3d(e0 + 3.0, n0 - 4.0, u0 + 2.0)
    for blk in ("horizontal", "combined"):
        # a constant offset moves the conventional CE90 and leaves the about-median one alone
        assert rep[blk]["ce90_about_median"] == pytest.approx(base[blk]["ce90_about_median"],
                                                              rel=1e-9)
        assert rep[blk]["ce90_empirical"] > 5.0 > 2.5 > rep[blk]["ce90_about_median"]
    assert rep["combined"]["le90_about_median"] == pytest.approx(
        base["combined"]["le90_about_median"], rel=1e-9)
    assert rep["u"]["le90_about_median"] == pytest.approx(base["u"]["le90_about_median"], rel=1e-9)
    assert rep["u"]["le90"] > 2.0 > 1.0 > rep["u"]["le90_about_median"]
    # circular normal, sigma 1: 90 % radius = sqrt(-2 ln 0.1) = 2.146 (gate trims it slightly)
    assert base["horizontal"]["ce90_about_median"] == pytest.approx(2.146, rel=0.03)


def test_about_median_keys_hand_computed():
    e = np.array([0.0, 1.0, 2.0, 3.0, 10.0])
    n = np.array([1.0, 1.0, 1.0, 1.0, 1.0])
    u = np.array([-2.0, -1.0, 0.0, 1.0, 2.0])
    rep = accuracy.error_report_3d(e, n, u, nmad_mult=np.inf)
    want_r = np.percentile(np.abs(e - 2.0), 90)  # median_e 2, median_n 1 -> |de - 2|
    assert rep["horizontal"]["ce90_about_median"] == pytest.approx(want_r)
    assert rep["combined"]["ce90_about_median"] == pytest.approx(want_r)
    assert rep["combined"]["le90_about_median"] == pytest.approx(np.percentile(np.abs(u), 90))
    assert rep["e"]["le90_about_median"] == pytest.approx(want_r)
    # gated: the 10.0 row is rejected, the median (2.0, from all finite rows) stays
    g = accuracy.error_report_3d(e, n, u, gate="nmad_median")
    assert g["horizontal"]["n_used"] == 4
    assert g["horizontal"]["ce90_about_median"] == pytest.approx(
        np.percentile(np.abs(e[:4] - 2.0), 90))
    assert g["e"]["le90_about_median"] == pytest.approx(np.percentile(np.abs(e[:4] - 2.0), 90))


def test_about_median_keys_empty():
    rep = accuracy.error_report_3d([np.nan], [1.0], [1.0])
    assert np.isnan(rep["horizontal"]["ce90_about_median"])
    assert np.isnan(rep["combined"]["ce90_about_median"])
    assert np.isnan(rep["combined"]["le90_about_median"])
    assert np.isnan(rep["e"]["le90_about_median"])
    assert rep["n"]["le90_about_median"] == 0.0


def test_about_median_keys_use_the_block_rows_and_expose_their_medians():
    """Axes missing in different rows: each block removes the medians of ITS rows,
    reports them, and takes the percentile over ITS gated rows."""
    rng = np.random.default_rng(0)
    N = 400
    e, n, u = rng.normal(0, 1, N), rng.normal(0, 1, N), rng.normal(0, 1, N)
    e[:120] += 3.0
    u[:120] = np.nan          # combined loses the shifted rows, horizontal keeps them
    n[380:] = np.nan          # horizontal loses these, the E report keeps them
    u[380:] += 5.0            # ... and so does the U report: its median is not the block's
    e[200], u[201] = 40.0, 40.0   # one E outlier, one U outlier (both gated)
    rep = accuracy.error_report_3d(e, n, u, gate="nmad_median")
    c, h = rep["combined"], rep["horizontal"]

    fc = np.isfinite(e) & np.isfinite(n) & np.isfinite(u)
    fh = np.isfinite(e) & np.isfinite(n)
    assert (c["median_e"], c["median_n"], c["median_u"]) == tuple(
        float(np.median(v[fc])) for v in (e, n, u))
    assert (h["median_e"], h["median_n"]) == (float(np.median(e[fh])), float(np.median(n[fh])))
    # three different E medians: per-axis, horizontal block, combined block
    assert len({round(rep["e"]["median"], 6), round(h["median_e"], 6),
                round(c["median_e"], 6)}) == 3
    assert h["median_e"] - c["median_e"] > 0.3
    assert abs(rep["u"]["median"] - c["median_u"]) > 0.05
    # the NMADs inside the block's robust RMSE terms are the block rows' NMADs
    assert (c["nmad_e"], c["nmad_n"], c["nmad_u"]) == tuple(
        accuracy.med_nmad(v[fc])[1] for v in (e, n, u))
    assert (h["nmad_e"], h["nmad_n"]) == (accuracy.med_nmad(e[fh])[1],
                                          accuracy.med_nmad(n[fh])[1])
    assert c["rmse_3d_robust"] == pytest.approx(np.sqrt(sum(
        c[f"median_{k}"] ** 2 + c[f"nmad_{k}"] ** 2 for k in "enu")), rel=1e-12)
    assert h["rmse_r_robust"] == pytest.approx(np.sqrt(sum(
        h[f"median_{k}"] ** 2 + h[f"nmad_{k}"] ** 2 for k in "en")), rel=1e-12)

    # combined: joint three-axis gate (each axis on its own finite values), block medians
    kc = accuracy.robust_mask(e) & accuracy.robust_mask(n) & accuracy.robust_mask(u)
    assert not kc[200] and not kc[201] and c["n_used"] == int(kc.sum())
    assert c["ce90_about_median"] == pytest.approx(np.percentile(
        np.hypot(e[kc] - c["median_e"], n[kc] - c["median_n"]), 90), rel=1e-12)
    assert c["le90_about_median"] == pytest.approx(
        np.percentile(np.abs(u[kc] - c["median_u"]), 90), rel=1e-12)
    # horizontal: gate on rows finite in E and N, block medians; the U outlier row stays
    eh, nh = e[fh], n[fh]
    kh = accuracy.robust_mask(eh) & accuracy.robust_mask(nh)
    assert h["n_used"] == int(kh.sum()) and h["n_used"] > c["n_used"] + 100
    assert h["ce90_about_median"] == pytest.approx(np.percentile(
        np.hypot(eh[kh] - h["median_e"], nh[kh] - h["median_n"]), 90), rel=1e-12)
    # the wrong choices give different numbers here (ungated rows; per-axis medians)
    assert c["le90_about_median"] != pytest.approx(
        np.percentile(np.abs(u[fc] - c["median_u"]), 90), rel=1e-6)
    assert c["le90_about_median"] != pytest.approx(
        np.percentile(np.abs(u[kc] - rep["u"]["median"]), 90), rel=1e-3)
    assert c["ce90_about_median"] != pytest.approx(np.percentile(
        np.hypot(e[kc] - rep["e"]["median"], n[kc] - rep["n"]["median"]), 90), rel=1e-3)
    assert h["ce90_about_median"] != pytest.approx(np.percentile(
        np.hypot(eh[kh] - rep["e"]["median"], nh[kh] - rep["n"]["median"]), 90), rel=1e-6)


def test_block_nmad_exposes_a_degenerate_robust_term():
    """More than half the block's U values identical: the block's U NMAD is 0 and
    its robust 3-D RMSE loses the U spread, while the per-axis U NMAD is not 0."""
    rng = np.random.default_rng(1)
    N = 300
    e, n, u = rng.normal(0, 1, N), rng.normal(0, 1, N), rng.normal(0, 0.1, N)
    u[:100] = 0.25                 # quantized heights in the rows the block keeps
    e[100:260] = np.nan            # the block keeps rows 0-99 and 260-299
    rep = accuracy.error_report_3d(e, n, u)
    c = rep["combined"]
    assert c["n"] == 140 and c["nmad_u"] == 0.0 and rep["u"]["nmad"] > 0.05
    assert c["rmse_3d_robust"] == pytest.approx(
        np.sqrt(c["rmse_r_robust"] ** 2 + c["median_u"] ** 2), rel=1e-12)
    # empty input: the keys exist and are NaN
    empty = accuracy.error_report_3d(*(np.full(3, np.nan),) * 3)
    assert all(np.isnan(empty["combined"][f"nmad_{k}"]) for k in "enu")
    assert all(np.isnan(empty["horizontal"][f"nmad_{k}"]) for k in "en")


@pytest.mark.parametrize("mult", [0.5, 3.0, np.inf])
def test_horizontal_block_ce90_equals_standalone_ce90(mult):
    """Same row selection as ce90() at any gate, with NaN and inf inputs."""
    rng = np.random.default_rng(2)
    e, n = rng.standard_t(3, 500), rng.standard_t(3, 500) + 0.4
    e[:40], n[30:70] = np.nan, np.nan
    e[100], n[101] = np.inf, -np.inf
    u = np.full(500, np.nan)
    h = accuracy.error_report_3d(e, n, u, nmad_mult=mult)["horizontal"]
    assert h["n"] == 428
    assert h["ce90_empirical"] == accuracy.ce90(e, n, nmad_mult=mult)


def test_every_report_key_has_a_display_name():
    """The label table is the one place a statistic is named: a new key without
    a row fails here, so no consumer has to invent a label."""
    rep = accuracy.error_report_3d(*(np.arange(40.0),) * 3)
    keys = {k for block in rep.values() for k in block} | set(accuracy.error_report([1.0, 2.0]))
    keys -= {"ce_form", "gate", "gate_mult"}  # flags, not statistics
    assert keys == set(accuracy.STAT_LABELS)
    assert accuracy.GATED_STATS < set(accuracy.STAT_LABELS)
    assert set(accuracy.BLOCK_LABELS) == set(rep)
    with pytest.raises(TypeError):
        accuracy.STAT_LABELS["rmse"] = ("x", "length")
    with pytest.raises(KeyError, match="rmse_3sig"):
        accuracy.stat_label("rmse_3sig")


def test_stat_labels_are_pinned():
    """Every display name and kind, literally: a swap or a lost sign fails."""
    names = {
        "n": "n", "n_used": "n used", "n_outliers": "n outliers", "n_flagged": "n flagged",
        "median": "median", "nmad": "NMAD", "mean": "mean", "std": "std", "rmse": "RMSE",
        "le90": "LE90", "le95": "LE95", "rmse_robust": "robust RMSE",
        "q683_abs": "68.3% quantile of |error|", "q95_abs": "95% quantile of |error|",
        "le90_about_median": "LE90 about the median",
        "bias_2d": "horizontal bias", "bias_3d": "3D bias",
        "rmse_r": "RMSE_r", "rmse_3d": "RMSE_3D",
        "ce90_empirical": "CE90", "ce95_empirical": "CE95",
        "ce90_formula": "CE90 from RMSE", "ce95_formula": "CE95 from RMSE",
        "le90_empirical": "LE90", "le95_empirical": "LE95",
        "le90_formula": "LE90 from RMSE", "le95_formula": "LE95 from RMSE",
        "rmse_r_robust": "robust RMSE_r", "rmse_3d_robust": "robust RMSE_3D",
        "q632_r": "63.2% quantile of radial error",
        "ce90_about_median": "CE90 about the median",
        "median_e": "median dE", "median_n": "median dN", "median_u": "median dU",
        "nmad_e": "NMAD dE", "nmad_n": "NMAD dN", "nmad_u": "NMAD dU",
    }
    assert {k: v[0] for k, v in accuracy.STAT_LABELS.items()} == names
    kinds = {k: v[1] for k, v in accuracy.STAT_LABELS.items()}
    assert {k for k, v in kinds.items() if v == "count"} == {
        "n", "n_used", "n_outliers", "n_flagged"}
    assert {k for k, v in kinds.items() if v == "signed"} == {
        "median", "mean", "median_e", "median_n", "median_u"}
    assert set(kinds.values()) == {"count", "signed", "length"}


def test_gated_stats_are_exactly_the_keys_the_gate_changes():
    """GATED_STATS against the reports themselves: a key is in the set if and
    only if its value differs between the gated and the ungated report."""
    rng = np.random.default_rng(3)
    e, n, u = (np.r_[rng.normal(0.3, 1, 300), rng.normal(0, 30, 30)] for _ in range(3))
    a, b = (accuracy.error_report_3d(e, n, u, gate=g) for g in ("nmad_median", "none"))
    changed = {k for blk in a for k in a[blk]
               if k not in ("gate", "ce_form") and a[blk][k] != b[blk][k]}
    assert changed == accuracy.GATED_STATS
    assert "gate_mult" not in changed and a["combined"]["gate_mult"] == 3.0


def test_block_and_gate_in_labels():
    assert accuracy.stat_label("rmse_r", block="combined") == "combined RMSE_r"
    assert accuracy.stat_label("median_e", block="horizontal") == "horizontal median dE"
    assert accuracy.stat_label("rmse", block="u", gate="std_zero") == (
        "dU RMSE (3*std gate about zero)")
    assert accuracy.stat_label("rmse", gate="nmad_median", nmad_mult=2.5) == (
        "RMSE (2.5*NMAD gate about the median)")
    assert accuracy.stat_label("rmse", gate="none") == "RMSE (no gate)"
    assert accuracy.stat_label("rmse", gate="nmad_median", nmad_mult=np.inf) == "RMSE (no gate)"
    # values that use all rows never carry a gate
    assert accuracy.stat_label("rmse_robust", gate="std_zero") == "robust RMSE"
    assert accuracy.stat_label("median", gate="nmad_median") == "median"
    with pytest.raises(ValueError, match="gate"):
        accuracy.stat_label("median", gate="3sigma")
    with pytest.raises(ValueError, match="block"):
        accuracy.stat_label("rmse", block="z")


def test_format_stat():
    assert accuracy.format_stat("rmse_robust", 0.1523) == "robust RMSE 0.15 m"
    assert accuracy.format_stat("median", 0.098) == "median +0.10 m"
    assert accuracy.format_stat("median_e", -0.0031, decimals=3) == "median dE -0.003 m"
    assert accuracy.format_stat("n_used", 88) == "n used 88"
    assert accuracy.format_stat("n", np.int64(88)) == accuracy.format_stat("n", 88.0) == "n 88"
    assert accuracy.format_stat("ce90_about_median", 1.5, unit="px", decimals=1) == (
        "CE90 about the median 1.5 px")
    assert accuracy.format_stat("rmse", float("nan")) == "RMSE n/a"
    assert accuracy.format_stat("rmse", None) == "RMSE n/a"
    assert accuracy.format_stat("rmse", np.inf) == "RMSE inf m"
    assert accuracy.format_stat("rmse", 0.2, label=False) == "0.20 m"
    assert accuracy.format_stat("mean", -0.004) == "mean +0.00 m"
    assert accuracy.format_stat("rmse", 0.2, unit="") == "RMSE 0.20"
    assert accuracy.format_stat("rmse", 0.243, block="u", gate="std_zero") == (
        "dU RMSE (3*std gate about zero) 0.24 m")
    with pytest.raises(ValueError, match="count"):
        accuracy.format_stat("n_used", 88.9)
    with pytest.raises((TypeError, ValueError)):
        accuracy.format_stat("rmse", "abc")
    with pytest.raises(KeyError):
        accuracy.format_stat("ce_form", "nssda")


def _rmse_3std_about_zero(a):
    """Independent statement of the one-pass 3*std gate about zero."""
    a = np.asarray(a, float)
    a = a[np.isfinite(a)]
    sig = a.std()
    k = np.abs(a) <= 3.0 * sig if sig > 0 else np.ones(a.shape, bool)
    return float(np.sqrt(np.mean(a[k] ** 2))), int(k.sum())


def test_named_gates_give_the_three_rmse_variants():
    rng = np.random.default_rng(4)
    a = np.r_[rng.normal(0.4, 1.0, 400), rng.normal(0, 12, 40), [np.nan, np.inf]]
    d = accuracy.error_report(a, gate="nmad_median")
    # nmad_mult alone is the old spelling of this gate; no argument is no gate
    assert d == accuracy.error_report(a, nmad_mult=3.0)
    assert accuracy.error_report(a) == accuracy.error_report(a, gate="none")
    assert all(isinstance(v, (int, float)) for v in d.values())  # no string keys here
    none, std0 = accuracy.error_report(a, gate="none"), accuracy.error_report(a, gate="std_zero")
    fin = a[np.isfinite(a)]
    assert none["n_used"] == none["n"] == 440
    assert none["rmse"] == float(np.sqrt((fin ** 2).mean()))
    raw = accuracy.error_report(a, nmad_mult=np.inf)
    # the old ungated spelling: same statistics; an infinite multiplier flags nothing
    assert {k: v for k, v in none.items() if k != "n_flagged"} == {
        k: v for k, v in raw.items() if k != "n_flagged"}
    assert (none["n_flagged"], raw["n_flagged"]) == (d["n_outliers"], 0)
    want, kept = _rmse_3std_about_zero(a)
    assert (std0["rmse"], std0["n_used"]) == (want, kept)
    # three different answers, ordered as the gates tighten; robust keys do not move
    assert none["rmse"] > std0["rmse"] > d["rmse"]
    assert none["n_used"] > std0["n_used"] > d["n_used"]
    for k in ("n", "median", "nmad", "rmse_robust", "q683_abs", "q95_abs"):
        assert none[k] == std0[k] == d[k]
    with pytest.raises(ValueError, match="gate"):
        accuracy.error_report(a, gate="3sigma")
    with pytest.raises(ValueError, match="gate"):
        accuracy.gate_mask(a, gate="std")


def test_gate_mask_edges():
    a = np.array([0.0, 0.0, 0.0, np.nan, np.inf])
    for g in accuracy.GATES:
        assert accuracy.gate_mask(a, gate=g).tolist() == [True, True, True, False, False]
        assert accuracy.gate_mask(np.array([]), gate=g).size == 0
        assert not accuracy.gate_mask(np.full(3, np.nan), gate=g).any()
    b = np.r_[np.full(50, 5.0), 5.2, 500.0]     # bias 5, one blunder
    assert accuracy.gate_mask(b, gate="std_zero").sum() == 51
    assert accuracy.gate_mask(b, mult=np.inf, gate="std_zero").all()
    assert (accuracy.gate_mask(b, 2.0, "nmad_median") == accuracy.robust_mask(b, 2.0)).all()
    with pytest.raises(ValueError):
        accuracy.gate_mask(np.zeros((2, 2)), gate="std_zero")
    with pytest.raises(ValueError):
        accuracy.gate_mask(b, mult=0, gate="none")


@pytest.mark.parametrize("gate", ["nmad_median", "std_zero", "none"])
def test_error_report_3d_applies_the_named_gate_in_every_block(gate):
    rng = np.random.default_rng(6)
    N = 600
    e, n, u = (np.r_[rng.normal(0.2, 1, N - 40), rng.normal(0, 25, 40)] for _ in range(3))
    e[:50], u[40:120] = np.nan, np.nan
    rep = accuracy.error_report_3d(e, n, u, gate=gate)
    assert rep["combined"]["gate_mult"] == rep["horizontal"]["gate_mult"] == 3.0
    assert accuracy.error_report_3d(e, n, u, nmad_mult=np.inf, gate=gate)[
        "horizontal"]["gate_mult"] == np.inf
    assert rep["combined"]["gate"] == rep["horizontal"]["gate"] == gate
    assert all("gate" not in rep[k] for k in "enu")
    for k, v in (("e", e), ("n", n), ("u", u)):
        assert rep[k] == accuracy.error_report(v, gate=gate)
    kc = (accuracy.gate_mask(e, gate=gate) & accuracy.gate_mask(n, gate=gate)
          & accuracy.gate_mask(u, gate=gate))
    c, h = rep["combined"], rep["horizontal"]
    assert c["n_used"] == int(kc.sum())
    assert c["rmse_r"] == pytest.approx(np.sqrt((e[kc] ** 2).mean() + (n[kc] ** 2).mean()))
    assert c["le90_empirical"] == float(np.percentile(np.abs(u[kc]), 90))
    assert h["ce90_empirical"] == accuracy.ce90(e, n, gate=gate)
    fh = np.isfinite(e) & np.isfinite(n)
    kh = accuracy.gate_mask(e[fh], gate=gate) & accuracy.gate_mask(n[fh], gate=gate)
    assert h["n_used"] == int(kh.sum())
    if gate == "nmad_median":
        assert rep == accuracy.error_report_3d(e, n, u, nmad_mult=3.0)
    if gate == "none":
        assert rep == accuracy.error_report_3d(e, n, u)


def test_std_zero_gate_definition_and_its_bias_failure():
    """std about the MEAN (ddof=0), cutoff about ZERO, boundary inclusive."""
    rng = np.random.default_rng(8)
    # biased, no blunders: every value is beyond 3*std of zero -> all rejected
    a = 5.0 + rng.normal(0, 0.1, 50)
    assert not accuracy.gate_mask(a, gate="std_zero").any()
    r = accuracy.error_report(a, gate="std_zero")
    assert r["n_used"] == 0 and np.isnan(r["rmse"]) and r["rmse_robust"] > 4.9
    assert np.isnan(accuracy.ce90(a, a, gate="std_zero"))
    assert accuracy.error_report(a, gate="nmad_median")["n_used"] >= 45   # the NMAD gate keeps them
    # an RMS-about-zero cutoff would keep all of these
    assert (np.abs(a) <= 3 * np.sqrt((a ** 2).mean())).all()
    # constant nonzero: std is 0, so no gate
    assert accuracy.gate_mask(np.full(4, 5.0), gate="std_zero").all()
    # inclusive boundary and ddof=0: [-1, 1, c] with c = 3*std exactly is kept
    b = np.array([-3.0, 3.0, 0.0, 0.0, 0.0, 0.0])            # std(ddof=0) = sqrt(3)
    assert b.std() == np.sqrt(3.0)
    assert accuracy.gate_mask(b, mult=3.0 / b.std(), gate="std_zero").all()   # |x| == cutoff
    assert accuracy.gate_mask(b, mult=0.999 * 3.0 / b.std(), gate="std_zero").sum() == 4
    c = np.array([-3.0, 3.0, 0.0])        # std ddof=0 is 2.449, ddof=1 is 3.0
    assert accuracy.gate_mask(c, mult=1.1, gate="std_zero").sum() == 1
    assert (np.abs(c) <= 1.1 * c.std(ddof=1)).all()


def test_gate_name_is_checked_before_any_early_return():
    for call in (lambda: accuracy.ce90([], [], gate="bogus"),
                 lambda: accuracy.ce90([np.nan], [1.0], gate="bogus"),
                 lambda: accuracy.error_report([], gate="bogus"),
                 lambda: accuracy.error_report_3d(*(np.array([]),) * 3, gate="bogus")):
        with pytest.raises(ValueError, match="gate"):
            call()
    with pytest.raises(ValueError, match="count"):
        accuracy.format_stat("n", np.inf)
    assert accuracy.format_stat("rmse", 0.2, unit=" m") == "RMSE 0.20 m"


@pytest.mark.parametrize("gate", ["nmad_median", "std_zero", "none"])
def test_horizontal_block_gates_on_rows_finite_in_both_axes_for_every_gate(gate):
    """E is present and shifted where N is missing: a gate set by E's own finite
    values is a different gate from the one set by the rows of the block."""
    rng = np.random.default_rng(9)
    e, n = rng.normal(0, 1, 400), rng.normal(0, 1, 400)
    n[:300] = np.nan
    e[:300] += 10.0
    e[395:] = 6.0
    h = accuracy.error_report_3d(e, n, np.zeros(400), gate=gate)["horizontal"]
    fh = np.isfinite(e) & np.isfinite(n)
    kh = accuracy.gate_mask(e[fh], gate=gate) & accuracy.gate_mask(n[fh], gate=gate)
    own = accuracy.gate_mask(e, gate=gate) & accuracy.gate_mask(n, gate=gate)
    assert h["n"] == 100 and h["n_used"] == int(kh.sum())
    assert h["ce90_empirical"] == accuracy.ce90(e, n, gate=gate)
    if gate == "none":
        assert h["n_used"] == 100
    else:
        assert not kh[95:].any() and 90 <= h["n_used"] <= 95
        assert int(own.sum()) != h["n_used"]


def test_default_is_no_gate_and_flags_instead_of_removing():
    """No argument: the parametric set uses every finite value; the values the
    3*NMAD gate would remove are counted in n_flagged, not removed."""
    rng = np.random.default_rng(12)
    a = np.r_[rng.normal(0.2, 1.0, 300), [25.0, -40.0, 60.0], [np.nan]]
    fin = a[np.isfinite(a)]
    r = accuracy.error_report(a)
    assert (r["n"], r["n_used"], r["n_outliers"]) == (303, 303, 0)
    assert r["rmse"] == float(np.sqrt((fin ** 2).mean()))
    assert r["mean"] == float(fin.mean()) and r["std"] == float(fin.std(ddof=1))
    assert r["le90"] == float(np.percentile(np.abs(fin), 90))
    gated = accuracy.error_report(a, gate="nmad_median")
    assert r["n_flagged"] == gated["n_outliers"] == gated["n_flagged"] >= 3
    assert gated["rmse"] < 1.2 < r["rmse"]
    # the flag multiplier follows nmad_mult under any gate
    assert accuracy.error_report(a, nmad_mult=2.0, gate="none")["n_flagged"] == (
        accuracy.error_report(a, nmad_mult=2.0)["n_outliers"]) > r["n_flagged"]
    assert accuracy.ce90(a, a) == accuracy.ce90(a, a, gate="none") == float(
        np.percentile(np.hypot(fin, fin), 90))

    rep = accuracy.error_report_3d(a, a[::-1], a)
    old = accuracy.error_report_3d(a, a[::-1], a, nmad_mult=3.0)
    for blk in ("combined", "horizontal"):
        assert rep[blk]["gate"] == "none" and rep[blk]["gate_mult"] == 3.0
        assert rep[blk]["n_used"] == rep[blk]["n"] and rep[blk]["n_outliers"] == 0
        assert rep[blk]["n_flagged"] == old[blk]["n_outliers"] == old[blk]["n_flagged"] > 0
        assert old[blk]["gate"] == "nmad_median"
    inf = accuracy.error_report_3d(a, a[::-1], a, nmad_mult=np.inf)
    assert inf["combined"]["gate_mult"] == inf["horizontal"]["gate_mult"] == np.inf
    assert inf["combined"]["n_flagged"] == 0
    for blk in rep:
        for k in set(rep[blk]) - {"gate", "gate_mult", "n_flagged"}:
            x, y = rep[blk][k], inf[blk][k]
            assert x == y or (np.isnan(x) and np.isnan(y)), (blk, k)
    with pytest.raises(ValueError, match="gate"):
        accuracy.error_report(a, gate="default")
    with pytest.raises(ValueError, match="nmad_mult"):
        accuracy.error_report(a, nmad_mult=0)
