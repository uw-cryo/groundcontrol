"""A row with a velocity and no height, over an interval that crosses a recorded earthquake step.

The step is read before the missing height is: the displacement over the interval is unknown,
so the row never gets a residual bound, and on_step_crossing='raise' refuses it.
"""
import warnings

import geopandas as gpd
import numpy as np
import pytest

from groundcontrol.crs import propagate_epoch

STEP, CLEAN = '{"eq_steps": [2015.31]}', '{"eq_steps": []}'
MISSING = {"height": dict(h=np.nan), "position": dict(lon=np.nan)}


def _frame(raw=STEP, h=100.0, lon=-115.0):
    """The row under test, and a complete one that crosses no step."""
    return gpd.GeoDataFrame(
        {"id": ["A", "B"], "height": [h, 100.0], "coord_epoch": [2010.0] * 2,
         "vel_e": [0.02] * 2, "vel_n": [0.01] * 2, "vel_u": [0.0] * 2, "raw": [raw, CLEAN],
         "transform_id": ["a", "b"]},
        geometry=gpd.points_from_xy([lon, -115.0], [36.0] * 2), crs="EPSG:9000")


def _kept_with_no_bound(out, g):
    assert out["coord_epoch"].tolist() == [2010.0, 2020.0]
    assert np.array_equal(out["epoch_residual_m"], [np.nan, 0.0], equal_nan=True)
    assert out["transform_id"].tolist() == ["a+prop:noop[step]", "b+prop:per_point->2020"]
    assert np.array_equal(out.geometry.x[:1], g.geometry.x[:1], equal_nan=True)
    assert np.array_equal(out.geometry.y[:1], g.geometry.y[:1], equal_nan=True)
    report = out.attrs["epoch_propagation"]
    assert (report["n_propagated"], report["n_step_skipped"], report["n_step_propagated"]) == (1, 1, 0)
    assert report["step_events"] == {"A": [2015.31]}


@pytest.mark.parametrize("on_no_velocity", ["raise", "warn"])
@pytest.mark.parametrize("missing", MISSING)
def test_skip_keeps_it_with_no_bound(missing, on_no_velocity):
    g = _frame(**MISSING[missing])
    with pytest.warns(UserWarning, match=r"1 row\(s\) would be propagated across.*2015.31.*left at"):
        out = propagate_epoch(g, 2020.0, on_no_velocity=on_no_velocity)
    _kept_with_no_bound(out, g)
    assert out.attrs["epoch_propagation"]["models"]["step_blocked"] == 1


@pytest.mark.parametrize("on_no_velocity", ["raise", "warn"])
@pytest.mark.parametrize("missing", MISSING)
def test_raise_names_the_step(missing, on_no_velocity):
    with pytest.raises(ValueError, match=r"earthquake step\(s\) in steps.txt: A \(2015.31\)"):
        propagate_epoch(_frame(**MISSING[missing]), 2020.0, on_no_velocity=on_no_velocity,
                        on_step_crossing="raise")


def test_propagate_cannot_move_it():
    g = _frame(h=np.nan)
    with pytest.warns(UserWarning, match="except a row with no position or height"):
        out = propagate_epoch(g, 2020.0, on_step_crossing="propagate", on_no_velocity="warn")
    _kept_with_no_bound(out, g)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with pytest.raises(ValueError, match=r"1 of 2 row\(s\).*no finite position and height"):
            propagate_epoch(g, 2020.0, on_step_crossing="propagate")


@pytest.mark.parametrize("on_step_crossing", ["skip", "raise", "propagate"])
@pytest.mark.parametrize("raw", [CLEAN, None], ids=["no-step", "not-checked"])
def test_with_no_step_the_missing_height_decides(raw, on_step_crossing):
    g = _frame(raw=raw, h=np.nan)
    with pytest.raises(ValueError, match=r"1 of 2 row\(s\).*no finite position and height"):
        propagate_epoch(g, 2020.0, on_step_crossing=on_step_crossing)
    with pytest.warns(UserWarning, match="no finite position and height"):
        out = propagate_epoch(g, 2020.0, on_step_crossing=on_step_crossing, on_no_velocity="warn")
    assert out["epoch_residual_m"].tolist() == pytest.approx([1.6, 0.0])
    # the count is of propagated rows, and this one stays
    assert out.attrs["epoch_propagation"]["n_step_unchecked"] == 0
