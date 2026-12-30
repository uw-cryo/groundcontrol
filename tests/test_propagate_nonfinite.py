"""propagate_epoch does not call a row with no finite position or height propagated.

A NaN height made the longitude and latitude NaN too, and the row was given the target epoch
and a zero epoch residual, the value that means its epoch is settled.
"""
import warnings

import geopandas as gpd
import numpy as np
import pytest

from groundcontrol.crs import propagate_epoch

LON, LAT = -115.0, 36.0


def _frame(lon=LON, lat=LAT, h=100.0, epoch=2010.0, **more):
    """The row under test, and a complete one after it."""
    return gpd.GeoDataFrame(
        {"height": [h, 100.0], "coord_epoch": [epoch, 2010.0], "vel_e": [0.02] * 2,
         "vel_n": [0.01] * 2, "vel_u": [0.0] * 2, "transform_id": ["a", "b"], **more},
        geometry=gpd.points_from_xy([lon, LON], [lat, LAT]), crs="EPSG:9000")


MISSING = {"height": dict(h=np.nan), "position": dict(lon=np.nan, lat=np.nan),
           "infinite-height": dict(h=np.inf)}


@pytest.mark.parametrize("missing", MISSING)
def test_a_row_that_would_move_is_refused(missing):
    with pytest.raises(ValueError, match=r"1 of 2 row\(s\).*no finite position and height"):
        propagate_epoch(_frame(**MISSING[missing]), 2020.0, step_epochs=None)


@pytest.mark.parametrize("missing", MISSING)
def test_a_row_kept_by_warn_stays_at_its_own_epoch(missing):
    g = _frame(**MISSING[missing])
    with pytest.warns(UserWarning, match=r"1 row\(s\) left at their own epoch.*no finite position"):
        out = propagate_epoch(g, 2020.0, step_epochs=None, on_no_velocity="warn")
    assert out["coord_epoch"].tolist() == [2010.0, 2020.0]
    assert out["epoch_residual_m"].tolist() == pytest.approx([1.6, 0.0])
    assert out["transform_id"].tolist() == ["a+prop:noop", "b+prop:per_point->2020"]
    assert np.array_equal(out.geometry.x[:1], g.geometry.x[:1], equal_nan=True)
    assert np.array_equal(out.geometry.y[:1], g.geometry.y[:1], equal_nan=True)
    report = out.attrs["epoch_propagation"]
    assert (report["n_propagated"], report["n_noop"]) == (1, 1)
    assert report["models"] == {"per_point": 1, "plate": 0, "none": 1, "step_blocked": 0}


def test_a_row_already_at_the_target_epoch_keeps_its_position():
    """No move is needed, so nothing is refused, and the position is not lost to the height."""
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        out = propagate_epoch(_frame(h=np.nan, epoch=2020.0), 2020.0, step_epochs=None)
    assert (out.geometry.x[0], out.geometry.y[0]) == (LON, LAT)
    assert out["epoch_residual_m"].tolist() == [0.0, 0.0]


def test_the_plate_model_does_not_move_it_either():
    class Plate:
        name = "stand-in"

        def velocity_enu(self, lon, lat, h=0.0):
            return np.full(len(lon), 0.02), np.full(len(lon), 0.01), np.zeros(len(lon))

    g = _frame(h=np.nan).drop(columns=["vel_e", "vel_n", "vel_u"])
    with pytest.warns(UserWarning, match="no finite position"):
        out = propagate_epoch(g, 2020.0, step_epochs=None, plate_model=Plate(),
                              on_no_velocity="warn")
    assert out["coord_epoch"].tolist() == [2010.0, 2020.0]
    assert out.attrs["epoch_propagation"]["models"]["plate"] == 1
