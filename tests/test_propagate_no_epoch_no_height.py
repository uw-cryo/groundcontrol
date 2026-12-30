"""propagate_epoch applies on_nan_epoch to a row that has a velocity and no height either."""
import geopandas as gpd
import numpy as np
import pytest

from groundcontrol.crs import propagate_epoch


def _frame(h):
    return gpd.GeoDataFrame(
        {"height": [h, 100.0], "coord_epoch": [np.nan, 2010.0], "vel_e": [0.02] * 2,
         "vel_n": [0.01] * 2, "vel_u": [0.0] * 2},
        geometry=gpd.points_from_xy([-115.0] * 2, [36.0] * 2), crs="EPSG:9000")


@pytest.mark.parametrize("on_no_velocity", ["raise", "warn"])
@pytest.mark.parametrize("h", [100.0, np.nan], ids=["height", "no-height"])
def test_a_row_with_no_epoch_is_refused(h, on_no_velocity):
    with pytest.raises(ValueError, match=r"1 row\(s\) have a usable velocity but NaN 'coord_epoch'"):
        propagate_epoch(_frame(h), 2020.0, step_epochs=None, on_no_velocity=on_no_velocity)


@pytest.mark.parametrize("h", [100.0, np.nan], ids=["height", "no-height"])
def test_skip_keeps_the_row_and_says_so(h):
    with pytest.warns(UserWarning, match="with velocity but NaN 'coord_epoch' left un-propagated"):
        out = propagate_epoch(_frame(h), 2020.0, step_epochs=None, on_nan_epoch="skip")
    assert (out.geometry.x[0], out.geometry.y[0]) == (-115.0, 36.0)
    assert np.isnan(out["coord_epoch"][0]) and np.isnan(out["epoch_residual_m"][0])
