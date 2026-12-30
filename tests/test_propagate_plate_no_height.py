"""The bundled plate models give a velocity to a row with no height, so its step is read.

They compute through Earth-centered coordinates, where a NaN height made the velocity NaN. The
row then counted as one with no velocity, and a step in its interval was not looked at.
"""
import geopandas as gpd
import numpy as np
import pytest

from groundcontrol.crs import ITRF2020PMM, EulerPoleModel, propagate_epoch

MODELS = {"euler": EulerPoleModel(-5.0, -85.0, 0.2), "itrf2020": ITRF2020PMM("NOAM")}


def _frame(h, epoch=2010.0):
    return gpd.GeoDataFrame(
        {"id": ["A"], "height": [h], "coord_epoch": [epoch], "raw": ['{"eq_steps": [2015.31]}']},
        geometry=gpd.points_from_xy([-115.0], [36.0]), crs="EPSG:9000")


@pytest.mark.parametrize("on_no_velocity", ["raise", "warn"])
@pytest.mark.parametrize("h", [100.0, np.nan], ids=["height", "no-height"])
@pytest.mark.parametrize("model", MODELS)
def test_the_step_check_decides(model, h, on_no_velocity):
    kw = dict(plate_model=MODELS[model], on_no_velocity=on_no_velocity)
    with pytest.warns(UserWarning, match=r"earthquake step\(s\).*A \(2015.31\)"):
        out = propagate_epoch(_frame(h), 2020.0, **kw)
    assert out["coord_epoch"].tolist() == [2010.0]
    assert np.isnan(out["epoch_residual_m"][0])
    with pytest.raises(ValueError, match=r"earthquake step\(s\)"):
        propagate_epoch(_frame(h), 2020.0, on_step_crossing="raise", **kw)


def test_with_the_guard_off_the_refusal_names_the_height():
    with pytest.raises(ValueError, match="no finite position and height"):
        propagate_epoch(_frame(np.nan), 2020.0, plate_model=MODELS["euler"], step_epochs=None)


def test_a_missing_epoch_is_refused_too():
    with pytest.raises(ValueError, match="usable velocity but NaN 'coord_epoch'"):
        propagate_epoch(_frame(np.nan, np.nan), 2020.0, plate_model=MODELS["euler"])
