"""The point functions move the active geometry column, whatever its name is.

A table read from a database or renamed by its owner often calls it ``geom``. Writing a
column named ``geometry`` beside it left the points where they were under the new CRS.
No grid is needed.
"""
import geopandas as gpd
import numpy as np
import pytest
from shapely.geometry import Point

from groundcontrol.crs import land_horizontal, propagate_epoch, transform_points

N = 2


class Shift:
    """A stand-in transformer, so that no grid is fetched."""
    accuracy, description = 0.1, "stand-in"

    def transform(self, x, y, h=None, tt=None, errcheck=True):
        moved = (np.asarray(x) + 1e-3, np.asarray(y) - 1e-3)
        return moved if h is None else (*moved, np.asarray(h) + 1.0, tt)


def _frame(name):
    g = gpd.GeoDataFrame(
        {"height": [100.0] * N, "coord_epoch": [2010.0] * N, "vel_e": [0.02] * N,
         "vel_n": [0.01] * N, "vel_u": [0.0] * N, "horizontal_crs": ["EPSG:4269"] * N},
        geometry=[Point(-115.0, 36.0), Point(-115.1, 36.1)], crs="EPSG:9000")
    return g if name == "geometry" else g.rename_geometry(name)


CALLS = {
    "transform_points": lambda g: transform_points(g, "EPSG:6319", 2020.0,
                                                   source_crs="EPSG:7912"),
    "land_horizontal": lambda g: land_horizontal(g.set_crs("EPSG:4269", allow_override=True)),
    "propagate_epoch": lambda g: propagate_epoch(g, 2020.0, step_epochs=None),
}


@pytest.mark.parametrize("call", CALLS)
def test_a_renamed_geometry_column_is_moved(call, monkeypatch):
    monkeypatch.setattr("groundcontrol.crs.get_transformer", lambda *a, **k: Shift())
    plain, named = CALLS[call](_frame("geometry")), CALLS[call](_frame("geom"))
    assert not np.any(plain.geometry.x == [-115.0, -115.1])       # the case moves the points
    assert np.array_equal(named.geometry.x, plain.geometry.x)
    assert np.array_equal(named.geometry.y, plain.geometry.y)
    assert named.geometry.name == "geom" and "geometry" not in named.columns
    assert named.crs == plain.crs


@pytest.mark.parametrize("call", CALLS)
def test_another_column_named_geometry_is_left_as_given(call, monkeypatch):
    """The active column moves, and an inactive one of the default name does not."""
    monkeypatch.setattr("groundcontrol.crs.get_transformer", lambda *a, **k: Shift())
    g = _frame("geom")
    g["geometry"] = ["a", "b"]
    out = CALLS[call](g)
    assert out["geometry"].tolist() == ["a", "b"]
    assert not np.any(out.geometry.x == [-115.0, -115.1])
