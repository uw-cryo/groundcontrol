"""land_horizontal takes the rows of each realization by position, so repeated labels are safe.

Two tables joined with ``pandas.concat`` repeat their row labels. Taken by label, a row of one
realization was also converted from, or tagged with, that of another row. No grid is needed.
"""
import geopandas as gpd
import numpy as np
import pandas as pd
import pytest

from groundcontrol.crs import land_horizontal

DATUMS = ["EPSG:4269", "EPSG:6318", "EPSG:4152", "EPSG:4269", "EPSG:6318"]
#: what the stand-in transform adds to x, by source
STEP = {"EPSG:4269": 1.0, "EPSG:4152": 2.0, "EPSG:6318": 0.0}


class Shift:
    accuracy, description = 0.1, "a stand-in, so that no grid is fetched"

    def __init__(self, source):
        self.step = STEP[source]

    def transform(self, x, y, errcheck=True):
        return np.asarray(x) + self.step, np.asarray(y)


def _frame(index, datums=DATUMS):
    n = len(datums)
    return gpd.GeoDataFrame({"horizontal_crs": datums, "row": np.arange(n)}, index=index,
                            geometry=gpd.points_from_xy(-110.0 - np.arange(n), np.full(n, 40.0)))


INDEXES = {
    "unique": [0, 1, 2, 3, 4],
    "concatenated": [0, 1, 0, 1, 2],
    "one-label": [7] * 5,
    "text": ["a", "b", "a", "c", "b"],
    "multi": pd.MultiIndex.from_tuples([("a", 0), ("b", 0), ("a", 0), ("b", 0), ("a", 0)]),
}


@pytest.mark.parametrize("index", INDEXES)
def test_each_row_lands_from_its_own_realization(index, monkeypatch):
    monkeypatch.setattr("groundcontrol.crs.get_transformer", lambda src, *a, **k: Shift(src))
    g = _frame(INDEXES[index])
    out = land_horizontal(g)
    assert np.array_equal(out.geometry.x, g.geometry.x + [STEP[d] for d in DATUMS])
    assert [t.split("|")[0] for t in out["transform_id"]] == [
        "land:identity:EPSG:6318" if d == "EPSG:6318" else f"land:{d}->EPSG:6318" for d in DATUMS]
    assert out.index.equals(g.index) and out["row"].tolist() == [0, 1, 2, 3, 4]


def test_a_categorical_column_with_an_unused_category(monkeypatch):
    monkeypatch.setattr("groundcontrol.crs.get_transformer", lambda src, *a, **k: Shift(src))
    g = _frame(INDEXES["concatenated"],
               pd.Categorical(DATUMS, categories=["EPSG:4759", *STEP]))
    out = land_horizontal(g)
    assert np.array_equal(out.geometry.x, g.geometry.x + [STEP[d] for d in DATUMS])
