"""land_horizontal with the realization in the index: grouping takes a column or a level."""
import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
from shapely.geometry import Point

from groundcontrol.crs import land_horizontal

LEVEL = "horizontal_crs"
#: the target itself, and a frame that needs a transform
TWO = ["EPSG:6318", "EPSG:4269"]


def _frame(index):
    return gpd.GeoDataFrame({"height": [1.0, 2.0]}, index=index,
                            geometry=[Point(-111.7, 32.8), Point(-111.71, 32.81)])


def _single(values):
    return pd.Index(values, name=LEVEL)


def _multi(values):
    return pd.MultiIndex.from_arrays([values, [7, 8]], names=[LEVEL, "id"])


@pytest.mark.parametrize("index", [_single, _multi])
def test_an_index_level_lands_as_the_column_does(index, monkeypatch):
    """The same coordinates and tags as with the realization in a column."""
    class Shift:
        accuracy, description = 0.1, "a stand-in, so that no grid is fetched"

        def transform(self, x, y, errcheck=True):
            return x + 1e-6, y - 1e-6

    monkeypatch.setattr("groundcontrol.crs.get_transformer", lambda *a, **k: Shift())
    by_level = land_horizontal(_frame(index(TWO)))
    by_column = land_horizontal(_frame(None).assign(**{LEVEL: TWO}))
    assert by_level["transform_id"].tolist() == by_column["transform_id"].tolist()
    assert np.array_equal(by_level.geometry.x, by_column.geometry.x)
    assert np.array_equal(by_level.geometry.y, by_column.geometry.y)
    assert by_level.geometry.x.iloc[1] != -111.71
    assert by_level.crs == "EPSG:6318"


@pytest.mark.parametrize("missing", [None, np.nan])
@pytest.mark.parametrize("index", [_single, _multi])
def test_an_index_level_with_a_missing_value_is_refused(index, missing):
    with pytest.raises(ValueError, match=r"1 of 2 row\(s\) have no 'horizontal_crs'"):
        land_horizontal(_frame(index([missing, "EPSG:6318"])))


def test_a_name_that_is_neither_column_nor_level_raises():
    with pytest.raises(KeyError, match=LEVEL):
        land_horizontal(_frame(None))
