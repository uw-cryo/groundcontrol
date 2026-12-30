"""The source CRS transform_points builds from a horizontal CRS and a vertical_crs column.

PROJ answers a request for the code of a CRS with its closest entry. For a grid that names an
ellipsoid and no datum, that entry has a datum nobody stated. No grid is needed.
"""
import geopandas as gpd
import pytest
from pyproj import CRS

from groundcontrol.crs import transform_points

NO_DATUM = "+proj=utm +zone=11 +ellps=GRS80 +units=m +type=crs"
#: a site grid on NAD83 that no registry holds
SITE_GRID = ("+proj=tmerc +lat_0=36 +lon_0=-115 +k=1 +x_0=1000 +y_0=2000 +datum=NAD83 +units=m "
             "+type=crs")


@pytest.fixture
def source_of(monkeypatch):
    """The source CRS that transform_points hands to get_transformer."""
    seen = {}

    class Same:
        accuracy, description = 0.1, "stand-in"

        def transform(self, x, y, h, tt, errcheck=True):
            return x, y, h, tt

    def get(src, *a, **k):
        seen["src"] = src
        return Same()

    monkeypatch.setattr("groundcontrol.crs.get_transformer", get)

    def run(crs):
        g = gpd.GeoDataFrame({"height": [700.0], "vertical_crs": ["EPSG:5703"]},
                             geometry=gpd.points_from_xy([1000.0], [2000.0]), crs=crs)
        transform_points(g, "EPSG:6319", 2020.0, aoi_bounds_4326=(-115.1, 35.9, -114.9, 36.1))
        return CRS.from_user_input(seen["src"])
    return run


def test_a_grid_with_no_datum_is_not_given_one(source_of):
    src = source_of(NO_DATUM)
    assert "unknown" in src.sub_crs_list[0].datum.name.lower()
    assert src.sub_crs_list[1] == CRS("EPSG:5703")


def test_an_unregistered_grid_keeps_its_own_definition(source_of):
    src = source_of(SITE_GRID)
    assert src.sub_crs_list[0] == CRS.from_user_input(SITE_GRID)
    assert src.sub_crs_list[1] == CRS("EPSG:5703")


@pytest.mark.parametrize("crs", ["EPSG:6340", "+proj=utm +zone=11 +datum=NAD83 +type=crs"])
def test_a_registered_grid_is_named_by_its_code(source_of, crs):
    code = CRS.from_user_input(crs).to_epsg()
    assert source_of(crs) == CRS(f"EPSG:{code}+5703")
