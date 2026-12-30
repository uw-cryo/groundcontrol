"""What transform_points does with a PROJ string that names an ellipsoid and no datum.

It is refused, stating the datum is the remedy, and +towgs84 parameters count as a transform.
Both sides have the same vertical datum, so no geoid grid is needed.
"""
import warnings

import geopandas as gpd
import pytest

from groundcontrol.crs import NoTransformPathError, transform_points

UTM = "+proj=utm +zone=11 +units=m +type=crs "


def _run(crs, **kw):
    g = gpd.GeoDataFrame({"height": [700.0], "vertical_crs": ["EPSG:5703"]},
                         geometry=gpd.points_from_xy([680000.0], [3985000.0]), crs=crs)
    out = transform_points(g, "EPSG:6318+5703", 2020.0, **kw)
    return out.geometry.x[0], out.geometry.y[0]


@pytest.mark.parametrize("ellipsoid", ["+ellps=GRS80", "+a=6378137 +rf=298.257222101"])
def test_an_ellipsoid_alone_is_refused(ellipsoid):
    with pytest.raises(NoTransformPathError):
        _run(UTM + ellipsoid)


def test_stating_the_datum_is_the_remedy():
    want = _run("EPSG:6340")
    assert _run(UTM + "+ellps=GRS80", source_crs="EPSG:6340+5703") == want
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        assert _run(UTM + "+datum=NAD83") == pytest.approx(want, abs=2e-5)  # another realization


def test_towgs84_is_converted_and_the_route_warns():
    with pytest.warns(UserWarning, match="PROJ states no accuracy"):
        got = _run(UTM + "+ellps=GRS80 +towgs84=0,0,0")
    assert got == pytest.approx(_run("EPSG:6340"), abs=2e-5)
