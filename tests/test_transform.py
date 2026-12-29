"""groundcontrol.transform: route selection, height offsets, frame shifts and the record.

Planted tests need no PROJ grid: a GeoTIFF written here holds a plane, and stub
routes stand in for PROJ's candidate list. A test that needs a real grid is
skipped where the file is not installed and cannot be fetched (tests/_grids.py).
"""
import json
import os
import sys
import warnings
from pathlib import Path

import numpy as np
import pyproj
import pytest
import rasterio
from pyproj import Geod, Transformer
from rasterio.transform import from_origin

from _grids import G12B, G18, NADCON, PROJ_VERSION, grid_path, needs_grids
from groundcontrol import transform as T

# the stub routes here are not routes of the lookup: tests/test_transform_lookup.py covers it
pytestmark = pytest.mark.filterwarnings(
    "ignore::groundcontrol.transform.UnvalidatedRouteWarning")

LON0, LAT0 = -122.33, 47.61
A, B, C = -23.5, 2.0, -1.5          # the planted plane: m, m per degree lon, m per degree lat


def n_true(lon, lat, a=A):
    return a + B * (np.asarray(lon) - LON0) + C * (np.asarray(lat) - LAT0)


def plant(path, a=A):
    """A PROJ geoid grid (GeoTIFF) holding the plane, 2 x 2 degrees at 0.05 degree."""
    res, n = 0.05, 41
    west, north = LON0 - 1.0, LAT0 + 1.0
    lon, lat = west + res * np.arange(n), north - res * np.arange(n)
    g = n_true(*np.meshgrid(lon, lat), a=a).astype("float32")
    with rasterio.open(path, "w", driver="GTiff", height=n, width=n, count=1, dtype="float32",
                       crs="EPSG:4979",
                       transform=from_origin(west - res / 2, north + res / 2, res, res)) as d:
        d.write(g, 1)
        d.set_band_description(1, "geoid_undulation")
        d.set_band_unit(1, "metre")
        d.update_tags(TYPE="VERTICAL_OFFSET_GEOGRAPHIC_TO_VERTICAL", AREA_OR_POINT="Point")
    return str(path)


@pytest.fixture
def grid(tmp_path):
    return plant(tmp_path / "planted.tif")


@pytest.fixture
def pts():
    rng = np.random.default_rng(0)
    return LON0 + rng.uniform(-0.9, 0.9, 500), LAT0 + rng.uniform(-0.9, 0.9, 500)


# ---------------------------------------------------------------------------
# heights through a planted grid
# ---------------------------------------------------------------------------

def test_planted_plane_is_recovered_in_both_directions(grid, pts):
    lon, lat = pts
    up, rec = T.height_offset(lon, lat, crs="EPSG:6318", src_vertical="EPSG:5703",
                              dst_vertical="ellipsoid", geoid=grid, geoid_crs="EPSG:6318")
    # h = H + N: an orthometric height becomes ellipsoidal by adding the separation
    assert np.abs(up - n_true(lon, lat)).max() < 1e-5
    down, _ = T.height_offset(lon, lat, crs="EPSG:6318", src_vertical="ellipsoid",
                              dst_vertical="EPSG:5703", geoid=grid, geoid_crs="EPSG:6318")
    assert np.abs(down + n_true(lon, lat)).max() < 1e-5
    assert rec["route_source"] == "caller_grid"
    assert rec["grids"][0]["source"] == "caller" and len(rec["grids"][0]["sha256"]) == 64
    assert rec["grids"][0]["size"] == os.path.getsize(grid)
    assert rec["offsets"]["n_finite"] == 500
    json.dumps(rec)


def test_planted_plane_on_a_projected_grid(grid, pts):
    lon, lat = pts
    x, y = Transformer.from_crs("EPSG:6318", "EPSG:6339", always_xy=True).transform(lon, lat)
    off, rec = T.height_offset(x, y, crs="EPSG:6339", src_vertical="EPSG:5703",
                               dst_vertical="ellipsoid", geoid=grid, geoid_crs="EPSG:6318")
    assert np.abs(off - n_true(lon, lat)).max() < 1e-5
    assert rec["source_crs_name"].startswith("NAD83(2011) / UTM zone 10N")


def test_array_shape_and_nan_positions_are_kept(grid):
    lon = np.array([[LON0, np.nan], [LON0 + 0.1, LON0]])
    lat = np.array([[LAT0, LAT0], [np.nan, LAT0 + 0.1]])
    off, rec = T.height_offset(lon, lat, crs="EPSG:6318", src_vertical="EPSG:5703",
                               dst_vertical="ellipsoid", geoid=grid, geoid_crs="EPSG:6318")
    assert off.shape == (2, 2)
    assert np.isnan(off[0, 1]) and np.isnan(off[1, 0])
    assert off[0, 0] == pytest.approx(A, abs=1e-5)
    assert rec["offsets"]["n"] == 4 and rec["offsets"]["n_finite"] == 2


def test_point_outside_the_planted_grid_raises(grid):
    with pytest.raises(T.OutsideGridError, match="1 of 2 positions are outside the grid"):
        T.height_offset([LON0, LON0 + 5], [LAT0, LAT0], crs="EPSG:6318",
                        src_vertical="EPSG:5703", dst_vertical="ellipsoid", geoid=grid,
                        geoid_crs="EPSG:6318")


def test_missing_grid_file_raises_and_names_it(tmp_path):
    missing = str(tmp_path / "no_such_geoid.tif")
    with pytest.raises(FileNotFoundError, match="no_such_geoid.tif"):
        T.height_offset([LON0], [LAT0], crs="EPSG:6318", src_vertical="EPSG:5703",
                        dst_vertical="ellipsoid", geoid=missing, geoid_crs="EPSG:6318")


def test_grid_path_with_a_space(tmp_path):
    d = tmp_path / "a b"
    d.mkdir()
    g = plant(d / "planted.tif")
    off, _ = T.height_offset([LON0], [LAT0], crs="EPSG:6318", src_vertical="EPSG:5703",
                             dst_vertical="ellipsoid", geoid=g, geoid_crs="EPSG:6318")
    assert off[0] == pytest.approx(A, abs=1e-5)


def test_grid_path_needs_its_crs_and_one_ellipsoid_side(grid):
    kw = dict(crs="EPSG:6318", geoid=grid)
    with pytest.raises(ValueError, match="geoid_crs is required"):
        T.height_offset([LON0], [LAT0], src_vertical="EPSG:5703", dst_vertical="ellipsoid", **kw)
    with pytest.raises(ValueError, match="geographic CRS"):
        T.height_offset([LON0], [LAT0], src_vertical="EPSG:5703", dst_vertical="ellipsoid",
                        geoid_crs="EPSG:6339", **kw)
    with pytest.raises(ValueError, match="exactly one"):
        T.height_offset([LON0], [LAT0], src_vertical="EPSG:5703", dst_vertical="EPSG:5773",
                        geoid_crs="EPSG:6318", **kw)


def test_same_vertical_reference_needs_no_operation():
    off, rec = T.height_offset([LON0, np.nan], [LAT0, LAT0], crs="EPSG:6318",
                               src_vertical="EPSG:5703", dst_vertical="EPSG:5703")
    assert off[0] == 0.0 and np.isnan(off[1])
    assert rec["route_source"] == "none" and rec["operation"] is None
    off, rec = T.height_offset([LON0], [LAT0], crs="EPSG:6318", src_vertical="ellipsoid",
                               dst_vertical="Ellipsoid")
    assert off[0] == 0.0 and rec["route_source"] == "none"
    json.dumps(rec)


def test_an_undeclared_or_foot_vertical_is_refused():
    with pytest.raises(ValueError, match="Nothing is guessed"):
        T.height_offset([LON0], [LAT0], crs="EPSG:6318", src_vertical=None,
                        dst_vertical="ellipsoid")
    with pytest.raises(ValueError, match="not a vertical CRS"):
        T.height_offset([LON0], [LAT0], crs="EPSG:6318", src_vertical="EPSG:6318",
                        dst_vertical="ellipsoid")
    with pytest.raises(T.TransformRefused, match="meters, positive up"):   # NAVD88 height (ftUS)
        T.height_offset([LON0], [LAT0], crs="EPSG:6318", src_vertical="EPSG:6360",
                        dst_vertical="ellipsoid")


def test_positions_must_be_finite_somewhere_and_not_span_the_antimeridian():
    with pytest.raises(ValueError, match="no finite position"):
        T.height_offset([np.nan], [np.nan], crs="EPSG:6318", src_vertical="EPSG:5703",
                        dst_vertical="ellipsoid")
    with pytest.raises(ValueError, match="180 degree"):
        T.height_offset([-179.0, 179.0], [60.0, 60.0], crs="EPSG:4326", src_vertical="EPSG:5773",
                        dst_vertical="ellipsoid")


def test_the_area_of_0_to_360_longitudes_is_that_of_the_same_places():
    crs = pyproj.CRS("EPSG:7912").to_2d()
    lat = [60.0, 61.0]
    for east, west in (([200.0, 201.0], [-160.0, -159.0]), ([359.0, 361.0], [-1.0, 1.0]),
                       ([180.0, 190.0], [-180.0, -170.0])):
        assert T._bounds_4326(east, lat, crs) == pytest.approx(T._bounds_4326(west, lat, crs))
    assert T._bounds_4326([179.0, 180.0], lat, crs)[2] == 180.0
    # a rounding step past the meridian is the meridian, not the 0 to 360 branch
    step = np.nextafter(180.0, 181.0)
    assert T._bounds_4326([179.9, step], lat, crs)[2] == 180.0
    assert T._bounds_4326([-step, -179.9], lat, crs)[0] == -180.0
    for lon in ([170.0, 190.0], [170.0, -170.0]):
        with pytest.raises(ValueError, match="180 degree"):
            T._bounds_4326(lon, lat, crs)


def test_a_conversion_takes_0_to_360_longitudes():
    # Hawaii: the area of use of NAD83(PA11) does not reach the 180 degree meridian
    kw = dict(src_crs="EPSG:6321", dst_crs="EPSG:7912", coord_epoch=2015.0)
    args = np.array([19.6, 19.7]), np.array([100.0, 200.0])
    want, _ = T.transform_xyz(np.array([-155.5, -155.4]), *args, **kw)
    got, rec = T.transform_xyz(np.array([204.5, 204.6]), *args, **kw)
    assert np.allclose((got[0] - want[0] + 180.0) % 360.0 - 180.0, 0.0, rtol=0, atol=1e-11)
    assert np.allclose(got[2], want[2], rtol=0, atol=1e-8)
    assert rec["aoi_bounds_4326"][0] == pytest.approx(-155.5, abs=1e-4)
    kw = dict(src_crs="EPSG:6321", dst_crs="EPSG:7912", src_coord_epoch=2015.0)
    want, _ = T.frame_shift(np.array([-155.5, -155.4]), *args, **kw)
    got, _ = T.frame_shift(np.array([204.5, 204.6]), *args, **kw)
    assert np.allclose(got, want, rtol=0, atol=1e-8)


@needs_grids(G18)
def test_navd88_in_california_takes_0_to_360_longitudes():
    kw = dict(src_crs="EPSG:6318+5703", dst_crs="EPSG:6319")
    (_, _, want), one = T.transform_xyz([-122.3], [37.7], [50.0], **kw)
    (_, _, got), rec = T.transform_xyz([237.7], [37.7], [50.0], **kw)
    assert got[0] == pytest.approx(want[0], abs=1e-6)
    assert rec["operation"] == one["operation"]


# rows that are not converted: a height or a position that is not finite, far from the others
_IGNORED = (np.array([-122.3, 179.0, 179.0]), np.array([37.7, 60.0, np.nan]),
            np.array([10.0, np.nan, 10.0]))


def test_rows_that_are_not_converted_do_not_set_the_area_of_a_conversion():
    lon, lat, h = _IGNORED
    kw = dict(src_crs="EPSG:7912", dst_crs="EPSG:6319", coord_epoch=2015.0)
    got, rec = T.transform_xyz(lon, lat, h, **kw)
    want, one = T.transform_xyz(lon[:1], lat[:1], h[:1], **kw)
    assert [v[0] for v in got] == pytest.approx([v[0] for v in want], abs=1e-9)
    assert all(np.isnan(v[1:]).all() for v in got)
    assert rec["aoi_bounds_4326"] == one["aoi_bounds_4326"]


def test_rows_that_are_not_converted_do_not_set_the_area_of_a_frame_shift():
    lon, lat, h = _IGNORED
    kw = dict(src_crs="EPSG:7912", dst_crs="EPSG:6319", src_coord_epoch=2015.0)
    got, rec = T.frame_shift(lon, lat, h, **kw)
    want, one = T.frame_shift(lon[:1], lat[:1], h[:1], **kw)
    assert [v[0] for v in got] == pytest.approx([v[0] for v in want], abs=1e-9)
    assert all(np.isnan(v[1:]).all() for v in got)
    assert rec["aoi_bounds_4326"] == one["aoi_bounds_4326"]


def test_rows_that_are_not_converted_do_not_set_the_area_of_a_height_offset(monkeypatch):
    lon, lat, h = _IGNORED
    patch_route(monkeypatch, Route("geoid", 0.02, dz=-23.5))
    kw = dict(crs="EPSG:6318", src_vertical="EPSG:5703", dst_vertical="ellipsoid")
    off, rec = T.height_offset(lon, lat, h, **kw)
    assert off[0] == pytest.approx(-23.5) and np.isnan(off[1:]).all()
    assert rec["aoi_bounds_4326"][0] == pytest.approx(-122.3, abs=1e-4)
    assert rec["aoi_bounds_4326"][2] == pytest.approx(-122.3, abs=1e-4)
    # with no row to convert the finite positions still give the area, and every row is NaN
    off, rec = T.height_offset(lon[:1], lat[:1], np.array([np.nan]), **kw)
    assert np.isnan(off).all() and rec["aoi_bounds_4326"][0] == pytest.approx(-122.3, abs=1e-4)


def test_a_row_with_no_height_may_lie_outside_a_caller_grid(grid):
    lon, lat = np.array([LON0, LON0 + 40.0]), np.array([LAT0, LAT0])
    kw = dict(crs="EPSG:6318", src_vertical="EPSG:5703", dst_vertical="ellipsoid", geoid=grid,
              geoid_crs="EPSG:6318")
    off, _ = T.height_offset(lon, lat, np.array([10.0, np.nan]), **kw)
    assert np.isfinite(off[0]) and np.isnan(off[1])
    with pytest.raises(T.OutsideGridError, match="1 of 2"):
        T.height_offset(lon, lat, np.array([10.0, 10.0]), **kw)


# ---------------------------------------------------------------------------
# the selection rule, on stub routes
# ---------------------------------------------------------------------------

class Route:
    """A stand-in for one pyproj transformer of a TransformerGroup."""

    def __init__(self, name, accuracy, dz=0.0, dx=0.0, grids=(), aou=None):
        self.description, self.accuracy = name, accuracy
        self.definition = f"proj=noop dx={dx} dz={dz}"
        self.operations = [type("Op", (), {"grids": list(grids)})()] if grids else []
        self.area_of_use = aou
        self._dz, self._dx = dz, dx

    def transform(self, x, y, z, *t, errcheck=False):
        return np.asarray(x) + self._dx, np.asarray(y), np.asarray(z) + self._dz


class GridStub:
    def __init__(self, name, available=True, url=None, direct=True, open_license=True, path=""):
        self.short_name, self.available, self.full_name = name, available, path
        self.url = url or f"https://example.org/{name}"
        self.direct_download, self.open_license = direct, open_license


class OpStub:
    def __init__(self, name, accuracy, grids):
        self.name, self.accuracy, self.grids = name, accuracy, list(grids)


def groups(monkeypatch, *states):
    """Make TransformerGroup return each (routes, unavailable, best_available) in turn."""
    calls = []

    def fake(src, dst, **kw):
        routes, unavailable, best = states[min(len(calls), len(states) - 1)]
        calls.append(kw)
        return type("TG", (), {"transformers": list(routes),
                               "unavailable_operations": list(unavailable),
                               "best_available": best})()
    monkeypatch.setattr(T, "TransformerGroup", fake)
    return calls


SRC, DST = "EPSG:6318+5703", "EPSG:6319"
BOUNDS = (LON0 - 0.1, LAT0 - 0.1, LON0 + 0.1, LAT0 + 0.1)


def test_routes_of_similar_accuracy_that_disagree_raise(monkeypatch):
    groups(monkeypatch, ([Route("a", 0.02, dz=-23.5), Route("b", 0.03, dz=-23.7)], [], True))
    with pytest.raises(T.AmbiguousRouteError, match="differ by 0.2 m") as e:
        T.select_route(SRC, DST, BOUNDS)
    assert [c["name"] for c in e.value.diag["compared"]] == ["a", "b"]
    assert e.value.diag["spread_m"] == pytest.approx(0.2)
    assert str(e.value).endswith("The coordinates were not converted.")


def test_ambiguity_first_takes_projs_first_with_a_warning(monkeypatch):
    groups(monkeypatch, ([Route("a", 0.02, dz=-23.5), Route("b", 0.03, dz=-23.7)], [], True))
    with pytest.warns(UserWarning, match="taking PROJ's first"):
        t, sel = T.select_route(SRC, DST, BOUNDS, on_ambiguous="first")
    assert t.description == "a" and sel["spread_m"] == pytest.approx(0.2)


def test_a_much_less_accurate_route_is_not_compared(monkeypatch):
    groups(monkeypatch, ([Route("a", 0.015, dz=-23.5), Route("b", 0.15, dz=-23.7)], [], True))
    t, sel = T.select_route(SRC, DST, BOUNDS)
    assert t.description == "a" and len(sel["compared"]) == 1 and sel["spread_m"] == 0.0
    with pytest.raises(T.AmbiguousRouteError):          # a wider tolerance brings it in
        T.select_route(SRC, DST, BOUNDS, accuracy_tolerance_m=0.5)


def test_routes_that_agree_within_the_threshold_pass(monkeypatch):
    groups(monkeypatch, ([Route("a", 0.02, dz=-23.5), Route("b", 0.03, dz=-23.505)], [], True))
    t, sel = T.select_route(SRC, DST, BOUNDS)
    assert t.description == "a" and sel["spread_m"] == pytest.approx(0.005)
    with pytest.raises(T.AmbiguousRouteError):
        T.select_route(SRC, DST, BOUNDS, ambiguity_threshold_m=0.001)


def test_a_horizontal_disagreement_counts(monkeypatch):
    # 1e-6 degree of longitude at 47.6 N is 0.075 m
    groups(monkeypatch, ([Route("a", 0.02), Route("b", 0.03, dx=1e-6)], [], True))
    with pytest.raises(T.AmbiguousRouteError) as e:
        T.select_route("EPSG:7912", "EPSG:6319", BOUNDS)
    assert e.value.diag["spread_m"] == pytest.approx(0.075, abs=0.002)


def test_a_weak_route_is_refused_unless_the_limit_is_raised(monkeypatch):
    groups(monkeypatch, ([Route("ensemble", 2.05, dz=-24.0)], [], True))
    with pytest.raises(T.WeakRouteError, match="stated accuracy of 2.05 m"):
        T.select_route(SRC, DST, BOUNDS)
    assert T.select_route(SRC, DST, BOUNDS, max_accuracy_m=None)[0].description == "ensemble"
    assert T.select_route(SRC, DST, BOUNDS, max_accuracy_m=3.0)[0].description == "ensemble"
    # a route stated at exactly the limit is accepted; one just past it is not
    assert T.select_route(SRC, DST, BOUNDS, max_accuracy_m=2.05)[0].description == "ensemble"
    with pytest.raises(T.WeakRouteError, match="worse than the limit of 2.04 m"):
        T.select_route(SRC, DST, BOUNDS, max_accuracy_m=2.04)
    groups(monkeypatch, ([Route("egm96", 1.0, dz=-24.0)], [], True))
    assert T.select_route(SRC, DST, BOUNDS)[0].description == "egm96"        # the default


def test_unknown_accuracy_on_a_datum_change_is_refused(monkeypatch):
    groups(monkeypatch, ([Route("no accuracy", -1.0, dz=-24.0)], [], True))
    with pytest.raises(T.UnknownAccuracyError):
        T.select_route(SRC, DST, BOUNDS)
    t, sel = T.select_route(SRC, DST, BOUNDS, allow_unknown_accuracy=True)
    assert sel["chosen"]["accuracy_m"] is None and sel["rules"]["allow_unknown_accuracy"] is True
    # a projection alone changes no datum and has no accuracy to state
    assert T.select_route("EPSG:6318", "EPSG:6339", BOUNDS)[0].description == "no accuracy"


def test_area_of_use_must_contain_the_area(monkeypatch):
    aou = type("A", (), {"name": "elsewhere", "west": -100.0, "south": 30.0, "east": -90.0,
                         "north": 40.0})()
    groups(monkeypatch, ([Route("far", 0.02, dz=1.0, aou=aou)], [], True))
    with pytest.raises(T.OutsideAreaError, match="elsewhere"):
        T.select_route(SRC, DST, BOUNDS)


def test_require_operation_matches_whole_legs(monkeypatch):
    routes = [Route("X to Y (1) + Y to Z (2)", 0.02, dz=1.0), Route("X to Z (7)", 0.03, dz=1.0)]
    groups(monkeypatch, (routes, [], True))
    assert T.select_route(SRC, DST, BOUNDS, require_operation="X to Z (7)")[0] is routes[1]
    assert T.select_route(SRC, DST, BOUNDS, require_operation=["Y to Z (2)"])[0] is routes[0]
    with pytest.raises(T.NoRouteError, match="meets the request"):
        T.select_route(SRC, DST, BOUNDS, require_operation="to Z")
    with pytest.raises(ValueError):
        T.select_route(SRC, DST, BOUNDS, require_operation=" ")


def test_geoid_name_selects_among_routes(monkeypatch):
    routes = [Route("old", 0.02, dz=-23.5, grids=[GridStub("us_noaa_g1999u01.tif")]),
              Route("new", 0.03, dz=-23.7, grids=[GridStub("us_noaa_g2018u0.tif")])]
    groups(monkeypatch, (routes, [], True))
    t, sel = T.select_route(SRC, DST, BOUNDS, geoid="g2018u0")
    assert t.description == "new" and sel["spread_m"] == 0.0
    with pytest.raises(T.NoRouteError, match="us_noaa_g1999u01.tif"):
        T.select_route(SRC, DST, BOUNDS, geoid="egm2008")


def test_no_route_at_all(monkeypatch):
    groups(monkeypatch, ([], [], True))
    with pytest.raises(T.NoRouteError, match="without a ballpark step"):
        T.select_route(SRC, DST, BOUNDS)


def test_bad_arguments():
    with pytest.raises(ValueError, match="on_ambiguous"):
        T.select_route(SRC, DST, BOUNDS, on_ambiguous="warn")
    with pytest.raises(ValueError, match="fetch"):
        T.select_route(SRC, DST, BOUNDS, fetch="always")
    with pytest.raises(ValueError, match="four finite degrees"):
        T.select_route(SRC, DST, (0, 0, np.nan, 1))


# ---------------------------------------------------------------------------
# fetching a missing grid
# ---------------------------------------------------------------------------

@pytest.fixture
def fetch_env(monkeypatch, tmp_path):
    monkeypatch.delenv("PROJ_NETWORK", raising=False)
    userdir = tmp_path / "proj_user"
    userdir.mkdir()
    monkeypatch.setattr(T.pyproj.datadir, "get_user_data_dir", lambda create=False: str(userdir))
    got = []

    def download(url, dest, timeout=120.0):
        got.append(url)
        Path(dest).write_bytes(b"grid bytes")
    monkeypatch.setattr(T, "_download", download)
    return userdir, got


def missing_then_present(monkeypatch):
    need = OpStub("geoid route", 0.015, [GridStub("g_needed.tif", available=False)])
    return groups(monkeypatch, ([], [need], False),
                  ([Route("geoid route", 0.015, dz=-23.5, grids=[GridStub("g_needed.tif")])],
                   [], True))


def test_a_missing_grid_is_fetched_whole_and_recorded(monkeypatch, fetch_env):
    userdir, got = fetch_env
    calls = missing_then_present(monkeypatch)
    t, sel = T.select_route(SRC, DST, BOUNDS)
    assert got == ["https://example.org/g_needed.tif"] and len(calls) == 2
    f = sel["fetched"][0]
    assert f["path"] == str(userdir / "g_needed.tif") and f["size"] == 10
    assert f["sha256"] == __import__("hashlib").sha256(b"grid bytes").hexdigest()
    rec = T.transform_record(t, sel, source_crs=SRC, target_crs=DST)
    assert rec["grids"][0]["source"] == "fetched" and rec["grids"][0]["sha256"] == f["sha256"]
    json.dumps(rec)


@pytest.mark.parametrize("value", ["OFF", "off", "NO", "0", "false"])
def test_proj_network_off_forbids_the_fetch(monkeypatch, fetch_env, value):
    _, got = fetch_env
    monkeypatch.setenv("PROJ_NETWORK", value)
    missing_then_present(monkeypatch)
    with pytest.raises(T.MissingGridError, match="projsync --file g_needed.tif") as e:
        T.select_route(SRC, DST, BOUNDS)
    assert got == [] and "forbids fetching" in str(e.value)


@pytest.mark.parametrize("value", ["ON", "on", "YES", "TRUE", ""])
def test_proj_network_on_or_empty_allows_the_fetch(monkeypatch, fetch_env, value):
    _, got = fetch_env
    monkeypatch.setenv("PROJ_NETWORK", value)
    missing_then_present(monkeypatch)
    T.select_route(SRC, DST, BOUNDS)
    assert len(got) == 1


def test_fetch_never_and_a_failed_fetch_raise(monkeypatch, fetch_env):
    _, got = fetch_env
    missing_then_present(monkeypatch)
    with pytest.raises(T.MissingGridError, match="fetch='never'"):
        T.select_route(SRC, DST, BOUNDS, fetch="never")
    assert got == []

    def broken(url, dest, timeout=120.0):
        raise OSError("no route to host")
    monkeypatch.setattr(T, "_download", broken)
    missing_then_present(monkeypatch)
    with pytest.raises(T.MissingGridError, match="no route to host"):
        T.select_route(SRC, DST, BOUNDS)


def test_a_grid_that_may_not_be_downloaded_raises(monkeypatch, fetch_env):
    _, got = fetch_env
    need = OpStub("geoid route", 0.015, [GridStub("closed.tif", available=False,
                                                  open_license=False)])
    groups(monkeypatch, ([], [need], False))
    with pytest.raises(T.MissingGridError, match="cannot be fetched"):
        T.select_route(SRC, DST, BOUNDS)
    assert got == []


def test_only_the_grids_the_selection_needs_are_fetched(monkeypatch, fetch_env):
    _, got = fetch_env
    have = Route("good", 0.015, dz=-23.5, grids=[GridStub("have.tif")])
    worse = OpStub("worse", 4.0, [GridStub("worse.tif", available=False)])
    better = OpStub("better", 0.005, [GridStub("better.tif", available=False)])
    # the best route is available: nothing is fetched for a worse one
    groups(monkeypatch, ([have], [worse], True))
    T.select_route(SRC, DST, BOUNDS)
    assert got == []
    # a better route is unavailable: its grid alone is fetched
    groups(monkeypatch, ([have], [worse, better], False))
    T.select_route(SRC, DST, BOUNDS)
    assert got == ["https://example.org/better.tif"]
    # a named geoid that only an unavailable route uses is fetched
    got.clear()
    groups(monkeypatch, ([have], [worse], True))
    with pytest.raises(T.NoRouteError):     # the stub does not gain the route after the fetch
        T.select_route(SRC, DST, BOUNDS, geoid="worse.tif", max_accuracy_m=None)
    assert got == ["https://example.org/worse.tif"]


@pytest.mark.parametrize("geoid", [None, "named.tif"])
def test_a_required_operation_behind_a_missing_grid_is_fetched(monkeypatch, fetch_env, geoid):
    _, got = fetch_env
    # available without the required name: with no grid, or on the same grid as the named one
    other = Route("X to Y (1)", 0.001, dz=-23.5,
                  grids=[] if geoid is None else [GridStub("named.tif")])
    grid = GridStub("named.tif", available=False)
    named = Route("X to Z (2)", 0.02, dz=-23.7, grids=[GridStub("named.tif")])
    states = (([other], [OpStub("X to Z (2)", 0.02, [grid])], True),
              ([other, named], [], True))
    kw = dict(require_operation="X to Z (2)", geoid=geoid)
    groups(monkeypatch, *states)
    t, sel = T.select_route(SRC, DST, BOUNDS, **kw)
    assert t is named and got == ["https://example.org/named.tif"]
    assert [f["name"] for f in sel["fetched"]] == ["named.tif"]
    # without a fetch the refusal names the grid
    groups(monkeypatch, *states)
    with pytest.raises(T.MissingGridError, match="named.tif"):
        T.select_route(SRC, DST, BOUNDS, fetch="never", **kw)
    # a name that no operation holds is refused as before, and nothing is fetched
    got.clear()
    groups(monkeypatch, *states)
    with pytest.raises(T.NoRouteError, match="meets the request"):
        T.select_route(SRC, DST, BOUNDS, require_operation="X to W (3)", geoid=geoid)
    assert got == []


def test_a_better_named_operation_is_fetched_past_an_unnamed_best_one(monkeypatch, fetch_env):
    _, got = fetch_env
    best = Route("X to Y (1)", 0.001, dz=-23.5)
    weak = Route("X to M (3) + M to Z (2)", 0.5, dz=-23.6)
    better = OpStub("X to N (4) + M to Z (2)", 0.02, [GridStub("n.tif", available=False)])
    fetched = Route(better.name, 0.02, dz=-23.7, grids=[GridStub("n.tif")])
    after = ([best, fetched, weak], [], True)
    groups(monkeypatch, ([best, weak], [better], True), after)
    t, _ = T.select_route(SRC, DST, BOUNDS, require_operation="M to Z (2)")
    assert t is fetched and got == ["https://example.org/n.tif"]
    # the named operation that is available is PROJ's best: nothing is fetched
    got.clear()
    groups(monkeypatch, ([weak, best], [better], True), after)
    assert T.select_route(SRC, DST, BOUNDS, require_operation="M to Z (2)")[0] is weak
    assert got == []


def test_download_refuses_a_url_that_is_not_http(tmp_path):
    with pytest.raises(ValueError, match="not an http"):
        T._download("file:///etc/passwd", str(tmp_path / "x"))


# ---------------------------------------------------------------------------
# height rules on stub routes
# ---------------------------------------------------------------------------

def patch_route(monkeypatch, route):
    def fake(src, dst, bounds, **kw):
        c = T._candidate(route)
        return route, {"aoi_bounds_4326": list(bounds), "candidates": [T._public(c)],
                       "unavailable": [], "fetched": [], "chosen": T._public(c)}
    monkeypatch.setattr(T, "select_route", fake)


def test_a_height_route_that_moves_positions_is_refused(monkeypatch):
    patch_route(monkeypatch, Route("shifts", 0.02, dz=-23.5, dx=1e-6))
    with pytest.raises(T.MovesPositionsError, match="moves positions by up to 0.07"):
        T.height_offset([LON0], [LAT0], crs="EPSG:6318", src_vertical="EPSG:5703",
                        dst_vertical="ellipsoid")
    patch_route(monkeypatch, Route("holds", 0.02, dz=-23.5, dx=1e-9))     # 0.075 mm
    off, _ = T.height_offset([LON0], [LAT0], crs="EPSG:6318", src_vertical="EPSG:5703",
                             dst_vertical="ellipsoid")
    assert off[0] == pytest.approx(-23.5)


def test_no_change_between_two_vertical_references_is_refused(monkeypatch):
    patch_route(monkeypatch, Route("null", 0.02, dz=0.0))
    with pytest.raises(T.NotConvertedError, match="changed no height"):
        T.height_offset([LON0, LON0 + 0.1], [LAT0, LAT0], crs="EPSG:6318",
                        src_vertical="EPSG:5703", dst_vertical="ellipsoid")


def test_a_result_that_is_not_finite_is_refused(monkeypatch):
    class Inf(Route):
        def transform(self, x, y, z, *t, errcheck=False):
            if errcheck:
                raise pyproj.exceptions.ProjError("Network error when accessing a remote resource")
            return np.asarray(x), np.asarray(y), np.full(np.shape(x), np.inf)
    patch_route(monkeypatch, Inf("unreachable", 0.02))
    with pytest.raises(T.NotConvertedError, match="Network error"):
        T.height_offset([LON0], [LAT0], crs="EPSG:6318", src_vertical="EPSG:5703",
                        dst_vertical="ellipsoid")


def test_heights_are_passed_to_the_route(monkeypatch):
    class Scaled(Route):
        def transform(self, x, y, z, *t, errcheck=False):
            return np.asarray(x), np.asarray(y), np.asarray(z) * 1.001 - 23.5
    patch_route(monkeypatch, Scaled("depends on height", 0.02))
    kw = dict(crs="EPSG:6318", src_vertical="EPSG:5703", dst_vertical="ellipsoid")
    assert T.height_offset([LON0], [LAT0], **kw)[0][0] == pytest.approx(-23.5)
    assert T.height_offset([LON0], [LAT0], [1000.0], **kw)[0][0] == pytest.approx(-22.5)


# ---------------------------------------------------------------------------
# real grids and operations
# ---------------------------------------------------------------------------

def _bilinear(name, lon, lat):
    """The grid value at each point, read with rasterio and interpolated with numpy."""
    with rasterio.open(grid_path(name)) as d:
        g, tr = d.read(1).astype("float64"), d.transform
    col = (np.asarray(lon) % 360.0 - (tr.c % 360.0)) / tr.a - 0.5
    row = (np.asarray(lat) - tr.f) / tr.e - 0.5
    c0, r0 = np.floor(col).astype(int), np.floor(row).astype(int)
    fc, fr = col - c0, row - r0
    return ((1 - fr) * ((1 - fc) * g[r0, c0] + fc * g[r0, c0 + 1])
            + fr * ((1 - fc) * g[r0 + 1, c0] + fc * g[r0 + 1, c0 + 1]))


SITES = np.array([[-122.33, 47.61], [-115.14, 36.17], [-121.76, 46.85], [-122.42, 37.77]])


@needs_grids(G18)
def test_navd88_offset_equals_an_independent_read_of_geoid18():
    lon, lat = SITES[:, 0], SITES[:, 1]
    off, rec = T.height_offset(lon, lat, crs="EPSG:6318", src_vertical="EPSG:5703",
                               dst_vertical="ellipsoid")
    truth = _bilinear(G18, lon, lat)
    assert np.all(truth < -15) and np.all(truth > -35)      # CONUS west: N is -15 to -35 m
    assert np.abs(off - truth).max() < 1e-4
    back, _ = T.height_offset(lon, lat, crs="EPSG:6318", src_vertical="ellipsoid",
                              dst_vertical="EPSG:5703")
    assert np.abs(back + truth).max() < 1e-4
    g = rec["grids"][0]
    assert g["name"] == "us_noaa_g2018u0.tif" and g["source"] == "local"
    assert g["size"] == os.path.getsize(grid_path(G18)) and len(g["sha256"]) == 64
    assert rec["accuracy_m"] == pytest.approx(0.015) and rec["route_source"] == "registry"
    assert rec["environment"]["proj"] == pyproj.proj_version_str
    assert len(rec["candidates"]) == 1
    json.dumps(rec)


@needs_grids(G18)
def test_navd88_offset_does_not_depend_on_height_or_projection():
    lon, lat = SITES[:1, 0], SITES[:1, 1]
    kw = dict(src_vertical="EPSG:5703", dst_vertical="ellipsoid")
    a = T.height_offset(lon, lat, crs="EPSG:6318", **kw)[0]
    b = T.height_offset(lon, lat, [4000.0], crs="EPSG:6318", **kw)[0]
    x, y = Transformer.from_crs("EPSG:6318", "EPSG:6339", always_xy=True).transform(lon, lat)
    c = T.height_offset(x, y, crs="EPSG:6339", **kw)[0]
    assert abs(a[0] - b[0]) < 1e-6 and abs(a[0] - c[0]) < 1e-6


@needs_grids(G18)
def test_wgs84_ensemble_with_navd88_is_refused():
    lon, lat = SITES[:1, 0], SITES[:1, 1]
    kw = dict(crs="EPSG:4326", src_vertical="EPSG:5703", dst_vertical="ellipsoid")
    with pytest.raises(T.WeakRouteError, match="declare the datum realization") as e:
        T.height_offset(lon, lat, **kw)
    assert len(e.value.diag["candidates"]) > 1
    with pytest.raises(T.WeakRouteError):                       # naming the geoid is not enough
        T.height_offset(lon, lat, geoid="g2018u0", **kw)
    # the caller may accept the 4 m route, a null step between NAD83(2011) and the ensemble
    off, rec = T.height_offset(lon, lat, geoid="g2018u0", max_accuracy_m=5.0, **kw)
    assert off[0] == pytest.approx(_bilinear(G18, lon, lat)[0], abs=1e-4)
    assert rec["rules"]["max_accuracy_m"] == 5.0 and rec["accuracy_m"] > 1.0


@needs_grids(G18)
def test_itrf_to_navd88_is_one_route_at_the_default_tolerance():
    lon, lat = SITES[:, 0], SITES[:, 1]
    (x, y, z), rec = T.transform_xyz(lon, lat, np.zeros(4), src_crs="EPSG:7912",
                                     dst_crs="EPSG:6318+5703", coord_epoch=2020.0)
    assert len(rec["compared"]) == 1 and "NAD83(2011) to NAVD88 height (3)" in rec["operation"]
    assert np.all((z > 15) & (z < 36))
    with pytest.raises(T.AmbiguousRouteError):                  # older geoids come in at 0.5 m
        T.transform_xyz(lon[:1], lat[:1], np.zeros(1), src_crs="EPSG:7912",
                        dst_crs="EPSG:6318+5703", coord_epoch=2020.0, accuracy_tolerance_m=0.5)


# the Helmert between ITRF2014 and NAD83(2011) needs no grid

def test_frame_shift_matches_pyproj_and_moves_with_the_epoch():
    lon, lat, h = SITES[:, 0], SITES[:, 1], np.array([50.0, 600.0, 2000.0, 10.0])
    (dE, dN, dU), rec = T.frame_shift(lon, lat, h, src_crs="EPSG:7912", dst_crs="EPSG:6318",
                                      src_coord_epoch=2026.9)
    direct = Transformer.from_crs("EPSG:7912", "EPSG:6319", always_xy=True)
    lo2, la2, h2 = direct.transform(lon, lat, h, np.full(4, 2026.9))[:3]
    az, _, dist = Geod(ellps="GRS80").inv(lon, lat, lo2, la2)
    dist = dist * (1.0 + h / 6371000.0)     # the geodesic is on the ellipsoid, the point at h
    assert np.abs(dE - dist * np.sin(np.radians(az))).max() < 1e-4
    assert np.abs(dN - dist * np.cos(np.radians(az))).max() < 1e-4
    assert np.abs(dU - (h2 - h)).max() < 1e-4
    assert np.all((dE > 1.0) & (dE < 2.0)) and np.all(np.abs(dN) < 1.0)   # CONUS west, meters
    (dE0, dN0, _), _ = T.frame_shift(lon, lat, h, src_crs="EPSG:7912", dst_crs="EPSG:6318",
                                     src_coord_epoch=2010.0)
    rate = np.hypot(dE - dE0, dN - dN0) / 16.9
    assert np.all((rate > 0.010) & (rate < 0.030))          # plate motion, m per year
    assert rec["time_dependent"] is True and rec["coord_epoch_in"] == 2026.9
    assert set(rec["offsets"]) == {"dE", "dN", "dU"}
    json.dumps(rec)


def test_frame_shift_needs_an_epoch_and_is_zero_within_one_frame():
    with pytest.raises(T.EpochRequiredError, match="Pass src_coord_epoch"):
        T.frame_shift([LON0], [LAT0], [0.0], src_crs="EPSG:7912", dst_crs="EPSG:6318")
    with pytest.raises(ValueError, match="decimal years"):
        T.frame_shift([LON0], [LAT0], [0.0], src_crs="EPSG:7912", dst_crs="EPSG:6318",
                      src_coord_epoch=20269.0)
    (dE, dN, dU), rec = T.frame_shift([LON0, np.nan], [LAT0, LAT0], [0.0, 0.0],
                                      src_crs="EPSG:6339", dst_crs="EPSG:6318+5703",
                                      src_coord_epoch=2020.0)
    assert dE[0] == dN[0] == dU[0] == 0.0 and np.isnan(dE[1]) and rec["route_source"] == "none"


def test_frame_shift_from_the_wgs84_ensemble_is_refused():
    with pytest.raises((T.WeakRouteError, T.AmbiguousRouteError, T.NoRouteError)):
        T.frame_shift([LON0], [LAT0], [0.0], src_crs="EPSG:4326", dst_crs="EPSG:6318",
                      src_coord_epoch=2020.0)


@pytest.mark.parametrize("src,dst", [("EPSG:4989", "EPSG:7912"), ("EPSG:7912", "EPSG:4989")])
def test_a_pair_pyproj_cannot_list_is_a_refusal_that_names_both_crss(src, dst):
    # SIRGAS 2000 and ITRF2014: pyproj raises a bare IndexError while it builds the list
    names = [pyproj.CRS(c).name for c in (src, dst)]
    xyz, kw = ([-47.0], [-15.0], [100.0]), dict(src_crs=src, dst_crs=dst)
    for call in (lambda: T.transform_xyz(*xyz, coord_epoch=2020.0, **kw),
                 lambda: T.frame_shift(*xyz, src_coord_epoch=2020.0, **kw)):
        with pytest.raises(T.NoRouteError) as err:
            call()
        assert all(repr(n) in str(err.value) for n in names)
        assert err.value.diag["source_crs"] == names[0]


@pytest.mark.parametrize("error", [IndexError("list index out of range"),
                                   pyproj.exceptions.ProjError("planted")])
def test_an_error_while_the_candidate_list_is_built_is_a_refusal(monkeypatch, error):
    def group(*args, **kwargs):
        raise error
    monkeypatch.setattr(T, "TransformerGroup", group)
    with pytest.raises(T.NoRouteError, match="could not build the list") as err:
        T.transform_xyz([LON0], [LAT0], [0.0], src_crs="EPSG:7912", dst_crs="EPSG:6319",
                        coord_epoch=2020.0)
    assert "'ITRF2014' -> 'NAD83(2011)'" in str(err.value) and err.value.__cause__ is error


def test_transform_xyz_requires_an_epoch_on_a_time_dependent_route():
    lon, lat, h = SITES[:, 0], SITES[:, 1], np.zeros(4)
    with pytest.raises(T.EpochRequiredError, match="Pass coord_epoch"):
        T.transform_xyz(lon, lat, h, src_crs="EPSG:7912", dst_crs="EPSG:6319")
    (x, y, z), rec = T.transform_xyz(lon, lat, h, src_crs="EPSG:7912", dst_crs="EPSG:6319",
                                     coord_epoch=2026.9)
    direct = Transformer.from_crs("EPSG:7912", "EPSG:6319", always_xy=True)
    lo2, la2, h2 = direct.transform(lon, lat, h, np.full(4, 2026.9))[:3]
    assert np.abs(x - lo2).max() < 1e-12 and np.abs(y - la2).max() < 1e-12
    assert np.abs(z - h2).max() < 1e-9
    assert rec["coord_epoch_in"] == 2026.9
    json.dumps(rec)


def test_transform_xyz_keeps_nan_and_a_static_route_needs_no_epoch():
    x = np.array([500000.0, np.nan])
    y = np.array([5270000.0, 5270000.0])
    (lo, la, h), rec = T.transform_xyz(x, y, np.array([10.0, 10.0]),
                                       src_crs=pyproj.CRS("EPSG:6339").to_3d(),
                                       dst_crs="EPSG:6319")
    assert lo[0] == pytest.approx(-123.0, abs=1e-9) and h[0] == 10.0 and np.isnan(lo[1])
    assert rec["coord_epoch_in"] is None


# ---------------------------------------------------------------------------
# small parts
# ---------------------------------------------------------------------------

def test_record_of_an_array_epoch_and_offsets():
    sel = {"aoi_bounds_4326": list(BOUNDS)}
    rec = T.transform_record(None, sel, source_crs="EPSG:7912", target_crs="EPSG:6319",
                             coord_epoch_in=np.array([2019.0, 2021.0]),
                             offsets=np.array([1.0, np.nan, 3.0]))
    assert rec["coord_epoch_in"]["min"] == 2019.0 and rec["coord_epoch_in"]["max"] == 2021.0
    assert rec["offsets"] == {"n": 3, "n_finite": 2, "min": 1.0, "median": 2.0, "max": 3.0}
    assert rec["source_crs_wkt"].startswith("GEOGCRS") and rec["route_source"] == "none"
    assert rec["environment"]["pyproj"] == pyproj.__version__
    json.dumps(rec)


def test_sha256_follows_the_file(tmp_path):
    p = tmp_path / "f.bin"
    p.write_bytes(b"one")
    a = T._sha256(str(p))
    p.write_bytes(b"other")
    assert T._sha256(str(p)) != a


def test_no_warning_on_a_plain_conversion(grid):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        # numpy's own notice to pyproj 3.7, about arrays of one element
        warnings.filterwarnings("ignore", "Conversion of an array", DeprecationWarning)
        T.height_offset([LON0], [LAT0], crs="EPSG:6318", src_vertical="EPSG:5703",
                        dst_vertical="ellipsoid", geoid=grid, geoid_crs="EPSG:6318")


# ---------------------------------------------------------------------------
# a height grid belongs to one frame; heights need an axis in meters
# ---------------------------------------------------------------------------

def test_a_height_route_through_a_change_of_frame_is_refused(monkeypatch):
    r = Route("geoid using frame change", 0.015, dz=-23.5)
    r.definition = "proj=pipeline step proj=cart step proj=helmert x=1 step inv proj=cart " \
                   "step proj=vgridshift grids=g.tif step proj=cart step inv proj=helmert x=1"
    patch_route(monkeypatch, r)
    with pytest.raises(T.FrameMismatchError, match=r"steps \['cart', 'helmert'\]"):
        T.height_offset([LON0], [LAT0], crs="EPSG:7912", src_vertical="EPSG:5703",
                        dst_vertical="ellipsoid")
    # PROJ's name says "using" for a projection too, and geogoffset is a constant height
    r.definition = "proj=pipeline step inv proj=utm zone=10 step proj=vgridshift grids=g.tif " \
                   "step proj=geogoffset dh=0.1 step proj=utm zone=10"
    r.description = "A height to B height (1) using UTM zone 10N"
    off, _ = T.height_offset([LON0], [LAT0], crs="EPSG:6318", src_vertical="EPSG:5703",
                             dst_vertical="ellipsoid")
    assert off[0] == pytest.approx(-23.5)


@needs_grids(G18)
def test_navd88_on_itrf2014_is_refused_and_the_two_calls_agree_with_transform_xyz():
    lon, lat, ep = SITES[:, 0], SITES[:, 1], 2020.0
    h = np.array([50.0, 600.0, 2000.0, 10.0])                  # ITRF2014 ellipsoidal heights
    for direction in (("EPSG:5703", "ellipsoid"), ("ellipsoid", "EPSG:5703")):
        with pytest.raises(T.FrameMismatchError, match="ITRF2014 to NAD83.2011."):
            T.height_offset(lon, lat, crs="EPSG:7912", src_vertical=direction[0],
                            dst_vertical=direction[1])
    # the full conversion of the points, then the same thing in two calls
    (lo2, la2, H), _ = T.transform_xyz(lon, lat, h, src_crs="EPSG:7912",
                                       dst_crs="EPSG:6318+5703", coord_epoch=ep)
    n, _ = T.height_offset(lo2, la2, crs="EPSG:6318", src_vertical="EPSG:5703",
                           dst_vertical="ellipsoid")
    (_, _, dU), _ = T.frame_shift(lon, lat, h, src_crs="EPSG:7912", dst_crs="EPSG:6318",
                                  src_coord_epoch=ep)
    assert np.abs((H + n - dU) - h).max() < 1e-3
    # the frame term that the refused route leaves out, western United States
    assert np.all((dU > 0.2) & (dU < 0.9))
    assert np.abs(n - _bilinear(G18, lo2, la2)).max() < 1e-4


def test_a_caller_grid_on_another_frame_is_refused(grid):
    for crs in ("EPSG:7912", "EPSG:4269", "EPSG:32610"):
        with pytest.raises(T.FrameMismatchError, match="frame_shift"):
            T.height_offset([LON0], [LAT0] if crs != "EPSG:32610" else [5273000.0], crs=crs,
                            src_vertical="EPSG:5703", dst_vertical="ellipsoid", geoid=grid,
                            geoid_crs="EPSG:6318")


def test_ellipsoidal_heights_of_a_foot_crs_are_refused():
    if pyproj.CRS("EPSG:6599").to_3d().axis_info[2].unit_name == "metre":
        pytest.skip("before PROJ 9.9 the 3D form of a foot CRS has its height in meters, "
                    "and there is nothing to refuse")
    for a, b in (("EPSG:5703", "ellipsoid"), ("ellipsoid", "EPSG:5703")):
        with pytest.raises(T.TransformRefused, match="US survey foot"):
            T.height_offset([1200000.0], [800000.0], crs="EPSG:6599", src_vertical=a,
                            dst_vertical=b, fetch="never")


def test_transform_xyz_refuses_a_side_with_no_height_axis_or_feet_or_geocentric():
    x, y, z = [500000.0], [5270000.0], [100.0]
    with pytest.raises(ValueError, match="src_crs .* has no height axis"):
        T.transform_xyz(x, y, z, src_crs="EPSG:6339", dst_crs="EPSG:6318+5703")
    with pytest.raises(ValueError, match="dst_crs .* has no height axis"):
        T.transform_xyz(x, y, z, src_crs="EPSG:6339+5703", dst_crs="EPSG:6318")
    with pytest.raises(ValueError, match="no height axis"):
        T.transform_xyz([LON0], [LAT0], z, src_crs="EPSG:4326", dst_crs="EPSG:32610")
    with pytest.raises(T.TransformRefused, match="US survey foot"):
        T.transform_xyz(x, y, z, src_crs="EPSG:6339+5703", dst_crs="EPSG:6318+6360")
    with pytest.raises(ValueError, match="geocentric"):
        T.transform_xyz(x, y, z, src_crs="EPSG:7789", dst_crs="EPSG:6319", coord_epoch=2020.0)


def test_frame_shift_refuses_a_geocentric_crs():
    for kw in (dict(src_crs="EPSG:7912", dst_crs="EPSG:6317"),
               dict(src_crs="EPSG:7789", dst_crs="EPSG:6318")):
        with pytest.raises(ValueError, match="geocentric"):
            T.frame_shift([LON0], [LAT0], [50.0], src_coord_epoch=2020.0, **kw)


def test_a_registered_null_frame_change_is_not_refused():
    # WGS 84 (G2139) to ITRF2014 is a zero transformation in the registry
    lon, lat, h = SITES[:, 0], SITES[:, 1], np.full(4, 100.0)
    (dE, dN, dU), rec = T.frame_shift(lon, lat, h, src_crs="EPSG:9755", dst_crs="EPSG:7912",
                                      src_coord_epoch=2020.0)
    assert max(np.abs(dE).max(), np.abs(dN).max(), np.abs(dU).max()) < 1e-3
    assert rec["operation"] is not None
    (x, y, z), _ = T.transform_xyz(lon, lat, h, src_crs="EPSG:9754", dst_crs="EPSG:7912",
                                   coord_epoch=2020.0)
    assert np.abs(z - h).max() < 1e-6


def test_one_vertical_crs_given_two_ways_is_the_same_reference():
    wkt = pyproj.CRS("EPSG:5703").to_wkt()
    off, rec = T.height_offset([LON0], [LAT0], crs="EPSG:6318", src_vertical="EPSG:5703",
                               dst_vertical=wkt)
    assert off[0] == 0.0 and rec["route_source"] == "none"


def test_a_point_on_the_180_meridian_and_the_zero_record():
    assert T._bounds_4326([-180.0], [-17.0], pyproj.CRS("EPSG:7912").to_2d())[0] == -180.0
    assert T._bounds_4326([180.0], [-17.0], pyproj.CRS("EPSG:7912").to_2d())[2] == 180.0
    _, rec = T.frame_shift([LON0], [LAT0], [0.0], src_crs="EPSG:6318", dst_crs="EPSG:6339",
                           src_coord_epoch=2020.0)
    assert rec["time_dependent"] is False


# ---------------------------------------------------------------------------
# fetch: a short download, fetch="never" with the PROJ network, the same process
# ---------------------------------------------------------------------------

class _Resp:
    def __init__(self, body, declared):
        self._body, self.headers = body, {} if declared is None else {"Content-Length": declared}

    def read(self, n):
        out, self._body = self._body[:n], self._body[n:]
        return out

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


@pytest.mark.parametrize("body,declared,ok", [
    (b"x" * 1000, "1000000", False), (b"", None, False), (b"", "0", False),
    (b"x" * 1000, "1000", True), (b"x" * 1000, None, True)])
def test_download_keeps_only_a_whole_body(monkeypatch, tmp_path, body, declared, ok):
    monkeypatch.setattr(T.urllib.request, "urlopen",
                        lambda url, timeout=None: _Resp(body, declared))
    dest = tmp_path / "g.tif"
    if ok:
        T._download("https://example.org/g.tif", str(dest))
        assert dest.stat().st_size == 1000 and dest.stat().st_mode & 0o044
    else:
        with pytest.raises(OSError, match="bytes"):
            T._download("https://example.org/g.tif", str(dest))
    assert dest.exists() is ok and [p.name for p in tmp_path.iterdir()] == (["g.tif"] if ok else [])


def test_fetch_never_refuses_a_grid_that_is_not_a_local_file(monkeypatch, tmp_path):
    local = tmp_path / "g_here.tif"
    local.write_bytes(b"grid")
    remote = Route("geoid route", 0.015, dz=-23.5, grids=[GridStub(
        "g_remote.tif", path="https://cdn.example.org/g_remote.tif")])
    groups(monkeypatch, ([remote], [], True))
    with pytest.raises(T.MissingGridError, match=r"g_remote.tif.*fetch='never'"):
        T.select_route(SRC, DST, BOUNDS, fetch="never")
    t, sel = T.select_route(SRC, DST, BOUNDS)                  # the default reads it remotely
    rec = T.transform_record(t, sel, source_crs=SRC, target_crs=DST)
    assert rec["grids"][0]["source"] == "network" and rec["grids"][0]["sha256"] is None
    here = Route("geoid route", 0.015, dz=-23.5, grids=[GridStub("g_here.tif", path=str(local))])
    groups(monkeypatch, ([here], [], True))
    assert T.select_route(SRC, DST, BOUNDS, fetch="never")[0] is here


_SAME_PROCESS = r"""
import os, shutil, sys
from groundcontrol import transform as T
src, got = sys.argv[1], []
def download(url, dest, timeout=120.0):
    got.append(os.path.basename(dest))
    shutil.copy(src, dest)
T._download = download
kw = dict(crs="EPSG:6318", src_vertical="EPSG:5703", dst_vertical="ellipsoid")
off, rec = T.height_offset([-122.33], [47.61], **kw)
off2, _ = T.height_offset([-122.33], [47.61], **kw)
print(repr(float(off[0])), repr(float(off2[0])), rec["grids"][0]["source"], ",".join(got))
"""


@needs_grids(G18)
def test_a_fetched_grid_is_used_in_the_process_that_fetched_it(tmp_path):
    import subprocess
    env = {k: v for k, v in os.environ.items() if k != "PROJ_NETWORK"}
    env["PROJ_USER_WRITABLE_DIRECTORY"] = str(tmp_path)
    env["PYTHONPATH"] = os.pathsep.join(
        [str(Path(T.__file__).parents[1])] + [p for p in [env.get("PYTHONPATH")] if p])
    r = subprocess.run([sys.executable, "-c", _SAME_PROCESS, grid_path(G18)], env=env,
                       capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stderr[-2000:]
    a, b, source, got = r.stdout.split()
    assert float(a) == pytest.approx(-23.6932, abs=1e-3) and a == b
    assert source == "fetched" and got == "us_noaa_g2018u0.tif"     # one fetch, not two


def test_a_vertical_crs_read_from_a_geotiff_header_is_the_same_reference(tmp_path):
    path = tmp_path / "navd88.tif"
    with rasterio.open(path, "w", driver="GTiff", height=2, width=2, count=1, dtype="float32",
                       crs=pyproj.CRS("EPSG:6339+5703").to_wkt(),
                       transform=from_origin(500000.0, 5270000.0, 1.0, 1.0)) as d:
        d.write(np.zeros((1, 2, 2), "float32"))
    with rasterio.open(path) as d:
        declared = pyproj.CRS.from_wkt(d.crs.to_wkt())
    v = T.vertical_of(declared)
    assert not v.is_exact_same(pyproj.CRS("EPSG:5703"))          # two encodings of one datum
    off, rec = T.height_offset([500000.5], [5269999.5], crs=declared, src_vertical=v,
                               dst_vertical="EPSG:5703")
    assert off[0] == 0.0 and rec["route_source"] == "none"


def test_vertical_of_and_height_crs():
    assert T.vertical_of("EPSG:6339+5703").to_epsg() == 5703
    assert T.vertical_of("EPSG:6319") == "ellipsoid"
    assert T.vertical_of(pyproj.CRS("EPSG:6339").to_3d()) == "ellipsoid"
    for bad in ("EPSG:6339", "EPSG:6318", "EPSG:5703", "EPSG:6317"):
        with pytest.raises(ValueError, match="declares no vertical reference"):
            T.vertical_of(bad)
    c = T.height_crs("EPSG:6339+5703", "EPSG:5703")
    assert c.is_compound and T.vertical_of(c).to_epsg() == 5703
    assert len(T.height_crs("EPSG:6339", "ellipsoid").axis_info) == 3
    with pytest.raises(T.TransformRefused, match="US survey foot"):
        T.height_crs("EPSG:6339", "EPSG:6360")
    _, rec = T.height_offset([LON0], [LAT0], crs="EPSG:6318", src_vertical="EPSG:5703",
                             dst_vertical="EPSG:5703")
    assert rec["source_crs_wkt"] == T.height_crs("EPSG:6318", "EPSG:5703").to_wkt()


# ---------------------------------------------------------------------------
# a compound CRS pairs a vertical datum with the frame of its height grid
# ---------------------------------------------------------------------------

@needs_grids(G18)
def test_transform_xyz_refuses_navd88_paired_with_itrf2014():
    lon, lat, z = SITES[:, 0], SITES[:, 1], np.full(4, 100.0)
    for kw in (dict(src_crs="EPSG:9000+5703", dst_crs="EPSG:7912"),
               dict(src_crs="EPSG:7912", dst_crs="EPSG:9000+5703"),
               dict(src_crs="EPSG:9000+5703", dst_crs="EPSG:6319"),
               dict(src_crs="EPSG:9000+5703", dst_crs="EPSG:6318+5703"),   # no grid in the route
               dict(src_crs="EPSG:6318+5703", dst_crs="EPSG:9000+5703")):
        with pytest.raises((T.FrameMismatchError, T.NoRouteError), match="ITRF2014") as err:
            T.transform_xyz(lon, lat, z, coord_epoch=2020.0, **kw)
        assert "NAVD88 height" in str(err.value)
        # PROJ 9.5 cannot list the operations between the two NAVD88 pairings
        assert err.type is T.FrameMismatchError or PROJ_VERSION < (9, 7)
    # on the grid's own frame the points convert, and equal an independent composition:
    # my read of GEOID18, then pyproj's 3D NAD83(2011) -> ITRF2014 at the epoch
    (_, _, h), _ = T.transform_xyz(lon, lat, z, src_crs="EPSG:6318+5703", dst_crs="EPSG:7912",
                                   coord_epoch=2020.0)
    want = Transformer.from_crs("EPSG:6319", "EPSG:7912", always_xy=True).transform(
        lon, lat, z + _bilinear(G18, lon, lat), np.full(4, 2020.0))[2]
    assert np.abs(h - want).max() < 1e-3
    assert np.all(np.abs(h - (z + _bilinear(G18, lon, lat))) > 0.2)     # the frame term


def test_own_frame_check_reads_the_candidates(monkeypatch):
    c = pyproj.CRS("EPSG:9000+5703")
    through = Route("geoid using frame", 0.015)
    through.definition = "proj=pipeline step proj=helmert x=1 step proj=vgridshift grids=g.tif"
    pure, weak, unknown = Route("geoid", 0.015), Route("null step", 4.0), Route("geoid", None)
    need = [OpStub("x", 0.015, [GridStub("g.tif", available=False)])]
    # (candidates, allow unknown accuracy) -> outcome
    for routes, allow, want in (
            ([through], False, T.FrameMismatchError),
            ([through, pure], False, None),
            ([through, weak], False, T.FrameMismatchError),   # a 4 m null step does not vouch
            ([weak], False, None),                            # the only operation there is
            ([unknown], False, T.FrameMismatchError),
            ([unknown], True, None),
            ([through, unknown], True, T.FrameMismatchError),
            ([], False, T.MissingGridError)):                 # cannot be checked: say so
        groups(monkeypatch, (routes, need, True))
        if want is None:
            T._check_own_frame(c, BOUNDS, "src_crs", allow)
        else:
            with pytest.raises(want, match=r"src_crs.*g\.tif") as e:
                T._check_own_frame(c, BOUNDS, "src_crs", allow)
            assert type(e.value) is want
    T._check_own_frame(pyproj.CRS("EPSG:7912"), BOUNDS, "src_crs")     # not compound


def test_vertical_to_vertical_on_one_frame_is_not_a_frame_change():
    # NAP to EVRF2000 is a constant offset, which PROJ writes as geogoffset dh=
    for crs, x, y in (("EPSG:4937", 5.0, 52.0), ("EPSG:25831", 637000.0, 5763000.0)):
        off, rec = T.height_offset([x], [y], crs=crs, src_vertical="EPSG:5709",
                                   dst_vertical="EPSG:5730")
        assert off[0] == pytest.approx(-0.005, abs=1e-6), crs
        assert rec["grids"] == []


def test_a_caller_grid_takes_wgs84_read_back_from_a_raster(grid, tmp_path):
    path = tmp_path / "wgs84.tif"
    with rasterio.open(path, "w", driver="GTiff", height=2, width=2, count=1, dtype="float32",
                       crs="EPSG:4326", transform=from_origin(LON0, LAT0, 0.01, 0.01)) as d:
        d.write(np.zeros((1, 2, 2), "float32"))
    with rasterio.open(path) as d:
        declared = pyproj.CRS.from_wkt(d.crs.to_wkt())
    assert declared.datum.name != pyproj.CRS("EPSG:4979").datum.name    # "ensemble" is dropped
    off, _ = T.height_offset([LON0], [LAT0], crs=declared, src_vertical="EPSG:3855",
                             dst_vertical="ellipsoid", geoid=grid, geoid_crs="EPSG:4979")
    assert off[0] == pytest.approx(A, abs=1e-5)
    with pytest.raises(T.FrameMismatchError):                       # a realization is not it
        T.height_offset([LON0], [LAT0], crs="EPSG:9755", src_vertical="EPSG:3855",
                        dst_vertical="ellipsoid", geoid=grid, geoid_crs="EPSG:4979")


def test_height_crs_refuses_a_geocentric_crs():
    with pytest.raises(ValueError, match="geocentric"):
        T.height_crs("EPSG:7789", "ellipsoid")


def test_a_reprojection_on_one_frame_and_vertical_datum_needs_no_grid(monkeypatch):
    def no_group(*a, **k):
        raise AssertionError("the own-frame check ran")
    monkeypatch.setattr(T, "_check_own_frame", no_group)
    x, y, z = np.array([500000.0]), np.array([5270000.0]), np.array([100.0])
    for src, dst in (("EPSG:6339+5703", "EPSG:6318+5703"), ("EPSG:32610+3855", "EPSG:4326+3855"),
                     ("EPSG:32610+5703", "EPSG:4326+5703")):     # the last pairing is not judged
        (lo, la, h), _ = T.transform_xyz(x, y, z, src_crs=src, dst_crs=dst, fetch="never")
        assert h[0] == 100.0 and lo[0] == pytest.approx(-123.0, abs=1e-9)


@needs_grids(G18)
def test_a_raised_accuracy_limit_does_not_let_a_null_step_vouch_for_a_frame():
    # WGS 84 (G2139) + NAVD88: PROJ's only frame-free operation is stated at meters
    for limit in (1.0, 6.0, None):
        with pytest.raises((T.FrameMismatchError, T.WeakRouteError, T.AmbiguousRouteError)):
            T.transform_xyz(SITES[:, 0], SITES[:, 1], np.full(4, 100.0),
                            src_crs="EPSG:9755+5703", dst_crs="EPSG:7912", coord_epoch=2020.0,
                            max_accuracy_m=limit)


# ---------------------------------------------------------------------------
# a horizontal grid shift is not a change of frame for heights
# ---------------------------------------------------------------------------

def test_frame_steps_tells_a_horizontal_grid_from_a_step_that_changes_heights():
    f = T._frame_steps
    assert f("proj=pipeline step proj=vgridshift grids=g.tif") == ([], [])
    assert f("+proj=pipeline +step +proj=hgridshift +grids=h.tif +step +proj=vgridshift "
             "+grids=g.tif") == ([], ["hgridshift"])
    assert f("proj=pipeline step proj=gridshift no_z_transform grids=h.tif") == ([], ["gridshift"])
    # a gridshift with no such word may hold a height band: it counts unless shown otherwise
    assert f("proj=pipeline step proj=gridshift grids=h.tif") == (["gridshift"], [])
    assert f("proj=pipeline step proj=gridshift grids=no_such_grid.tif", probe=(LON0, LAT0)) == (
        ["gridshift"], [])
    assert f("proj=pipeline step proj=cart step proj=helmert x=1 step inv proj=cart step "
             "proj=hgridshift grids=h.tif") == (["cart", "helmert"], ["hgridshift"])


def test_a_horizontal_grid_before_the_geoid(monkeypatch):
    r = Route("geoid using a horizontal grid", 0.115, dz=-23.5)
    r.definition = "proj=pipeline step proj=hgridshift grids=h.tif step proj=vgridshift " \
                   "grids=g.tif step inv proj=hgridshift grids=h.tif"
    groups(monkeypatch, ([r], [], True))
    assert T._check_own_frame(pyproj.CRS("EPSG:5498"), BOUNDS, "src_crs") is True
    pure = Route("geoid", 0.115, dz=-23.5)
    groups(monkeypatch, ([pure], [], True))
    assert T._check_own_frame(pyproj.CRS("EPSG:5498"), BOUNDS, "src_crs") is False
    r.definition += " step proj=gridshift grids=no_such_3d_grid.tif"
    groups(monkeypatch, ([r], [], True))
    with pytest.raises(T.FrameMismatchError):
        T._check_own_frame(pyproj.CRS("EPSG:5498"), BOUNDS, "src_crs")
    # an offset to the ellipsoid of the CRS itself is still refused: the frame the grid
    # leads to has its own ellipsoidal heights
    r.definition = "proj=pipeline step proj=hgridshift grids=h.tif step proj=vgridshift grids=g.tif"
    patch_route(monkeypatch, r)
    with pytest.raises(T.FrameMismatchError, match="hgridshift"):
        T.height_offset([LON0], [LAT0], crs="EPSG:4269", src_vertical="EPSG:5703",
                        dst_vertical="ellipsoid")


@needs_grids(G18, *NADCON)
def test_navd88_on_nad83_1986_converts_through_geoid18():
    lon, lat, z = SITES[:, 0], SITES[:, 1], np.full(4, 100.0)
    (lo2, la2, h), rec = T.transform_xyz(lon, lat, z, src_crs="EPSG:5498", dst_crs="EPSG:6319")
    assert "us_noaa_g2018u0.tif" in [g["name"] for g in rec["grids"]]
    assert np.abs(h - (z + _bilinear(G18, lo2, la2))).max() < 1e-3
    moved = Geod(ellps="GRS80").inv(lon, lat, lo2, la2)[2]
    assert np.all((moved > 0.1) & (moved < 3.0))        # the horizontal grids were applied
    (_, _, H), _ = T.transform_xyz(lon, lat, z, src_crs="EPSG:5498", dst_crs="EPSG:6318+5703")
    assert np.abs(H - z).max() < 1e-9                   # one vertical datum: heights unchanged
    # PROJ's 3D route between the two realizations changes the ellipsoidal height, so
    # ellipsoidal heights on NAD83(1986) itself are not the geoid route's
    dh = Transformer.from_crs(pyproj.CRS("EPSG:4269").to_3d(), "EPSG:6319",
                              always_xy=True).transform(lon, lat, z)[2] - z
    assert np.all(np.abs(dh) > 0.02)
    with pytest.raises((T.FrameMismatchError, T.AmbiguousRouteError)):
        T.transform_xyz(lon, lat, z, src_crs="EPSG:5498", dst_crs=pyproj.CRS("EPSG:4269").to_3d())
    with pytest.raises(T.FrameMismatchError, match="horizontal grid"):
        T.transform_xyz(lon, lat, z, src_crs="EPSG:5498", dst_crs=pyproj.CRS("EPSG:4269").to_3d(),
                        on_ambiguous="first")
    with pytest.raises((T.FrameMismatchError, T.AmbiguousRouteError)):
        T.height_offset(lon, lat, crs="EPSG:4269", src_vertical="EPSG:5703",
                        dst_vertical="ellipsoid", geoid="g2018u0")


# ---------------------------------------------------------------------------
# frame_shift without an epoch; frame_kind; on_frame
# ---------------------------------------------------------------------------

def test_frame_shift_needs_no_epoch_between_two_static_frames(monkeypatch):
    static = Route("static grid shift", 0.05, dx=1e-5)
    static.definition = "proj=pipeline step proj=hgridshift grids=h.tif"
    groups(monkeypatch, ([static], [], True))
    kw = dict(src_crs="EPSG:4152", dst_crs="EPSG:6318")           # NAD83(HARN), NAD83(2011)
    (dE, dN, dU), rec = T.frame_shift([LON0], [LAT0], [10.0], **kw)
    assert dE[0] == pytest.approx(0.75, abs=0.01) and abs(dN[0]) < 1e-6 and abs(dU[0]) < 1e-6
    assert rec["coord_epoch_in"] is None and rec["time_dependent"] is False
    (dE2, _, _), rec2 = T.frame_shift([LON0], [LAT0], [10.0], src_coord_epoch=2015.0, **kw)
    assert dE2[0] == dE[0] and rec2["coord_epoch_in"] == 2015.0
    moving = Route("helmert with rates", 0.05, dx=1e-5)
    moving.definition = "proj=pipeline step proj=helmert x=1 dx=0.001 t_epoch=2010"
    groups(monkeypatch, ([moving], [], True))
    with pytest.raises(T.EpochRequiredError):
        T.frame_shift([LON0], [LAT0], [10.0], **kw)
    # a dynamic frame on either side needs the epoch whatever the pipeline says
    groups(monkeypatch, ([static], [], True))
    with pytest.raises(T.EpochRequiredError):
        T.frame_shift([LON0], [LAT0], [10.0], src_crs="EPSG:7912", dst_crs="EPSG:6318")


@pytest.mark.parametrize("code,kind", [
    ("EPSG:4326", "ensemble"), ("EPSG:4979", "ensemble"), ("EPSG:32610", "ensemble"),
    ("EPSG:4258", "ensemble"), ("EPSG:25832", "ensemble"), ("EPSG:32610+3855", "ensemble"),
    ("+proj=longlat +datum=WGS84", "ensemble"),
    ("EPSG:4269", "generic"), ("EPSG:26910", "generic"), ("EPSG:5498", "generic"),
    ("+proj=longlat +datum=NAD83", "generic"), ("+proj=utm +zone=10 +ellps=GRS80", "generic"),
    ("EPSG:6318", "realization"), ("EPSG:6339+5703", "realization"), ("EPSG:6319", "realization"),
    ("EPSG:4152", "realization"), ("EPSG:7912", "realization"), ("EPSG:9755", "realization"),
    ("EPSG:4267", "realization"), ("EPSG:7844", "realization")])
def test_frame_kind(code, kind):
    assert T.frame_kind(code) == kind
    c = pyproj.CRS(code)
    if not c.is_compound and len(c.axis_info) == 2:       # as a file header gives it back
        assert T.frame_kind(pyproj.CRS.from_wkt(c.to_wkt("WKT1_GDAL"))) == kind


def test_frame_kind_agrees_with_the_package_rules():
    from groundcontrol.crs import nad83_realization
    from groundcontrol.geodesy import is_wgs84_ensemble
    codes = ["EPSG:4326", "EPSG:4979", "EPSG:32610", "EPSG:9755", "EPSG:7912", "EPSG:6318",
             "EPSG:4269", "EPSG:26910", "EPSG:4152", "EPSG:4759", "EPSG:6339"]
    for code in codes:
        k = T.frame_kind(code)
        assert not is_wgs84_ensemble(pyproj.CRS(code)) or k == "ensemble", code
        r = nad83_realization(code)
        if r is not None:           # the package reads bare NAD83 as NAD83(1986)
            assert (k == "generic") == (r.datum_code == 6269), code
    with pytest.raises(ValueError, match="no geodetic datum"):
        T.frame_kind("EPSG:5703")


def test_on_frame_keeps_the_projection_and_replaces_the_datum():
    c = T.on_frame("EPSG:32610", "EPSG:6318")
    assert c.is_projected and c.geodetic_crs.datum.name == pyproj.CRS("EPSG:6318").datum.name
    # the same numbers are the same map position: project one longitude and latitude both ways
    a = Transformer.from_crs("EPSG:6318", c, always_xy=True).transform(LON0, LAT0)
    b = Transformer.from_crs("EPSG:6318", "EPSG:6339", always_xy=True).transform(LON0, LAT0)
    assert a == pytest.approx(b, abs=1e-6)
    assert T.on_frame("EPSG:6339+5703", "EPSG:7912").geodetic_crs.datum.name == \
        pyproj.CRS("EPSG:7912").datum.name
    assert T.on_frame("EPSG:4326", "EPSG:6319") == pyproj.CRS("EPSG:6318")
    assert [ax.unit_name for ax in T.on_frame("EPSG:6599", "EPSG:7912").axis_info] == \
        ["US survey foot"] * 2
    d = T.ellipsoid_difference("EPSG:6318", "EPSG:4326")           # GRS 1980 against WGS 84
    assert d["semi_major_m"] == 0.0 and 5e-5 < abs(d["semi_minor_m"]) < 2e-4
    assert d["same_for_labels"] is True
    with pytest.raises(ValueError, match="cannot be relabeled"):
        T.on_frame("EPSG:26710", "EPSG:6318")                       # Clarke 1866 against GRS 1980
    with pytest.raises(ValueError, match="geocentric"):
        T.on_frame("EPSG:7789", "EPSG:6318")


def test_a_null_frame_change_at_the_limit_is_refused():
    # ETRS89 to the WGS 84 ensemble: PROJ's operation changes no coordinate, stated 1 m
    kw = dict(src_crs="EPSG:4258", dst_crs="EPSG:4326", src_coord_epoch=2020.0)
    with pytest.raises(T.WeakRouteError, match="without changing any coordinate"):
        T.frame_shift([9.0], [50.0], [50.0], **kw)
    with pytest.raises(T.WeakRouteError, match="without changing any coordinate"):
        T.transform_xyz([9.0], [50.0], [50.0], src_crs="EPSG:4937", dst_crs="EPSG:4979",
                        coord_epoch=2020.0)
    (dE, dN, dU), rec = T.frame_shift([9.0], [50.0], [50.0], max_accuracy_m=2.0, **kw)
    assert rec["accuracy_m"] == 1.0 and abs(dE[0]) < 1e-3


@needs_grids(G18, G12B)
def test_a_named_superseded_geoid_model_resolves_and_is_not_the_default():
    """A survey that declares GEOID12B: naming the grid finds the operation EPSG superseded.
    With no name the current model is used, and the record names its grid."""
    lon, lat, H = np.array([-115.2, -115.0]), np.array([36.1, 36.2]), np.array([600.0, 650.0])
    kw = dict(src_crs="EPSG:6318+5703", dst_crs="EPSG:6319", fetch="never")
    (_, _, z18), r18 = T.transform_xyz(lon, lat, H, **kw)
    assert [g["name"] for g in r18["grids"]] == ["us_noaa_g2018u0.tif"] and r18["validated"]
    with pytest.warns(T.UnvalidatedRouteWarning):
        (_, _, z12), r12 = T.transform_xyz(lon, lat, H, geoid="g2012bu0", **kw)
    assert "NAD83(2011) to NAVD88 height (1)" in r12["operation"]
    assert [g["name"] for g in r12["grids"]] == ["us_noaa_g2012bu0.tif"]
    assert not r12["validated"]
    # an independent pipeline on the same grid
    want = Transformer.from_pipeline(
        "+proj=pipeline +step +proj=unitconvert +xy_in=deg +xy_out=rad "
        "+step +proj=vgridshift +grids=us_noaa_g2012bu0.tif +multiplier=1 "
        "+step +proj=unitconvert +xy_in=rad +xy_out=deg").transform(lon, lat, H)[2]
    assert np.abs(z12 - want).max() < 1e-6
    d = z12 - z18
    assert 1e-4 < np.abs(d).max() < 0.05          # the two models differ, by millimeters here
    with pytest.raises(T.NoRouteError):           # a model that is on another datum realization
        T.transform_xyz(lon, lat, H, geoid="g2009", **kw)


# ---- the anchor epoch of a static datum, and epoch arrays ----------------------------------

@pytest.mark.parametrize("code,want", [
    ("EPSG:6319", 2010.0), ("EPSG:6318", 2010.0), ("EPSG:6340", 2010.0),
    ("EPSG:6340+5703", 2010.0), ("EPSG:6322", 2010.0),
    ("EPSG:4269", None), ("EPSG:4759", None), ("EPSG:4979", None), ("EPSG:5703", None),
    ("EPSG:7912", None), ("EPSG:9989", None)])
def test_anchor_epoch_is_read_from_the_datum_and_never_guessed(code, want):
    got = T.anchor_epoch(code)
    if want is not None and "ANCHOREPOCH" not in pyproj.CRS(code).to_wkt():
        pytest.skip("this PROJ database states no anchor epoch")
    assert got == want
    assert T.anchor_epoch(pyproj.CRS(code)) == want


_ESRI_UTM10 = (
    'PROJCS["NAD_1983_2011_UTM_Zone_10N",GEOGCS["GCS_NAD_1983_2011",DATUM["D_NAD_1983_2011",'
    'SPHEROID["GRS_1980",6378137.0,298.257222101]],PRIMEM["Greenwich",0.0],'
    'UNIT["Degree",0.0174532925199433]],PROJECTION["Transverse_Mercator"],'
    'PARAMETER["False_Easting",500000.0],PARAMETER["False_Northing",0.0],'
    'PARAMETER["Central_Meridian",-123.0],PARAMETER["Scale_Factor",0.9996],'
    'PARAMETER["Latitude_Of_Origin",0.0],UNIT["Meter",1.0]]')


@pytest.mark.parametrize("code,want", [
    ("EPSG:6340", 2010.0), ("EPSG:6339", 2010.0), ("EPSG:6318", 2010.0),
    ("EPSG:6340+5703", 2010.0),
    ("EPSG:26910", None), ("EPSG:32610", None), ("EPSG:4269", None), ("EPSG:2955", None),
    ("EPSG:7912", None)])
def test_anchor_epoch_of_a_crs_read_back_from_a_geotiff(tmp_path, code, want):
    if "ANCHOREPOCH" not in pyproj.CRS("EPSG:6318").to_wkt():
        pytest.skip("this PROJ database states no anchor epoch")
    path = tmp_path / "t.tif"
    with rasterio.open(path, "w", driver="GTiff", width=2, height=2, count=1, dtype="float32",
                       crs=code, transform=from_origin(5e5, 5e6, 1.0, 1.0)) as ds:
        ds.write(np.zeros((1, 2, 2), "float32"))
    with rasterio.open(path) as ds:
        crs = pyproj.CRS.from_wkt(ds.crs.to_wkt())
    assert T.anchor_epoch(crs) == want
    assert T.anchor_epoch(crs.geodetic_crs) == want


def test_anchor_epoch_from_a_datum_code_or_exact_name_only():
    if "ANCHOREPOCH" not in pyproj.CRS("EPSG:6318").to_wkt():
        pytest.skip("this PROJ database states no anchor epoch")
    assert T.anchor_epoch(pyproj.CRS.from_wkt(_ESRI_UTM10)) == 2010.0     # datum code kept
    geog = pyproj.CRS("EPSG:6318").to_json_dict()
    geog["datum"].pop("anchor_epoch", None)
    geog["datum"].pop("id", None)
    geog.pop("id", None)
    assert T.anchor_epoch(pyproj.CRS.from_json_dict(geog)) == 2010.0     # exact name
    for name in ("NAD83", "NAD83 (2011)", "Japanese Geodetic Datum 2011", "my datum"):
        d = {**geog, "datum": {**geog["datum"], "name": name}}
        assert T.anchor_epoch(pyproj.CRS.from_json_dict(d)) is None      # no near matches
    other = {**geog, "datum": {**geog["datum"], "ellipsoid": {
        "name": "WGS 84", "semi_major_axis": 6378137, "inverse_flattening": 298.257223563}}}
    assert T.anchor_epoch(pyproj.CRS.from_json_dict(other)) is None      # another ellipsoid


def test_anchor_epoch_of_a_registry_datum_whose_name_ends_in_a_space():
    try:
        geog = pyproj.CRS("EPSG:10952").to_json_dict()
    except pyproj.exceptions.CRSError:
        pytest.skip("this PROJ database has no EPSG:10952")
    want = geog["datum"].pop("anchor_epoch", None)
    if want is None or not geog["datum"]["name"].endswith(" "):
        pytest.skip("this PROJ database states the datum differently")
    geog["datum"].pop("id", None)
    geog.pop("id", None)
    assert T.anchor_epoch(pyproj.CRS.from_json_dict(geog)) == float(want) == 2025.0


def test_epoch_array_is_decimal_years_only():
    assert T.epoch_array(2010.5, (2,), "t").tolist() == [2010.5, 2010.5]
    for bad in (20220101.0, 10.0, np.nan):
        with pytest.raises(ValueError, match="t must be finite decimal years"):
            T.epoch_array(bad, (2,), "t")
