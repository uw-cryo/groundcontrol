"""groundcontrol.transform: the lookup of checked routes.

The lookup classifies the selected route and never changes it. A route outside
the lookup is still returned, with a warning. A test that needs a grid file is
skipped where the file is not installed and cannot be fetched (tests/_grids.py).
"""
import contextlib
import warnings

import numpy as np
import pyproj
import pytest

from _grids import E08, E96, G12A, G18, NADCON, NGVD29, PROJ_VERSION, grid_path, needs_grids
from groundcontrol import transform as T

SEATTLE = (-123.0, 47.0, -122.0, 48.0)
ANCHORAGE = (-150.0, 61.0, -149.0, 62.0)
EPOCH = 2020.0


def needs_epsg(code):
    """Skip where the PROJ database is older than the EPSG code."""
    try:
        pyproj.CRS(f"EPSG:{code}")
        known = True
    except pyproj.exceptions.CRSError:
        known = False
    return pytest.mark.skipif(not known, reason=f"this PROJ database has no EPSG:{code}")


CHECKED = [
    pytest.param("EPSG:6318+5703", "EPSG:6319", SEATTLE, marks=needs_grids(G18)),
    pytest.param("EPSG:6319", "EPSG:6318+5703", SEATTLE, marks=needs_grids(G18)),
    pytest.param("EPSG:6318+5703", "EPSG:6319", ANCHORAGE, marks=needs_grids(G12A)),
    pytest.param("EPSG:4326+3855", "EPSG:4979", SEATTLE, marks=needs_grids(E08)),
    pytest.param("EPSG:9755+3855", "EPSG:9754", SEATTLE, marks=needs_grids(E08)),
    pytest.param("EPSG:32610+3855", "EPSG:4979", SEATTLE, marks=needs_grids(E08)),
    pytest.param("EPSG:4326+5773", "EPSG:4979", SEATTLE, marks=needs_grids(E96)),
    ("EPSG:6319", "EPSG:7911", SEATTLE),
    ("EPSG:6319", "EPSG:7912", SEATTLE),
    ("EPSG:7912", "EPSG:6319", SEATTLE),
    ("EPSG:6319", "EPSG:9989", SEATTLE),
    ("EPSG:6319", "EPSG:9754", SEATTLE),
    ("EPSG:7912", "EPSG:9989", SEATTLE),
    ("EPSG:9754", "EPSG:7912", SEATTLE),
    ("EPSG:9989", "EPSG:9754", SEATTLE),
    ("EPSG:7911", "EPSG:7912", SEATTLE),
    ("EPSG:7911", "EPSG:9989", SEATTLE),
    ("EPSG:6319", "EPSG:7663", SEATTLE),            # WGS 84 (G1674)
    ("EPSG:6319", "EPSG:7665", SEATTLE),            # WGS 84 (G1762)
    # WGS 84 (G2296)
    pytest.param("EPSG:6319", "EPSG:10605", SEATTLE, marks=needs_epsg(10605)),
    pytest.param("EPSG:9989", "EPSG:10605", SEATTLE, marks=needs_epsg(10605)),
    ("EPSG:7911", "EPSG:7665", SEATTLE),
    pytest.param("EPSG:7912", "EPSG:6318+5703", SEATTLE, marks=needs_grids(G18)),
    pytest.param("EPSG:9754", "EPSG:6318+5703", SEATTLE, marks=needs_grids(G18)),
    pytest.param("EPSG:6318+5703", "EPSG:7912", SEATTLE, marks=needs_grids(G18)),
    pytest.param("EPSG:6339+5703", "EPSG:9989", SEATTLE, marks=needs_grids(G18)),
    pytest.param("EPSG:6318+5703", "EPSG:9755+3855", SEATTLE, marks=needs_grids(G18, E08)),
    # a conversion that changes no reference: itself, 3D to 2D, a map projection
    ("EPSG:6319", "EPSG:6319", SEATTLE),
    ("EPSG:7912", "EPSG:7912", SEATTLE),
    ("EPSG:4979", "EPSG:4979", SEATTLE),
    ("EPSG:6318", "EPSG:6319", SEATTLE),
    ("EPSG:4326", "EPSG:4326", SEATTLE),
    ("EPSG:6318+5703", "EPSG:6318+5703", SEATTLE),
    ("EPSG:4326+3855", "EPSG:4326+3855", SEATTLE),
    ("EPSG:6318+5703", "EPSG:6339+5703", SEATTLE),
    ("EPSG:4326+3855", "EPSG:32610+3855", SEATTLE),
    pytest.param("EPSG:5498", "EPSG:6319", SEATTLE, marks=needs_grids(G18, *NADCON)),
    pytest.param("EPSG:6319", "EPSG:5498", SEATTLE, marks=needs_grids(G18, *NADCON)),
]

# pairs PROJ converts without a refusal here, which the lookup does not hold
UNCHECKED = [
    pytest.param("EPSG:4957", "EPSG:7912", "High Accuracy Reference Network",
                 marks=needs_grids(*NADCON)),
    pytest.param("EPSG:4152+5702", "EPSG:6318+5703", "High Accuracy Reference Network",
                 marks=needs_grids(G18, *NADCON, *NGVD29)),
    pytest.param("EPSG:4269+5703", "EPSG:7912", "North American Datum 1983",
                 marks=needs_grids(G18, *NADCON)),
    pytest.param("EPSG:6318", "EPSG:4269", "North American Datum 1983", marks=needs_grids(*NADCON)),
    # PROJ's direct Helmert between two WGS 84 realizations: 41 mm from the route via ITRF2008
    ("EPSG:7663", "EPSG:7665", "two WGS 84 realizations"),
    ("EPSG:7665", "EPSG:9754", "two WGS 84 realizations"),
]


@contextlib.contextmanager
def g2139_heights():
    """PROJ 9.5 takes the EGM2008 step on WGS 84 (G2139) through the ensemble, stated at 5 m,
    and the route is refused at the default limit. PROJ 9.7 and later must convert it."""
    try:
        yield
    except T.WeakRouteError:
        if PROJ_VERSION >= (9, 7):
            raise
        pytest.skip(f"PROJ {pyproj.proj_version_str} states EGM2008 on WGS 84 (G2139) at 5 m, "
                    "and the route is refused")


def _select(src, dst, bounds, **kw):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        t, sel = T.select_route(src, dst, bounds, fetch="never", **kw)
    return t, sel, [w for w in caught if issubclass(w.category, T.UnvalidatedRouteWarning)]


@pytest.mark.parametrize("src, dst, bounds", CHECKED)
def test_checked_route_is_validated_without_warning(src, dst, bounds):
    with g2139_heights() if "EPSG:9755+3855" in (src, dst) else contextlib.nullcontext():
        _, sel, caught = _select(src, dst, bounds)
    assert sel["validated"] is True
    assert " -> " in sel["validated_note"]
    assert not caught


@pytest.mark.parametrize("src, dst, word", UNCHECKED)
def test_route_outside_lookup_is_returned_with_warning(src, dst, word):
    t, sel, caught = _select(src, dst, SEATTLE)
    assert t is not None                      # not blocked
    assert sel["validated"] is False
    assert word in sel["validated_note"]
    assert len(caught) == 1 and "not one of the checked routes" in str(caught[0].message)


@needs_grids(*NADCON)
def test_warning_can_be_made_an_error_by_the_caller():
    with warnings.catch_warnings():
        warnings.simplefilter("error", T.UnvalidatedRouteWarning)
        with pytest.raises(T.UnvalidatedRouteWarning):
            T.select_route("EPSG:4957", "EPSG:7912", SEATTLE, fetch="never")


def test_ambiguous_route_taken_first_is_not_validated():
    with pytest.raises(T.AmbiguousRouteError):
        T.select_route("EPSG:7665", "EPSG:7912", SEATTLE, fetch="never")
    _, sel, caught = _select("EPSG:7665", "EPSG:7912", SEATTLE, on_ambiguous="first")
    assert sel["spread_m"] > 0.01
    assert sel["validated"] is False and "differ by" in sel["validated_note"]
    assert len(caught) == 1


def test_direct_wgs84_helmert_differs_from_the_route_through_itrf2008():
    # the reason the direct Helmert is outside the lookup: G1674 and G1762 are both tied to
    # ITRF2008 by a null operation, and the direct Helmert moves a height by centimeters
    t, sel, _ = _select("EPSG:7663", "EPSG:7665", SEATTLE)
    z = t.transform(-122.5, 47.5, 100.0, 2020.0)[2]
    assert 0.02 < abs(z - 100.0) < 0.07


@needs_grids(E96)
def test_route_through_the_wgs84_ensemble_is_not_validated():
    # reached by raising the accuracy limit: PROJ ties the realization to the ensemble by a
    # null step and the ensemble to a North American frame by another, 0.2 m off at epoch 2010
    _, sel, caught = _select("EPSG:9989", "EPSG:9057+5773", SEATTLE, max_accuracy_m=None,
                             on_ambiguous="first")
    assert sel["validated"] is False and len(caught) == 1


@pytest.mark.parametrize("name", [
    "Conversion from ITRF2020 (geog3D) to ITRF2020 (geocentric) + ITRF2020 to NAD83(2011) (1) + "
    "NAD83(2011) to WGS 84 (1) + WGS 84 to WGS 84 (G1762)",
    "Inverse of WGS 84 to WGS 84 (G2139) + Inverse of NAD83(2011) to WGS 84 (1) + "
    "Inverse of ITRF2008 to NAD83(2011) (1)",
    "ITRF2014 to GDA2020 (1) + Inverse of WGS 84 (G1762) to GDA2020 (1)",
    "WGS 84 (G1150) to ITRF2000 (1) + ITRF2000 to ITRF2014 (1)",
    "ITRF_2008_To_NAD_1983_2011", "NTF vers RGF93",
    "Null geographic offset from NAD83(2011) to WGS 84",
])
def test_leg_outside_the_lookup(name):
    assert T._unchecked_legs(name + T._AXIS_SUFFIX)


@pytest.mark.parametrize("name", [
    "Inverse of UTM zone 10N + Inverse of NAD83(2011) to NAVD88 height (3) + Conversion from "
    "NAD83(2011) (geog3D) to NAD83(2011) (geocentric) + Inverse of ITRF2020 to NAD83(2011) (1) + "
    "Conversion from ITRF2020 (geocentric) to ITRF2020 (geog3D)",
    "Inverse of Conversion from ITRF2014 (geocentric) to ITRF2014 (geog3D) + "
    "ITRF2014 to NAD83(2011) (1) + NAD83(2011) to NAVD88 height (3)",
    "WGS 84 (G2139) to EGM2008 height (from WGS 84 to EGM2008 height (1))",
    "Inverse of WGS 84 (G2139) to ITRF2014 (1) + ITRF2014 to ITRF2020 (1)",
    "NAD83 to NAD83(2011) (NADCON5, CONUS) + Inverse of NAD83(2011) to NAVD88 height (3)",
    "axis order change (2D)", "stub",
])
def test_legs_of_the_lookup(name):
    assert T._unchecked_legs(name + T._AXIS_SUFFIX) == []


def test_record_carries_the_lookup_result():
    lon, lat, h = np.array([-122.3]), np.array([47.6]), np.array([10.0])
    _, rec = T.frame_shift(lon, lat, h, src_crs="EPSG:6319", dst_crs="EPSG:7912",
                           src_coord_epoch=EPOCH, fetch="never")
    assert rec["validated"] is True and "2014" in rec["validated_note"]


def test_record_without_a_selected_route_has_no_lookup_result():
    rec = T.transform_record(None, {"route_source": "none"}, source_crs="EPSG:6319",
                             target_crs="EPSG:6319")
    assert rec["validated"] is None and rec["validated_note"] is None


def test_lookup_failure_does_not_stop_a_conversion(monkeypatch):
    def boom(*a, **k):
        raise KeyError("planted")
    monkeypatch.setattr(T, "_validate", boom)
    t, sel, caught = _select("EPSG:6319", "EPSG:7912", SEATTLE)
    assert t is not None and sel["validated"] is False
    assert "could not read the route" in sel["validated_note"] and len(caught) == 1


def test_lookup_does_not_change_the_selection(monkeypatch):
    _, with_lookup, _ = _select("EPSG:6319", "EPSG:9754", SEATTLE)
    monkeypatch.setattr(T, "_validate", lambda *a, **k: (False, "off"))
    _, without, _ = _select("EPSG:6319", "EPSG:9754", SEATTLE)
    assert with_lookup["chosen"] == without["chosen"]


# ---------------------------------------------------------------------------
# what a route shape must hold to be a checked one (stub routes, no grid)
# ---------------------------------------------------------------------------

def _chosen(pipeline, grids=(), accuracy=0.02):
    return {"pipeline": pipeline, "accuracy_m": accuracy, "name": "stub",
            "grids": [{"name": g} for g in grids]}


def _validate(src, dst, chosen):
    return T._validate(pyproj.CRS(src), pyproj.CRS(dst), chosen, SEATTLE)


HELMERT = "+proj=pipeline +step +proj=cart +step +proj=helmert +x=1 +step +inv +proj=cart"
VGRID = "+proj=pipeline +step +proj=vgridshift +grids={} +multiplier=1"


@pytest.mark.parametrize("src, dst, chosen, word", [
    # a frame change that applies the height grid and no Helmert
    ("EPSG:7912", "EPSG:6318+5703", _chosen(VGRID.format(G18), [G18]), "without a Helmert"),
    # a superseded geoid model named by the caller
    ("EPSG:6318+5703", "EPSG:6319",
     _chosen(VGRID.format("us_noaa_g2012bu0.tif"), ["us_noaa_g2012bu0.tif"]), "not a checked"),
    # NAVD88 to the ellipsoid with no height grid step
    ("EPSG:6318+5703", "EPSG:6319", _chosen("+proj=noop"), "0 height grid"),
    # another region's or another model's grid
    ("EPSG:6318+5703", "EPSG:6319", _chosen(VGRID.format("x.tif"), ["x.tif"]), "not a checked"),
    # a frame change with no Helmert
    ("EPSG:6319", "EPSG:7912", _chosen("+proj=noop"), "without a Helmert"),
    # a frame change through a grid
    ("EPSG:6319", "EPSG:7912",
     _chosen("+proj=pipeline +step +proj=gridshift +grids=y.tif", ["y.tif"]), "gridshift"),
    # a deformation model
    ("EPSG:6319", "EPSG:7912", _chosen(HELMERT + " +step +proj=deformation +grids=z.tif"),
     "deformation"),
    # no stated accuracy
    ("EPSG:6319", "EPSG:7912", _chosen(HELMERT, accuracy=None), "no accuracy"),
    # the ensemble across a frame change
    ("EPSG:4979", "EPSG:7912", _chosen(HELMERT), "ensemble"),
    # a Helmert inside one frame
    ("EPSG:6318+5703", "EPSG:6319", _chosen(HELMERT + " +step +proj=vgridshift +grids=" + G18,
                                           [G18]), "does not change"),
    # a frame outside the lookup
    ("EPSG:4937", "EPSG:7912", _chosen(HELMERT), "not in the lookup"),
    # WGS 84 realizations that no registered operation ties to an ITRF of the lookup
    ("EPSG:7815", "EPSG:7912", _chosen(HELMERT), "not in the lookup"),      # Transit
    ("EPSG:7660", "EPSG:7912", _chosen(HELMERT), "not in the lookup"),      # G1150
    # a frame change with no Helmert between two ITRFs, and between two WGS 84 realizations
    ("EPSG:7911", "EPSG:7912", _chosen("+proj=noop"), "without a Helmert"),
    ("EPSG:7663", "EPSG:9754", _chosen("+proj=noop"), "without a Helmert"),
    # a projection alone still needs a stated accuracy when a height grid is applied
    ("EPSG:6318+5703", "EPSG:6319", _chosen(VGRID.format(G18), [G18], accuracy=None),
     "no accuracy"),
    # a vertical datum outside the lookup
    ("EPSG:6318+5702", "EPSG:6319", _chosen(VGRID.format(G18), [G18]), "not in the lookup"),
])
def test_shape_outside_the_lookup(src, dst, chosen, word):
    ok, note = _validate(src, dst, chosen)
    assert ok is False and word in note


LEGACY = ("+proj=pipeline" + "".join(f" +step +proj=gridshift +no_z_transform +grids={g}"
                                    for g in NADCON)
          + f" +step +proj=vgridshift +grids={G18} +multiplier=1")


def test_legacy_shape_is_checked():
    assert _validate("EPSG:5498", "EPSG:6319", _chosen(LEGACY, [G18, *NADCON]))[0] is True


@pytest.mark.parametrize("chosen, word", [
    (_chosen(LEGACY, [G18, *NADCON], accuracy=None), "no accuracy"),
    # one grid of the chain replaced by a NAD27 grid
    (_chosen(LEGACY.replace(NADCON[0], "us_noaa_nadcon5_nad27_nad83_1986_conus.tif"),
             [G18, "us_noaa_nadcon5_nad27_nad83_1986_conus.tif", *NADCON[1:]]), "four-grid"),
    # one step of the four
    (_chosen(f"+proj=pipeline +step +proj=gridshift +no_z_transform +grids={NADCON[0]}"
             f" +step +proj=vgridshift +grids={G18} +multiplier=1", [G18, NADCON[0]]),
     "four-grid"),
    # another height grid
    (_chosen(LEGACY.replace(G18, "us_noaa_g2012bu0.tif"), ["us_noaa_g2012bu0.tif", *NADCON]),
     "not GEOID18"),
])
def test_legacy_shape_outside_the_lookup(chosen, word):
    ok, note = T._validate(pyproj.CRS("EPSG:5498"), pyproj.CRS("EPSG:6319"), chosen, SEATTLE)
    assert ok is False and word in note


def test_navd88_on_another_frame_is_named():
    ok, note = T._validate(T.height_crs("EPSG:7912", "EPSG:5703"), pyproj.CRS("EPSG:7912"),
                           _chosen(VGRID.format(G18), [G18]), SEATTLE)
    assert ok is False and "not the frame of its height grid" in note


def test_registered_null_between_wgs84_realization_and_itrf_is_checked():
    assert _validate("EPSG:9754", "EPSG:7912", _chosen("+proj=noop", accuracy=0.01))[0] is True


# ---------------------------------------------------------------------------
# numbers behind the combined routes: each is rebuilt from single steps
# ---------------------------------------------------------------------------

def _points():
    rng = np.random.default_rng(1)
    return rng.uniform(-122.9, -122.1, 50), rng.uniform(47.1, 47.9, 50), rng.uniform(0, 3000, 50)


def _raw_geoid(name, lon, lat):
    """Geoid height read straight from the grid file by a one-step pipeline."""
    t = pyproj.Transformer.from_pipeline(
        "+proj=pipeline +step +proj=unitconvert +xy_in=deg +xy_out=rad "
        f'+step +proj=vgridshift +grids="{grid_path(name)}" +multiplier=1 '
        "+step +proj=unitconvert +xy_in=rad +xy_out=deg")
    return np.asarray(t.transform(lon, lat, np.zeros_like(lon))[2])


@pytest.mark.parametrize("src, dst, grid, lon0, lat0", [
    pytest.param("EPSG:6318+5703", "EPSG:6319", G18, -122.5, 47.5, marks=needs_grids(G18)),
    pytest.param("EPSG:6318+5703", "EPSG:6319", G12A, -149.5, 61.5, marks=needs_grids(G12A)),
    pytest.param("EPSG:4326+3855", "EPSG:4979", E08, -122.5, 47.5, marks=needs_grids(E08)),
    pytest.param("EPSG:9755+3855", "EPSG:9754", E08, -122.5, 47.5, marks=needs_grids(E08)),
    pytest.param("EPSG:4326+5773", "EPSG:4979", E96, -122.5, 47.5, marks=needs_grids(E96)),
])
def test_height_to_ellipsoid_equals_a_direct_grid_read(src, dst, grid, lon0, lat0):
    rng = np.random.default_rng(2)
    lon, lat = lon0 + rng.uniform(-0.4, 0.4, 50), lat0 + rng.uniform(-0.4, 0.4, 50)
    hh = rng.uniform(0, 3000, 50)
    with g2139_heights() if src == "EPSG:9755+3855" else contextlib.nullcontext():
        (x, y, z), rec = T.transform_xyz(lon, lat, hh, src_crs=src, dst_crs=dst, fetch="never")
    assert rec["validated"] is True
    n = _raw_geoid(grid, lon, lat)
    assert np.abs(z - (hh + n)).max() < 1e-3
    assert np.abs(n).min() > 1.0                    # the grid was read, not zeros
    assert np.abs(x - lon).max() < 1e-9 and np.abs(y - lat).max() < 1e-9


@needs_grids(G18)
def test_navd88_to_itrf2014_equals_grid_then_frame_shift():
    lon, lat, hh = _points()
    (x, y, z), rec = T.transform_xyz(lon, lat, hh, src_crs="EPSG:6318+5703", dst_crs="EPSG:7912",
                                     coord_epoch=EPOCH, fetch="never")
    assert rec["validated"] is True
    h_nad = hh + _raw_geoid(G18, lon, lat)
    frame = pyproj.Transformer.from_crs("EPSG:6319", "EPSG:7912", always_xy=True)
    x2, y2, z2, _ = frame.transform(lon, lat, h_nad, np.full_like(lon, EPOCH))
    assert np.abs(z - z2).max() < 1e-3
    assert np.abs(x - x2).max() < 1e-8 and np.abs(y - y2).max() < 1e-8
    assert 0.2 < np.abs(z - h_nad).max() < 1.5      # the frame's height change is kept


@needs_grids(G18, E08)
def test_navd88_to_egm2008_on_g2139_equals_three_single_steps():
    lon, lat, hh = _points()
    with g2139_heights():
        (x, y, z), rec = T.transform_xyz(lon, lat, hh, src_crs="EPSG:6318+5703", fetch="never",
                                         dst_crs="EPSG:9755+3855", coord_epoch=EPOCH)
    assert rec["validated"] is True
    h_nad = hh + _raw_geoid(G18, lon, lat)
    frame = pyproj.Transformer.from_crs("EPSG:6319", "EPSG:9754", always_xy=True)
    x2, y2, h_wgs, _ = frame.transform(lon, lat, h_nad, np.full_like(lon, EPOCH))
    z2 = h_wgs - _raw_geoid(E08, np.asarray(x2), np.asarray(y2))
    assert np.abs(z - z2).max() < 2e-3
    assert np.abs(x - x2).max() < 1e-8 and np.abs(y - y2).max() < 1e-8


@needs_grids(G18, *NADCON)
def test_nad83_1986_navd88_to_nad83_2011_height_is_geoid18_alone():
    lon, lat, hh = _points()
    (x, y, z), rec = T.transform_xyz(lon, lat, hh, src_crs="EPSG:5498", dst_crs="EPSG:6319",
                                     fetch="never")
    assert rec["validated"] is True
    # the NADCON5 chain moves longitude and latitude only: the height is GEOID18 at the
    # moved position
    assert np.abs(z - (hh + _raw_geoid(G18, np.asarray(x), np.asarray(y)))).max() < 1e-3
    (xb, yb, zb), back = T.transform_xyz(x, y, z, src_crs="EPSG:6319", dst_crs="EPSG:5498",
                                         fetch="never")
    assert back["validated"] is True
    assert np.abs(zb - hh).max() < 1e-3
    assert np.abs(xb - lon).max() < 1e-7 and np.abs(yb - lat).max() < 1e-7
