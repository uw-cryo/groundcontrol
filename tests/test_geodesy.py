"""groundcontrol.geodesy — the general-purpose subset consolidated from
lidar_tools/geodesy.py (docs/consolidation_geodesy.md)."""

import shutil
import sys
from pathlib import Path

import pytest
from pyproj import CRS

from groundcontrol.crs import is_dynamic_frame
from groundcontrol.geodesy import (
    OUTPUT_DATUM_BUILDERS,
    build_utm_g2139_3d,
    build_utm_itrf2020_3d,
    build_utm_nad83_2011_3d,
    build_utm_target,
    epoch_pinned_pipeline,
    geographic_base_epsg,
    geoid_grid_hint,
    library_versions,
    navd88_offset,
    preflight_vertical_transform,
    utm_zone_label,
    write_crs_file,
)

_HAS_PROJINFO = (Path(sys.executable).parent / "projinfo").exists() or \
    shutil.which("projinfo") is not None


# ---------------------------------------------------------------------------
# zone labels + UTM builders
# ---------------------------------------------------------------------------

def test_utm_zone_label():
    assert utm_zone_label(32610) == "10N"
    assert utm_zone_label(32719) == "19S"
    with pytest.raises(ValueError, match="not a WGS84 UTM"):
        utm_zone_label(4326)


def test_utm_builders_are_3d_on_the_right_datum():
    crs = build_utm_nad83_2011_3d(32610)
    assert len(crs.axis_info) == 3
    assert "NAD83(2011)" in crs.name and "10N" in crs.name
    assert not is_dynamic_frame(crs)  # static realization
    crs = build_utm_itrf2020_3d(32611)
    assert is_dynamic_frame(crs)  # dynamic — needs an epoch stamp
    assert "ITRF2020" in crs.name


def test_southern_hemisphere_false_northing():
    """The regression the programmatic builder fixed: a text-substituted WKT
    template silently kept false northing 0 for southern zones."""
    crs = build_utm_g2139_3d(32719)
    params = {p.name: p.value for p in crs.coordinate_operation.params}
    assert params["False northing"] == 10000000.0


def test_build_utm_target_names_and_errors():
    crs, fn = build_utm_target(32610, output_datum="nad83_2011")
    assert fn == "UTM_10N_NAD83_2011_3D.wkt"
    assert "NAD83(2011)" in crs.name
    with pytest.raises(ValueError, match="Unknown output_datum"):
        build_utm_target(32610, output_datum="nad27")
    assert set(OUTPUT_DATUM_BUILDERS) == {
        "wgs84_g2139", "nad83_2011", "wgs84_g1674",
        "itrf2020", "itrf2008", "itrf2014"}


# ---------------------------------------------------------------------------
# base-datum extraction + geoid hints
# ---------------------------------------------------------------------------

def test_geographic_base_epsg():
    assert geographic_base_epsg(26910) == 4269   # NAD83 / UTM 10N
    assert geographic_base_epsg(6339) == 6318    # NAD83(2011) / UTM 10N
    assert geographic_base_epsg("6318") == 6318  # numeric string passthrough
    with pytest.raises(ValueError, match="not a supported NAD83-family"):
        geographic_base_epsg(32610)  # WGS84 UTM


def test_geoid_grid_hint():
    assert geoid_grid_hint("GEOID12B") == "g2012b"
    assert geoid_grid_hint("geoid 18") == "g2018"  # case/space normalized
    assert geoid_grid_hint(None) is None
    assert geoid_grid_hint("EGM2008") is None


# ---------------------------------------------------------------------------
# preflight (offline-safe cases; grid-download path needs network)
# ---------------------------------------------------------------------------

def test_preflight_projection_only_returns_provenance():
    rec = preflight_vertical_transform("EPSG:4326", "EPSG:32610", download=False)
    assert rec["source_crs"] == "WGS 84"
    assert rec["grids"] == []
    assert "proj_pipeline" in rec and "accuracy_m" in rec


def test_preflight_area_of_use_containment_rejects_out_of_area():
    # NAD83->WGS84 Helmert ops are regional (North America); an AOI reaching
    # Europe intersects the area of use but is not contained by it
    with pytest.raises(RuntimeError, match="does not contain the AOI"):
        preflight_vertical_transform(
            "EPSG:4269", "EPSG:4326", download=False,
            aoi_bounds=(-130.0, 20.0, 10.0, 60.0))
    # positive control: a contained AOI selects a region-appropriate op
    rec = preflight_vertical_transform(
        "EPSG:4269", "EPSG:4326", download=False,
        aoi_bounds=(-115.5, 35.9, -114.9, 36.4))
    assert rec["area_of_use"] is not None


def test_preflight_prefer_grids_fails_loud_when_absent():
    with pytest.raises(RuntimeError, match="matching 'g2018'"):
        preflight_vertical_transform(
            "EPSG:4326", "EPSG:32610", download=False, prefer_grids="g2018")


@pytest.mark.network
def test_preflight_geoid_route_lists_grids():
    rec = preflight_vertical_transform(
        "EPSG:6318+5703", "EPSG:6319",
        aoi_bounds=(-115.5, 35.9, -114.9, 36.4))
    assert any("g2018" in g for g in rec["grids"])


@pytest.mark.network
def test_navd88_offset_conus_magnitude():
    n = navd88_offset(-115.1, 36.1)
    assert -40.0 < n < -15.0  # geoid undulation, CONUS


# ---------------------------------------------------------------------------
# epoch-pinned pipeline (needs the projinfo CLI from a PROJ build)
# ---------------------------------------------------------------------------

@pytest.mark.skipif(not _HAS_PROJINFO, reason="projinfo CLI not on PATH")
def test_epoch_pinned_pipeline_bakes_epoch_and_helmert():
    # --t_epoch applies to the (dynamic) TARGET frame: static NAD83(2011) 3D
    # source -> dynamic ITRF2014 3D target at epoch 2020.0
    pipe = epoch_pinned_pipeline(
        "EPSG:6319", "EPSG:7912", 2020.0,
        require_substrings=["+proj=helmert"])
    assert pipe.startswith("+proj=pipeline")
    assert "+proj=set +v_4=2020" in pipe


@pytest.mark.skipif(not _HAS_PROJINFO, reason="projinfo CLI not on PATH")
def test_epoch_pinned_pipeline_high_precision_epoch():
    """The epoch check compares numerically — a ':g'-formatted substring
    spuriously rejected epochs with >6 significant figures (review fix)."""
    pipe = epoch_pinned_pipeline("EPSG:6319", "EPSG:7912", 2020.15625)
    assert "+v_4=2020.15625" in pipe


@pytest.mark.skipif(not _HAS_PROJINFO, reason="projinfo CLI not on PATH")
def test_epoch_pinned_pipeline_missing_required_substring_raises():
    with pytest.raises(RuntimeError, match="lacks required component"):
        epoch_pinned_pipeline(
            "EPSG:6319", "EPSG:7912", 2020.0,
            require_substrings=["vgridshift"])  # no geoid in this route


# ---------------------------------------------------------------------------
# provenance utilities
# ---------------------------------------------------------------------------

def test_write_crs_file_roundtrip(tmp_path):
    out = write_crs_file(CRS.from_epsg(6318), tmp_path / "crs.wkt")
    text = Path(out).read_text()
    assert text.startswith("GEOGCRS")
    assert "NAD83(2011)" in text
    assert CRS.from_wkt(text).to_epsg() == 6318


def test_library_versions_gdal_free():
    v = library_versions()
    assert {"proj", "pyproj", "proj_data_dir"} <= set(v)
    # gdal key is optional — only when the env happens to have the bindings


def test_navd88_offset_fail_loud_without_grid(monkeypatch):
    """A missing geoid grid must raise, never return N = 0 (audit, MEDIUM)."""
    import pyproj.exceptions
    from groundcontrol import geodesy as _g

    captured = {}

    class _FakeT:
        def transform(self, *a, **k):
            raise pyproj.exceptions.ProjError("no geoid grid")

    def fake_from_crs(*a, **k):
        captured.update(k)
        return _FakeT()

    monkeypatch.setattr(_g.Transformer, "from_crs", staticmethod(fake_from_crs))
    with pytest.raises((RuntimeError, pyproj.exceptions.ProjError)):
        _g.navd88_offset(-115.1, 36.1)
    assert captured.get("allow_ballpark") is False


# ---------------------------------------------------------------------------
# --vdatum reachability: a vertical CRS is refused where PROJ cannot relate
# it to ellipsoidal heights over the product (needs proj.db only: an
# operation whose grids are downloadable counts)
# ---------------------------------------------------------------------------

def _utm_on(base_epsg, base_name, utm_epsg, vertical):
    from pyproj.crs import CompoundCRS

    from groundcontrol.geodesy import build_utm_realization_3d
    h = build_utm_realization_3d(utm_epsg, base_epsg, base_name).to_2d()
    return CompoundCRS(name="t", components=[h, CRS.from_epsg(vertical)])


def test_check_vertical_reachable_passes_navd88_in_conus_and_alaska():
    from groundcontrol.geodesy import check_vertical_reachable
    check_vertical_reachable(_utm_on(6318, "NAD83(2011)", 32611, 5703),
                             (-115.2, 36.05, -115.1, 36.15))      # Las Vegas
    check_vertical_reachable(_utm_on(6318, "NAD83(2011)", 32606, 5703),
                             (-149.95, 61.17, -149.85, 61.27))    # Anchorage


def test_check_vertical_reachable_names_the_local_datum():
    from groundcontrol.geodesy import check_vertical_reachable
    with pytest.raises(ValueError, match=r"EPSG:6641 \(PRVD02 height\)"):
        check_vertical_reachable(_utm_on(6318, "NAD83(2011)", 32619, 5703),
                                 (-66.15, 18.37, -66.05, 18.47),  # San Juan
                                 label="--vdatum 3dep (EPSG:5703)")
    with pytest.raises(ValueError, match=r"EPSG:6644 \(GUVD04 height\)"):
        check_vertical_reachable(_utm_on(6325, "NAD83(MA11)", 32655, 5703),
                                 (144.74, 13.42, 144.84, 13.52))  # Guam
    # and the local datum itself passes
    check_vertical_reachable(_utm_on(6318, "NAD83(2011)", 32619, 6641),
                             (-66.15, 18.37, -66.05, 18.47))


def test_check_vertical_reachable_hawaii_has_no_regional_datum():
    from groundcontrol.geodesy import check_vertical_reachable, local_vertical_crs
    aoi = (-155.14, 19.67, -155.04, 19.77)                        # Hilo
    with pytest.raises(ValueError, match="no regional vertical CRS.*--target-crs"):
        check_vertical_reachable(_utm_on(6322, "NAD83(PA11)", 32605, 5703), aoi)
    # global geoid models (EGM96, EGM2008) are not offered as local datums,
    # but they are usable targets
    assert local_vertical_crs("EPSG:6322", aoi) == []
    check_vertical_reachable(_utm_on(6322, "NAD83(PA11)", 32605, 3855), aoi)


def test_check_vertical_reachable_ignores_ellipsoidal_targets():
    from groundcontrol.geodesy import build_utm_realization_3d, check_vertical_reachable
    check_vertical_reachable(build_utm_realization_3d(32605, 6322, "NAD83(PA11)"),
                             (-155.14, 19.67, -155.04, 19.77))
