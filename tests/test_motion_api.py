"""Refusal reason codes, a reference surface with no epoch, the merge of records from
chunked calls, and the public tier sets and marks."""
import numpy as np
import pyproj
import pytest

from _motion_helpers import FAR, ITRF2014, NAD83, Plate, _points, _stations
from _grids import G18, needs_grids
from groundcontrol import motion as M
from groundcontrol import motion_state as S
from groundcontrol import transform as T

# station velocities come with a check of the step catalog: a synthetic one, not a download
pytestmark = pytest.mark.usefixtures("step_catalog")


def _reason(**kw):
    lon, lat, h = _points()
    base = dict(src_crs=ITRF2014, dst_crs=NAD83, coord_epoch=2022.0, target_epoch=2010.0)
    with pytest.raises(M.MotionUnavailable) as exc:
        M.to_frame_at_epoch(lon, lat, h, **{**base, **kw})
    assert exc.value.reason in M.REFUSAL_REASONS
    return exc.value.reason


def test_each_refusal_names_its_reason(tmp_path, monkeypatch):
    monkeypatch.setattr(M, "_cache_path", lambda name: tmp_path / name)
    assert _reason(network=False) == "station_table_missing"
    st = _stations()
    st.attrs.pop("frame")
    assert _reason(stations=st) == "station_frame"
    assert _reason(stations=_stations(), station_frame="NA") == "station_frame"
    assert _reason(stations=_stations(frame="IGS20"), station_frame="IGS14") == "station_frame"
    assert _reason(stations=_stations(), src_crs=NAD83, dst_crs="EPSG:6322") \
        == "frame_not_supported"
    # the other three reasons are asserted beside their messages in test_motion.py
    with pytest.raises(ValueError):
        M.MotionUnavailable("x", {}, "not a reason")
    assert M.MotionUnavailable("x").reason is None


def test_a_reference_with_no_epoch_converts_each_row_at_its_own_epoch():
    lon, lat, h = _points()
    ce = np.linspace(2019.0, 2023.0, lon.size)
    (x, y, z), rec = M.to_reference(lon, lat, h, src_crs=ITRF2014, dst_crs=NAD83,
                                    coord_epoch=ce, target_epoch=None, stations=_stations())
    tr = pyproj.Transformer.from_crs(ITRF2014, NAD83, always_xy=True)
    want = tr.transform(lon, lat, h, ce)[:3]
    for got, w in zip((x, y, z), want):
        assert np.allclose(got, w, rtol=0, atol=1e-9)
    assert rec["target_epoch"] is None and rec["epoch_basis"] == "unknown"
    assert rec["tiers"] == {"rigid": lon.size} and rec["observed"] is None
    assert S.STATE["epoch_unknown"] in rec["state"]
    assert S.STATE["not_removed"] in rec["state"]
    assert not any(line.startswith("MOTION OK") or line.startswith("LIDAR EPOCH ASSUMED")
                   for line in rec["state"])
    (_, _, _), auto = M.to_reference(lon, lat, h, src_crs=ITRF2014, dst_crs=NAD83,
                                     coord_epoch=ce, target_epoch=2010.0, stations=_stations())
    assert S.STATE["epoch_unknown"] not in auto["state"]


def test_no_epoch_is_refused_where_it_cannot_mean_anything():
    lon, lat, h = _points()
    kw = dict(src_crs=ITRF2014, dst_crs=NAD83, coord_epoch=2022.0, stations=_stations())
    with pytest.raises(ValueError, match="observed"):
        M.to_reference(lon, lat, h, target_epoch=None, motion="observed", **kw)
    for basis in ("declared", "assumed"):
        with pytest.raises(ValueError, match="needs a target_epoch"):
            M.to_reference(lon, lat, h, target_epoch=None, epoch_basis=basis, **kw)
    with pytest.raises(ValueError, match="target_epoch=None"):
        M.to_reference(lon, lat, h, target_epoch=2010.0, epoch_basis="unknown", **kw)
    with pytest.raises(ValueError, match="finite"):
        M.to_reference(lon, lat, h, target_epoch=float("nan"), **kw)
    with pytest.raises(ValueError):
        S.motion_record("observed", target_epoch=2010.0, lidar_epoch_basis="unknown")
    with pytest.raises(ValueError):
        S.motion_record("rigid", reference_epoch=2010.0, lidar_epoch_basis="unknown")


def _call(sl, lon, lat, h, ce, **kw):
    return M.to_reference(lon[sl], lat[sl], h[sl], src_crs=ITRF2014, dst_crs=NAD83,
                          coord_epoch=ce[sl], target_epoch=2010.0, stations=_stations(grad=0.02),
                          plate_model=Plate(), **kw)[1]


def test_merged_chunks_equal_one_call():
    lon, lat, h = (np.concatenate([a, b]) for a, b in zip(_points(40), FAR))
    rng = np.random.default_rng(3)
    order = rng.permutation(lon.size)
    lon, lat, h = lon[order], lat[order], h[order]
    ce = rng.uniform(2015.0, 2023.0, lon.size)
    ce[5] = np.nan
    kw = dict(spread_threshold_mm_yr=0.5)
    whole = _call(slice(None), lon, lat, h, ce, **kw)
    parts = [_call(sl, lon, lat, h, ce, **kw)
             for sl in (slice(0, 11), slice(11, 30), slice(30, None))]
    merged = M.merge_records(parts)
    assert merged["n_records"] == 3
    for key in ("n_points", "n_out", "tiers", "state", "validated", "target_epoch", "motion",
                "epoch_basis", "source_crs", "target_crs"):
        assert merged[key] == whole[key], key
    assert len(merged["groups"]) == len(whole["groups"]) >= 2
    for (a, na), (b, nb) in zip(sorted(merged["groups"], key=lambda g: g[0]["route"]),
                                sorted(whole["groups"], key=lambda g: g[0]["route"])):
        assert na == nb
        assert a["velocity_flags"] == b["velocity_flags"]
        assert a["observation_epoch_range"] == pytest.approx(b["observation_epoch_range"])
    up, ref = merged["station_up_mm_per_yr"], whole["observed"]["station_up_mm_per_yr"]
    assert up["median"] is None
    for key in ("min", "max", "max_abs"):
        assert up[key] == pytest.approx(ref[key])
    assert merged["stations_sha256"] == [whole["observed"]["stations"]["sha256"]]
    assert "row_tier" not in merged


def test_merge_refuses_chunks_of_different_conversions_and_keeps_unknown_steps():
    lon, lat, h = _points(12)
    ce = np.full(lon.size, 2022.0)
    a = _call(slice(0, 6), lon, lat, h, ce)
    b = _call(slice(6, None), lon, lat, h, ce)
    other = M.to_reference(lon, lat, h, src_crs=ITRF2014, dst_crs=NAD83, coord_epoch=ce,
                           target_epoch=2011.0, stations=_stations())[1]
    with pytest.raises(ValueError, match="target_epoch"):
        M.merge_records([a, other])
    with pytest.raises(ValueError, match="no records"):
        M.merge_records([])
    one = M.merge_records([a])
    assert one["n_points"] == 6 and one["state"] == a["state"]
    for rec, steps in ((a, 2), (b, 5)):
        for g, _ in rec["groups"]:
            g["step_events"] = steps
    assert M.merge_records([a, b])["groups"][0][0]["step_events"] == 5
    # chunks with and without events stay apart, each line with its own row count
    for g, _ in a["groups"]:
        g["step_events"] = 0
    assert f"{S.STATE['steps']} for 6 of 12 points" in M.merge_records([a, b])["state"]
    for g, _ in a["groups"]:
        g["step_events"] = 2
    # a chunk that could not check steps stays its own group, with its own row count
    b["groups"][0][0]["step_events"] = "unknown"
    merged = M.merge_records([a, b])
    assert sorted(str(g["step_events"]) for g, _ in merged["groups"]) == ["2", "unknown"]
    assert f"{S.STATE['steps_unknown']} for 6 of 12 points" in merged["state"]
    assert f"{S.STATE['steps']} for 6 of 12 points" in merged["state"]
    assert merged["state"] == S.summarize_motion_states(a["groups"] + b["groups"])
    with pytest.raises(ValueError):
        S.motion_record("rigid", target_epoch=2010.0, lidar_epoch_basis="unknown")


def test_merge_does_not_change_its_inputs_and_can_be_merged_again():
    import copy
    lon, lat, h = (np.concatenate([a, b]) for a, b in zip(_points(20), FAR))
    ce = np.linspace(2016.0, 2023.0, lon.size)
    cuts = (slice(0, 7), slice(7, 15), slice(15, 20), slice(20, None))   # the last: far rows only
    parts = [_call(sl, lon, lat, h, ce) for sl in cuts]
    other = M.to_reference(lon[:5], lat[:5], h[:5], src_crs=ITRF2014, dst_crs=NAD83,
                           coord_epoch=ce[:5], target_epoch=2010.0, plate_model=Plate(),
                           stations=_stations(v=(-0.03, 0.014, -0.012), grad=0.02))[1]
    parts.append(other)
    before = copy.deepcopy([{k: v for k, v in p.items() if k != "row_tier"} for p in parts])
    flat = M.merge_records(parts)
    nested = M.merge_records([M.merge_records(parts[:2]), M.merge_records(parts[2:4]), parts[4]])
    after = [{k: v for k, v in p.items() if k != "row_tier"} for p in parts]
    assert repr(after) == repr(before)
    assert flat["n_records"] == nested["n_records"] == 5
    assert len(flat["stations_sha256"]) == 2
    for key in ("n_points", "n_out", "tiers", "state", "validated", "stations_sha256",
                "station_up_mm_per_yr"):
        assert nested[key] == flat[key], key
    assert sorted(n for _, n in nested["groups"]) == sorted(n for _, n in flat["groups"])
    # every line holds for the rows it held for in the chunks
    assert flat["state"] == S.summarize_motion_states([g for p in parts for g in p["groups"]])
    assert flat["station_up_mm_per_yr"]["min"] == pytest.approx(
        min(p["observed"]["station_up_mm_per_yr"]["min"] for p in parts
            if p["observed"]["station_up_mm_per_yr"]))


def test_a_record_with_no_reference_epoch_merges():
    lon, lat, h = _points(10)
    ce = np.linspace(2018.0, 2023.0, lon.size)
    kw = dict(src_crs=ITRF2014, dst_crs=NAD83, target_epoch=None)
    whole = M.to_reference(lon, lat, h, coord_epoch=ce, **kw)[1]
    parts = [M.to_reference(lon[sl], lat[sl], h[sl], coord_epoch=ce[sl], **kw)[1]
             for sl in (slice(0, 4), slice(4, None))]
    merged = M.merge_records(parts)
    for key in ("n_points", "n_out", "tiers", "state", "target_epoch", "epoch_basis"):
        assert merged[key] == whole[key], key
    assert merged["station_up_mm_per_yr"] is None and merged["stations_sha256"] == []


def test_tier_sets_cover_the_codes_a_velocity_moves():
    assert M.TIERS_MOVED < M.TIERS_AT_TARGET_EPOCH <= set(M.TIER_CODES)
    assert M.TIERS_AT_TARGET_EPOCH - M.TIERS_MOVED == {"no_move_needed"}
    lon, lat, h = (np.concatenate([a, b]) for a, b in zip(_points(), FAR))
    ce = np.where(np.arange(lon.size) % 2 == 0, 2022.0, 2010.0)
    (x, y, z), rec = M.to_reference(lon, lat, h, src_crs=ITRF2014, dst_crs=NAD83, coord_epoch=ce,
                                    target_epoch=2010.0, stations=_stations())
    names = {v: k for k, v in rec["tier_codes"].items()}
    tier = np.array([names[int(c)] for c in rec["row_tier"]])
    moved = np.isin(tier, sorted(M.TIERS_MOVED))
    # truth from the inputs: a row is moved by a velocity only if its epoch is not the target
    assert moved.any() and (ce[moved] != 2010.0).all()
    assert (tier[(ce == 2010.0) & np.isfinite(x)] == "no_move_needed").all()
    assert set(tier[~np.isin(tier, sorted(M.TIERS_AT_TARGET_EPOCH))]) <= {"rigid", "not_converted"}


def test_moved_marks_reads_what_the_table_functions_write():
    gpd = pytest.importorskip("geopandas")
    from groundcontrol import crs as C
    lon, lat, h = _points()
    gdf = gpd.GeoDataFrame({"h": h, "transform_id": "src"},
                           geometry=gpd.points_from_xy(lon, lat), crs="EPSG:7912")
    assert M.moved_marks(gdf) == [] and M.moved_marks(gdf.drop(columns="transform_id")) == []
    out = C.transform_points(gdf, "EPSG:6319", 2010.0, height_col="h", source_crs="EPSG:7912")
    assert M.moved_marks(out) == [{"by": "transform_points",
                                   "mark": "transform_id 'transform_points:'",
                                   "n_rows": len(gdf)}]
    tags = gdf.copy()
    tags["transform_id"] = ["src+prop:noop", "src+prop:noop[step]", "src+prop:per_point->2010",
                            None, "a+prop:plate[ITRF2020]->2010+b"][:len(tags)] + \
        ["src"] * max(0, len(tags) - 5)
    want = int(sum("->" in str(t) for t in tags["transform_id"]))
    assert want >= 1
    assert M.moved_marks(tags) == [{"by": "propagate_epoch", "mark": "transform_id 'prop:' tag",
                                    "n_rows": want}]
    tags.attrs["epoch_propagation"] = {"n_propagated": 0}
    assert M.moved_marks(tags)[0] == {"by": "propagate_epoch",
                                      "mark": "attrs['epoch_propagation']", "n_rows": None}


def test_moved_marks_reads_the_column_that_survives_a_concatenation():
    gpd = pytest.importorskip("geopandas")
    import pandas as pd
    from groundcontrol import crs as C
    lon, lat, h = _points()
    gdf = gpd.GeoDataFrame({"height": h, "coord_epoch": 2022.0, "vel_e": -0.02, "vel_n": 0.01,
                            "vel_u": 0.0}, geometry=gpd.points_from_xy(lon, lat),
                           crs="EPSG:7912")
    moved = C.propagate_epoch(gdf, 2010.0, source_crs="EPSG:7912", step_epochs=None)
    assert float(abs(moved.geometry.x - gdf.geometry.x).max()) > 1e-7      # it did move
    fresh = gdf.assign(epoch_residual_m=np.nan)             # the schema's empty column
    assert M.moved_marks(fresh) == []
    joined = pd.concat([moved, fresh], ignore_index=True)   # with another table: attrs are dropped
    assert "epoch_propagation" not in joined.attrs and "transform_id" not in joined.columns
    assert M.moved_marks(joined) == [{"by": "propagate_epoch", "mark": "epoch_residual_m of 0.0",
                                      "n_rows": len(gdf)}]


def test_dynamic_frame_read_back_from_a_file_takes_the_station_route():
    # Esri WKT drops the DYNAMIC flag of ITRF2014; the frame is still dynamic
    lon, lat, h = _points()
    kw = dict(dst_crs=NAD83, coord_epoch=2022.0, target_epoch=2010.0, stations=_stations())
    built, rec0 = M.to_reference(lon, lat, h, src_crs=ITRF2014, **kw)
    back = pyproj.CRS.from_wkt(pyproj.CRS(ITRF2014).to_wkt("WKT1_ESRI"))
    assert "frame_reference_epoch" not in back.datum.to_json_dict() and T._is_dynamic(back)
    got, rec = M.to_reference(lon, lat, h, src_crs=back, **kw)
    assert rec["tiers"] == rec0["tiers"] == {"stations": len(lon)}
    assert all(np.array_equal(a, b) for a, b in zip(got, built))


@pytest.mark.parametrize("code", [2157, 6367])
def test_static_datum_named_after_a_frame_is_static(code):
    # ETRS89-IRE [ETRF2000] and Mexico ITRF2008 are static; promoted to 3D the CRS loses its id
    crs = pyproj.CRS.from_epsg(code).to_3d()
    assert not T._is_dynamic(crs) and not T._is_dynamic(pyproj.CRS.from_epsg(code))
    geog = crs.geodetic_crs.to_3d()
    lon, lat = (-8.0, 53.0) if code == 2157 else (-99.0, 19.5)
    x, y = pyproj.Transformer.from_crs(geog, crs, always_xy=True).transform(lon, lat)
    (a, b, c), rec = T.transform_xyz([x], [y], [10.0], src_crs=crs, dst_crs=geog)   # no epoch
    assert abs(a[0] - lon) < 1e-9 and abs(b[0] - lat) < 1e-9 and abs(c[0] - 10.0) < 1e-6


def test_merge_refuses_two_crs_that_share_a_name():
    from pyproj import CRS
    lon, lat, h = _points(4)
    utm = CRS("EPSG:6339").to_3d()
    wkt = utm.to_wkt()
    assert wkt.count('"False easting",500000') == 1
    moved = CRS.from_wkt(wkt.replace('"False easting",500000', '"False easting",600000'))
    assert moved.name == utm.name

    def rec(src=ITRF2014, dst=utm):
        return M.to_reference(lon, lat, h, src_crs=src, dst_crs=dst, coord_epoch=2022.0,
                              target_epoch=2010.0, stations=_stations())[1]

    a, b = rec(), rec(dst=moved)
    assert a["target_crs"] == b["target_crs"]
    with pytest.raises(ValueError, match="target_crs.*different definitions"):
        M.merge_records([a, b])
    merged = M.merge_records([a, rec(CRS.from_epsg(7912), CRS.from_wkt(wkt))])
    assert merged["n_points"] == 8
    for key in ("source_crs_wkt", "target_crs_wkt"):
        assert merged[key] == a[key] == a["observed"][key]
        assert CRS.from_wkt(a[key]).name == a[key.removesuffix("_wkt")]
    with pytest.raises(ValueError, match="different definitions"):
        M.merge_records([merged, b])
    # a record without the definitions is compared by name, and the merged one keeps the known
    bare = {k: v for k, v in b.items() if not k.endswith("_wkt")}
    assert M.merge_records([bare, a])["target_crs_wkt"] == a["target_crs_wkt"]
    assert M.merge_records([bare, bare])["target_crs_wkt"] is None


@needs_grids(G18)
@pytest.mark.parametrize("code", ["EPSG:6318+5703", "EPSG:6339+5703", "EPSG:6350+5703"])
def test_chunks_merge_when_one_crs_was_built_in_different_ways(code):
    # a CRS read back from a file comes as WKT of another version than pyproj writes
    from pyproj import CRS
    from pyproj.enums import WktVersion
    crs = CRS(code)
    lon, lat, h = (np.array([-122.3, -122.2]), np.array([37.7, 37.8]), np.array([10.0, 20.0]))
    recs = []
    for dst in (code, CRS.from_wkt(crs.to_wkt(WktVersion.WKT2_2015)),
                CRS.from_wkt(crs.to_wkt(WktVersion.WKT1_GDAL)), CRS.from_json(crs.to_json())):
        recs.append(M.to_reference(lon, lat, h, src_crs=ITRF2014, dst_crs=dst, coord_epoch=2022.0,
                                   target_epoch=2010.0, motion="rigid")[1])
    assert len({r["target_crs_wkt"] for r in recs}) > 1
    assert M.merge_records(recs)["n_points"] == 8


def test_no_station_table_is_read_when_no_row_needs_a_velocity(tmp_path, monkeypatch):
    # an empty cache with the network off: reading the default table would be refused
    monkeypatch.setenv("GROUNDCONTROL_CACHE_DIR", str(tmp_path))
    lon, lat, h = np.array([-122.3, -122.2]), np.array([37.7, 37.8]), np.array([10.0, 20.0])
    kw = dict(src_crs=ITRF2014, dst_crs=NAD83, target_epoch=2010.0, network=False)
    with pytest.raises(M.MotionUnavailable) as err:
        M.to_frame_at_epoch(lon, lat, h, coord_epoch=2020.0, **kw)
    assert err.value.reason == "station_table_missing"
    # every row already at the target epoch
    (x, y, z), rec = M.to_frame_at_epoch(lon, lat, h, coord_epoch=2010.0, **kw)
    assert rec["tiers"]["no_move_needed"] == 2 and np.isfinite(x).all()
    assert rec["stations"]["source"].startswith("none")
    # no row that can be converted
    nan = np.full(2, np.nan)
    (x, y, z), rec = M.to_frame_at_epoch(nan, nan, nan, coord_epoch=2020.0, on_unmoved="nan", **kw)
    assert np.isnan(x).all() and rec["stations"]["source"].startswith("none")
    # a survey date to go to is a reason to read it
    with pytest.raises(M.MotionUnavailable) as err:
        M.to_frame_at_epoch(lon, lat, h, coord_epoch=2010.0, survey_epoch=2015.0, **kw)
    assert err.value.reason == "station_table_missing"
