"""Checks of groundcontrol.motion whose expected values come from pyproj and the ECEF move
of _motion_helpers, never from the function under test."""
import numpy as np
import pandas as pd
import pyproj
import pytest

from _grids import G18, needs_grids
from _motion_helpers import (FAR, ITRF2014, ITRF2020, LON0, NAD83, SITE, V, Plate, _enu,
                             _frame_rate, _moved, _pj, _points, _stations)
from groundcontrol import motion as M
from groundcontrol import motion_state as S
from groundcontrol import transform as T
from groundcontrol import velocity as GV

# station velocities come with a check of the step catalog: a synthetic one, not a download
pytestmark = pytest.mark.usefixtures("step_catalog")


def _has_steps(rec) -> bool:
    return any(line.startswith(S.STATE["steps"]) for line in rec["state"])


# ---- coordinates -------------------------------------------------------------------------

@pytest.mark.parametrize("te,ce", [(2010.0, 2022.0), (2024.0, 2012.5)])
def test_station_route_against_an_independent_move(te, ce):
    lon, lat, h = _points()
    out, rec = M.to_frame_at_epoch(lon, lat, h, src_crs=ITRF2014, dst_crs=NAD83, coord_epoch=ce,
                                   target_epoch=te, stations=_stations())
    moved = _moved(lon, lat, h, *(V * (te - ce)))
    want = _pj(ITRF2014, NAD83, *moved, te)
    assert np.abs(_enu(*want, *out)).max() < 1e-6
    assert rec["validated"] is True
    assert rec["state"] == [S.STATE["ok"], S.STATE["pointing"], S.STATE["up_epoch"]]
    prov = rec["motion_provenance"]
    assert prov["route"] == "observed" and S.residual_motion_terms(prov)["I"] == 0
    assert prov["velocity_source"]["station_frame"] == "IGS14"
    assert "ITRF2014 to NAD83(2011) (1)" in prov["operation"]


def test_southern_site_between_two_dynamic_frames():
    lon0, lat0 = 172.5, -43.6
    lon, lat, h = _points(lon0=lon0, lat0=lat0)
    v = np.array([-0.036, 0.032, 0.002])
    out, _ = M.to_frame_at_epoch(lon, lat, h, src_crs=ITRF2014, dst_crs=ITRF2020,
                                 coord_epoch=2021.0, target_epoch=2015.0,
                                 stations=_stations(v, lon0, lat0))
    want = _pj(ITRF2014, ITRF2020, *_moved(lon, lat, h, *(v * -6.0)), 2015.0)
    assert np.abs(_enu(*want, *out)).max() < 1e-6


def test_lookup_settings_reach_the_interpolation():
    lon, lat, h = _points()
    st = _stations(grad=0.05)                       # each station has its own velocity
    kw = dict(src_crs=ITRF2014, dst_crs=NAD83, coord_epoch=2022.0, target_epoch=2010.0,
              stations=st)
    default, _ = M.to_frame_at_epoch(lon, lat, h, **kw)
    out, rec = M.to_frame_at_epoch(lon, lat, h, method="idw", max_stations=3, min_stations=2,
                                   radius_km=40.0, spread_threshold_mm_yr=50.0, **kw)
    r = GV.interpolate_velocity(lon, lat, st, method="idw", max_stations=3, min_stations=2,
                                radius_km=40.0, spread_threshold_mm_yr=50.0)
    d = [r[c].to_numpy(float) * -12.0 for c in ("vel_e", "vel_n", "vel_u")]
    want = _pj(ITRF2014, NAD83, *_moved(lon, lat, h, *d), 2010.0)
    assert np.abs(_enu(*want, *out)).max() < 1e-6
    assert np.abs(_enu(*default, *out)).max() > 1e-3          # the settings changed the result
    assert rec["motion_provenance"]["velocity_flags"]["horizontal_spread"] == 0
    with pytest.raises(M.MotionUnavailable):                   # a radius with no station in it
        M.to_frame_at_epoch(lon, lat, h, radius_km=1.0, **kw)


def test_plate_model_rows_against_an_independent_move():
    lon = np.concatenate([_points()[0], FAR[0]])
    lat = np.concatenate([_points()[1], FAR[1]])
    h = np.concatenate([_points()[2], FAR[2]])
    out, rec = M.to_reference(lon, lat, h, src_crs=ITRF2014, dst_crs=NAD83, coord_epoch=2022.0,
                              target_epoch=2010.0, stations=_stations(), plate_model=Plate())
    pe, pn, pu = Plate().velocity_enu(lon[5:], lat[5:])
    want = _pj(ITRF2014, NAD83, *_moved(lon[5:], lat[5:], h[5:], pe * -12, pn * -12, pu * -12),
               2010.0)
    assert np.abs(_enu(*want, *(o[5:] for o in out))).max() < 1e-6
    want = _pj(ITRF2014, NAD83, *_moved(lon[:5], lat[:5], h[:5], *(V * -12.0)), 2010.0)
    assert np.abs(_enu(*want, *(o[:5] for o in out))).max() < 1e-6
    assert rec["tiers"] == {"stations": 5, "plate_model": 3}
    assert f"{S.STATE['not_removed']} for 3 of 8 points" in rec["state"]
    assert rec["groups"][1][0]["velocity_source"]["name"] == "plate model test plate"


def test_accounting_with_truth_built_outside_the_module():
    """A monument at a known NAD83(2011) position at 2010.0 that moves inside the plate. Its
    ITRF2014 position at 2022.0 is built here; the observed route must return the 2010.0
    position and the rigid route must be off by the motion inside the plate."""
    lon, lat, h = _points()
    itrf10 = _pj(NAD83, ITRF2014, lon, lat, h, 2010.0)
    itrf22 = _moved(*itrf10, *(V * 12.0))
    out, rec = M.to_reference(*itrf22, src_crs=ITRF2014, dst_crs=NAD83, coord_epoch=2022.0,
                              target_epoch=2010.0, stations=_stations())
    assert np.abs(_enu(lon, lat, h, *out)).max() < 1e-6
    assert S.residual_motion_terms(rec["groups"][0][0])["I"] == 0
    rigid, rrec = M.to_reference(*itrf22, src_crs=ITRF2014, dst_crs=NAD83, coord_epoch=2022.0,
                                 target_epoch=2010.0, motion="rigid")
    left = _enu(lon, lat, h, *rigid)
    inside = V + _frame_rate(ITRF2014, NAD83, 2016.0)    # plus the frame's own rate
    assert np.abs(left - (inside * 12.0)[:, None]).max() < 2e-4
    assert S.residual_motion_terms(rrec["groups"][0][0])["I"] == 1
    assert np.hypot(*left[:2]).min() > 0.3


# ---- state lines say what was done -------------------------------------------------------

def test_rows_converted_at_their_own_epoch_into_a_moving_frame_keep_the_plate_motion():
    lon, lat, h = _points()
    for src in (NAD83, ITRF2014):
        _, rec = M.to_reference(lon, lat, h, src_crs=src, dst_crs=ITRF2020, coord_epoch=2022.0,
                                target_epoch=2010.0, motion="rigid")
        terms = S.residual_motion_terms(rec["groups"][0][0])
        assert terms["R"] == 1 and rec["state"][0] == S.STATE["plate_none"]
    _, rec = M.to_reference(lon, lat, h, src_crs=ITRF2014, dst_crs=NAD83, coord_epoch=2022.0,
                            target_epoch=2010.0, motion="rigid")
    assert rec["state"][0] == S.STATE["not_removed"]          # a plate-fixed target
    lon2, lat2, h2 = (np.concatenate([a, b[:1]]) for a, b in zip((lon, lat, h), FAR))
    _, rec = M.to_reference(lon2, lat2, h2, src_crs=NAD83, dst_crs=ITRF2014, coord_epoch=2022.0,
                            target_epoch=2010.0, stations=_stations(), plate_model=None)
    assert f"{S.STATE['plate_none']} for 1 of 6 points" in rec["state"]


def test_plate_model_rows_are_never_reported_as_motion_ok():
    kw = dict(src_crs=ITRF2014, dst_crs=NAD83, coord_epoch=2022.0, target_epoch=2010.0,
              stations=_stations(), plate_model=Plate())
    _, rec = M.to_frame_at_epoch(*FAR, **kw)
    assert rec["tiers"]["plate_model"] == 3 and S.STATE["ok"] not in rec["state"]
    assert rec["state"][0] == S.STATE["not_removed"]
    assert rec["motion_provenance"]["velocity_source"]["name"] == "plate model test plate"
    lon, lat, h = (np.concatenate([a, b]) for a, b in zip(_points(), FAR))
    _, rec = M.to_frame_at_epoch(lon, lat, h, allow_mixed_tiers=True, **kw)
    assert f"{S.STATE['ok']} for 5 of 8 points" in rec["state"]
    assert f"{S.STATE['not_removed']} for 3 of 8 points" in rec["state"]


def test_up_rate_left_out_is_a_state_line():
    lon, lat, h = _points()
    kw = dict(src_crs=ITRF2014, dst_crs=NAD83, coord_epoch=2022.0, target_epoch=2010.0,
              stations=_stations())
    _, rec = M.to_frame_at_epoch(lon, lat, h, vertical="frame", **kw)
    assert S.STATE["up_not_applied"] in rec["state"]
    _, rec = M.to_frame_at_epoch(lon, lat, h, **kw)
    assert S.STATE["up_not_applied"] not in rec["state"]


def test_stations_that_disagree_near_some_rows_only():
    # a quiet cluster at the site and a noisy one 3 degrees east
    quiet = _stations()
    noisy = _stations(lon0=LON0 + 3.0)
    noisy["sta"] = list("UVWXYZ")
    noisy["vel_e"] = V[0] + np.array([0.0, 0.03, -0.03, 0.02, -0.02, 0.01])
    st = pd.concat([quiet, noisy], ignore_index=True)
    st.attrs["frame"] = "IGS14"
    a, b = _points(4), _points(3, lon0=LON0 + 3.0)
    lon, lat, h = (np.concatenate([p, q]) for p, q in zip(a, b))
    _, rec = M.to_frame_at_epoch(lon, lat, h, src_crs=ITRF2014, dst_crs=NAD83, coord_epoch=2022.0,
                                 target_epoch=2010.0, stations=st)
    assert rec["motion_provenance"]["velocity_flags"] == {
        "n_rows": 7, "moved": 7, "horizontal_spread": 3, "up_spread": 0, "up_epoch": 7,
        "wide": 0}
    assert f"{S.STATE['spread_h']} for 3 of 7 points" in rec["state"]


def test_tiers_and_row_tier_agree():
    lon, lat, h = _points()
    ce = np.array([2010.0, 2010.0, 2022.0, 2022.0, 2022.0])
    _, rec = M.to_frame_at_epoch(lon, lat, h, src_crs=ITRF2014, dst_crs=NAD83, coord_epoch=ce,
                                 target_epoch=2010.0, stations=_stations())
    assert list(rec["row_tier"]) == [5, 5, 1, 1, 1]
    assert rec["tiers"] == {"observed": 3, "plate_model": 0, "no_move_needed": 2}
    flags = rec["motion_provenance"]["velocity_flags"]
    assert (flags["n_rows"], flags["moved"]) == (5, 3) and rec["groups"][0][1] == 5


def test_plate_fixed_displacement_field_when_moved_in_the_target():
    lon, lat, h = _points()
    _, rec = M.to_frame_at_epoch(lon, lat, h, src_crs=NAD83, dst_crs=ITRF2014, coord_epoch=2010.0,
                                 target_epoch=2022.0, stations=_stations())
    assert rec["moved_in"] == "target"
    want = (V + _frame_rate(ITRF2014, NAD83, 2022.0)) * 12.0
    got = rec["displacement_in_plate_fixed_frame_m"]
    assert [got[k]["median"] for k in "enu"] == pytest.approx(list(want), abs=2e-4)
    assert rec["displacement_m"]["e"]["median"] == pytest.approx(V[0] * 12.0, abs=1e-9)
    _, rec = M.to_frame_at_epoch(lon, lat, h, src_crs=ITRF2014, dst_crs=ITRF2020,
                                 coord_epoch=2010.0, target_epoch=2022.0, stations=_stations())
    assert rec["displacement_in_plate_fixed_frame_m"] is None


# ---- refusals ----------------------------------------------------------------------------

def test_epochs_that_are_not_decimal_years_stop():
    lon, lat, h = _points()
    st = _stations()
    with pytest.raises(ValueError, match="coord_epoch must be decimal years"):
        M.to_frame_at_epoch(lon, lat, h, src_crs=ITRF2014, dst_crs=NAD83, coord_epoch=20220101.0,
                            target_epoch=2010.0, stations=st)
    with pytest.raises(ValueError, match="target_epoch must be decimal years"):
        M.to_frame_at_epoch(lon, lat, h, src_crs=ITRF2014, dst_crs=ITRF2014, coord_epoch=2022.0,
                            target_epoch=10.0, stations=st)
    with pytest.raises(ValueError, match="decimal years"):
        M.to_reference(lon, lat, h, src_crs=NAD83, dst_crs=NAD83, coord_epoch=738000.0,
                       target_epoch=2010.0, motion="rigid")


def test_unknown_and_unusable_keywords_stop():
    lon, lat, h = _points()
    kw = dict(coord_epoch=2022.0, target_epoch=2010.0, stations=_stations())
    with pytest.raises(TypeError, match="bogus"):
        M.to_frame_at_epoch(lon, lat, h, src_crs=ITRF2014, dst_crs=NAD83, bogus=1, **kw)
    with pytest.raises(TypeError, match="plate_modle"):
        M.to_reference(lon, lat, h, src_crs=ITRF2014, dst_crs=NAD83, plate_modle=3, **kw)
    with pytest.raises(TypeError, match="geiod"):
        M.to_reference(lon, lat, h, src_crs=ITRF2014, dst_crs=NAD83, motion="rigid", geiod="y",
                       coord_epoch=2022.0, target_epoch=2010.0)
    with pytest.raises(T.NoRouteError, match="no conversion runs"):
        M.to_frame_at_epoch(lon, lat, h, src_crs=ITRF2014, dst_crs=ITRF2014,
                            require_operation="ITRF2008 to NAD83(2011) (1)", **kw)
    with pytest.raises(T.NoRouteError):
        M.to_reference(lon, lat, h, src_crs=ITRF2014, dst_crs=ITRF2014, motion="observed",
                       require_operation="ITRF2008 to NAD83(2011) (1)", **kw)
    for motion in ("auto", "rigid", "observed"):       # a name PROJ would not pick stops
        with pytest.raises(T.NoRouteError):
            M.to_reference(lon, lat, h, src_crs=ITRF2014, dst_crs=NAD83, motion=motion,
                           require_operation="No such operation (1)", **kw)
    with pytest.raises(ValueError, match="motion='auto'"):
        M.to_reference(lon, lat, h, src_crs=ITRF2014, dst_crs=NAD83, on_unmoved="raise", **kw)


def test_station_frame_statements():
    lon, lat, h = _points()
    kw = dict(src_crs=ITRF2014, dst_crs=NAD83, coord_epoch=2022.0, target_epoch=2010.0)
    with pytest.raises(M.MotionUnavailable, match="disagree"):
        M.to_frame_at_epoch(lon, lat, h, stations=_stations(), station_frame="IGS20", **kw)
    out, rec = M.to_frame_at_epoch(lon, lat, h, stations=_stations(frame="igs14"), **kw)
    assert rec["stations"]["frame"] == "IGS14"


def test_no_rows_give_no_state_lines():
    for x in ([], [np.nan, np.nan]):
        out, rec = M.to_frame_at_epoch(x, x, x, src_crs=ITRF2014, dst_crs=ITRF2014,
                                       coord_epoch=2022.0, target_epoch=2010.0,
                                       stations=_stations(), on_unmoved="nan")
        assert rec["n_out"] == 0 and rec["state"] == [] and rec["validated"] is None
    ok = S.motion_record("observed", target_epoch=2010.0)
    assert S.summarize_motion_states([(ok, 0)]) == []
    assert S.summarize_motion_states([(ok, 5), (S.motion_record("rigid"), 0)]) == [
        S.STATE["ok"], S.STATE["pointing"]]
    with pytest.raises(ValueError, match="negative"):
        S.summarize_motion_states([(ok, -3)])


def test_table_hash_covers_the_duration_column():
    lon, lat, h = _points()
    kw = dict(src_crs=ITRF2014, dst_crs=NAD83, coord_epoch=2022.0, target_epoch=2010.0)
    a, b = _stations(), _stations()
    a["duration_yr"], b["duration_yr"] = 3.0, 9.0
    ha = M.to_frame_at_epoch(lon, lat, h, stations=a, **kw)[1]["stations"]["sha256"]
    hb = M.to_frame_at_epoch(lon, lat, h, stations=b, **kw)[1]["stations"]["sha256"]
    assert ha != hb


# ---- what the record says, by frame, by row and by leg --------------------------------------

EU = (np.array([10.0, 10.02, 10.04]), np.array([50.0, 50.01, 50.02]),
      np.array([100.0, 120.0, 90.0]))
ETRF2000, WGS84_ENSEMBLE = "EPSG:7931", "EPSG:4979"
#: WGS 84 (G2139), a moving frame. PROJ has one direct operation from it to the ensemble, stated
#: at 2 m. From an ITRF, PROJ versions pick different routes to the ensemble, and before
#: PROJ 9.9 the first is stated at over 5 m.
G2139 = "EPSG:9754"
#: UTM zone 10N on ITRF2014, with ellipsoidal height: a projected CRS on a moving frame
UTM_ITRF = pyproj.crs.ProjectedCRS(
    conversion=pyproj.crs.coordinate_operation.UTMConversion(10),
    geodetic_crs=pyproj.CRS(ITRF2014).to_2d(), name="ITRF2014 / UTM zone 10N").to_3d()


UTM_G2139 = pyproj.crs.ProjectedCRS(
    conversion=pyproj.crs.coordinate_operation.UTMConversion(10),
    geodetic_crs=pyproj.CRS(G2139).to_2d(), name="WGS 84 (G2139) / UTM zone 10N").to_3d()


def _first_line(src, dst, pts=None, **kw):
    lon, lat, h = pts or _points()
    _, rec = M.to_reference(lon, lat, h, src_crs=src, dst_crs=dst, coord_epoch=2022.0,
                            target_epoch=2010.0, motion="rigid", **kw)
    return rec["state"][0], S.residual_motion_terms(rec["groups"][0][0])["R"]


def test_plate_motion_line_follows_what_the_conversion_removed_not_a_flag():
    # ETRF2000 is flagged dynamic and moves with Eurasia: the conversion removes plate motion
    rate = _frame_rate(ITRF2014, ETRF2000, 2016.0, (10.0, 50.0, 100.0))
    assert np.hypot(*rate[:2]) > 0.015                         # pyproj: centimeters a year
    assert _first_line(ITRF2014, ETRF2000, EU) == (S.STATE["not_removed"], 0)
    # the WGS 84 ensemble is not flagged and does not move with a plate
    assert _first_line(G2139, WGS84_ENSEMBLE, max_accuracy_m=5.0) == (S.STATE["plate_none"], 1)
    assert _first_line(NAD83, WGS84_ENSEMBLE, max_accuracy_m=5.0) == (S.STATE["plate_none"], 1)
    assert _first_line(ITRF2014, NAD83) == (S.STATE["not_removed"], 0)
    assert _first_line(NAD83, ITRF2020) == (S.STATE["plate_none"], 1)
    assert _first_line(ITRF2014, ITRF2020) == (S.STATE["plate_none"], 1)
    assert _first_line(NAD83, pyproj.CRS("EPSG:6339").to_3d()) == (S.STATE["not_removed"], 0)
    x, y, z = pyproj.Transformer.from_crs(ITRF2014, UTM_ITRF, always_xy=True).transform(*_points())
    assert _first_line(UTM_ITRF, ITRF2020, (x, y, z)) == (S.STATE["plate_none"], 1)
    assert _first_line(UTM_ITRF, NAD83, (x, y, z)) == (S.STATE["not_removed"], 0)
    # one datum on both sides: the source's own kind decides
    assert _first_line(WGS84_ENSEMBLE, pyproj.CRS("EPSG:32610").to_3d()) == (
        S.STATE["plate_none"], 1)


def test_plate_fixed_displacement_field_follows_the_frame_not_a_flag():
    kw = dict(coord_epoch=2022.0, target_epoch=2010.0)
    _, rec = M.to_frame_at_epoch(*_points(), src_crs=G2139, dst_crs=WGS84_ENSEMBLE,
                                 stations=_stations(), max_accuracy_m=5.0, **kw)
    assert rec["displacement_in_plate_fixed_frame_m"] is None and rec["validated"] is False
    v = np.array([0.0195, 0.0157, 0.0005])
    _, rec = M.to_frame_at_epoch(*EU, src_crs=ITRF2014, dst_crs=ETRF2000,
                                 stations=_stations(v, 10.0, 50.0), **kw)
    got = rec["displacement_in_plate_fixed_frame_m"]
    assert got is not None and got["total"]["max_abs"] < 0.03   # near zero inside the plate
    assert rec["displacement_m"]["total"]["median"] > 0.25


def test_partial_lines_count_the_rows_they_hold_for():
    lon, lat, h = _points()
    st = _stations()
    st["vel_e"] = V[0] + np.array([0.0, 0.03, -0.03, 0.02, -0.02, 0.01])
    kw = dict(src_crs=ITRF2014, dst_crs=NAD83, target_epoch=2010.0, stations=st)
    ce = np.array([2010.0, 2010.0, 2022.0, 2022.0, 2022.0])
    _, rec = M.to_frame_at_epoch(lon, lat, h, coord_epoch=ce, vertical="frame", **kw)
    assert f"{S.STATE['spread_h']} for 3 of 5 points" in rec["state"]
    assert f"{S.STATE['up_not_applied']} for 3 of 5 points" in rec["state"]
    assert S.STATE["ok"] in rec["state"]                        # the whole group
    _, rec = M.to_frame_at_epoch(lon, lat, h, coord_epoch=2010.0, vertical="frame", **kw)
    assert rec["state"] == [S.STATE["ok"], S.STATE["pointing"]]  # nothing was moved
    # with plate-model rows in the call the station counts stay the station rows
    lon2, lat2, h2 = (np.concatenate([a, b]) for a, b in zip((lon, lat, h), FAR))
    _, rec = M.to_frame_at_epoch(lon2, lat2, h2, coord_epoch=np.concatenate([ce, [2022.0] * 3]),
                                 plate_model=Plate(), allow_mixed_tiers=True, **kw)
    flags = rec["groups"][0][0]["velocity_flags"]
    assert flags == {"n_rows": 5, "moved": 3, "horizontal_spread": 3, "up_spread": 0,
                     "up_epoch": 3, "wide": 0}
    assert rec["tiers"] == {"observed": 3, "plate_model": 3, "no_move_needed": 2}
    assert f"{S.STATE['spread_h']} for 3 of 8 points" in rec["state"]


def test_step_events_unknown_and_interval_ends(tmp_path, monkeypatch):
    monkeypatch.setenv("GROUNDCONTROL_CACHE_DIR", str(tmp_path))
    lon, lat, h = _points()
    st = _stations()
    st["sta"] = ["S000", "S001", "S002", "S003", "S004", "S005"]
    kw = dict(src_crs=ITRF2014, dst_crs=NAD83, target_epoch=2010.0, network=False)
    _, rec = M.to_frame_at_epoch(lon, lat, h, coord_epoch=2022.0, stations=st, **kw)
    assert S.STATE["steps_unknown"] in rec["state"]             # no catalog on this machine
    assert rec["motion_provenance"]["step_events"] == "unknown"
    (tmp_path / "ngl_steps.txt").write_text("S000  14AUG24  2    251.189     10.793 6.0 nc1\n")
    _, rec = M.to_frame_at_epoch(lon, lat, h, coord_epoch=2022.0, stations=st.drop(columns="sta"),
                                 station_frame="IGS14", **kw)
    assert S.STATE["steps_unknown"] in rec["state"]             # stations cannot be matched
    ce = np.array([2012.0, 2013.0, 2013.5, 2014.0, 2014.2])     # the event is after every row
    _, rec = M.to_frame_at_epoch(lon, lat, h, coord_epoch=ce, stations=st, **kw)
    assert not _has_steps(rec) and S.STATE["steps_unknown"] not in rec["state"]
    _, rec = M.to_frame_at_epoch(lon, lat, h, coord_epoch=ce, stations=st, src_crs=ITRF2014,
                                 dst_crs=NAD83, target_epoch=2016.0, network=False)
    assert _has_steps(rec)                                      # forward across the event
    # an event between the earliest and the latest row is inside the interval
    (tmp_path / "ngl_steps.txt").write_text("S000  13MAR01  2    251.189     10.793 6.0 nc0\n")
    _, rec = M.to_frame_at_epoch(lon, lat, h, coord_epoch=ce, stations=st, src_crs=ITRF2014,
                                 dst_crs=NAD83, target_epoch=2016.0, network=False)
    assert rec["steps"]["interval"] == [2012.0, 2016.0] and _has_steps(rec)
    (tmp_path / "ngl_steps.txt").write_text("S000  05JAN01  2    251.189     10.793 6.0 old\n")
    _, rec = M.to_frame_at_epoch(lon, lat, h, coord_epoch=2022.0, stations=st, **kw)
    assert not _has_steps(rec)                                  # before the whole interval
    (tmp_path / "ngl_steps.txt").write_text("S000  14AUG24  2    251.189     10.793 6.0 nc1\n")
    # rows moved by a plate model with a station event in range carry the line too
    two = st.iloc[:2]
    two.attrs["frame"] = "IGS14"
    _, rec = M.to_frame_at_epoch(lon, lat, h, coord_epoch=2022.0, stations=two,
                                 plate_model=Plate(), **kw)
    assert rec["tiers"]["plate_model"] == 5 and _has_steps(rec)
    plain = S.motion_record("rigid", step_events=2)
    assert S.STATE["steps"] in S.residual_motion_terms(plain)["state"]


def test_a_named_operation_with_no_rows_to_convert_is_not_refused():
    name = "ITRF2014 to NAD83(2011) (1)"
    kw = dict(src_crs=ITRF2014, dst_crs=NAD83, coord_epoch=2022.0, target_epoch=2010.0,
              stations=_stations(), require_operation=name)
    for x in ([], [np.nan, np.nan]):
        out, rec = M.to_frame_at_epoch(x, x, x, on_unmoved="nan", **kw)
        assert rec["n_out"] == 0
    out, rec = M.to_frame_at_epoch(*FAR, on_unmoved="nan", **kw)
    assert rec["n_out"] == 0 and np.isnan(out[0]).all()
    out, rec = M.to_frame_at_epoch(*_points(), **kw)
    assert name in rec["legs"]["to_target"]["operation"]


def test_groups_carry_their_own_epoch_range():
    lon, lat, h = (np.concatenate([a, b]) for a, b in zip(_points(), FAR))
    ce = np.array([2022.0] * 5 + [2011.0] * 3)
    _, rec = M.to_reference(lon, lat, h, src_crs=ITRF2014, dst_crs=NAD83, coord_epoch=ce,
                            target_epoch=2010.0, stations=_stations(), plate_model=Plate())
    (obs, n_obs), (plate, n_plate) = rec["groups"]
    assert (n_obs, n_plate) == (5, 3)
    assert obs["observation_epoch_range"] == (2022.0, 2022.0)
    assert plate["observation_epoch_range"] == (2011.0, 2011.0)
    terms = S.residual_motion_terms(plate, intraplate_velocity_enu=(0.01, 0.0, 0.0))
    assert terms["predicted_m"]["I"] == pytest.approx((0.01, 0.0, 0.0))


def test_to_reference_checks_each_epoch_argument():
    lon, lat, h = _points()
    kw = dict(src_crs=ITRF2014, dst_crs=NAD83, motion="rigid")
    with pytest.raises(ValueError, match="coord_epoch"):
        M.to_reference(lon, lat, h, coord_epoch=20220101.0, target_epoch=2010.0, **kw)
    with pytest.raises(ValueError, match="target_epoch"):
        M.to_reference(lon, lat, h, coord_epoch=2022.0, target_epoch=20100101.0, **kw)
    for bad in (np.nan, np.inf):
        with pytest.raises(ValueError, match="target_epoch must be finite"):
            M.to_reference(lon, lat, h, coord_epoch=2022.0, target_epoch=bad, **kw)
    with pytest.raises(ValueError, match="coord_epoch"):       # one bad row among good ones
        M.to_reference(lon, lat, h, coord_epoch=[2022.0, 2022.0, 44000.0, 2022.0, 2022.0],
                       target_epoch=2010.0, **kw)


def test_validated_follows_every_leg():
    lon, lat, h = _points()
    kw = dict(coord_epoch=2022.0, target_epoch=2010.0, stations=_stations())
    # a projected dynamic source and an unchecked target: one checked leg, one not
    x, y, z = pyproj.Transformer.from_crs(G2139, UTM_G2139, always_xy=True).transform(
        lon, lat, h)
    _, rec = M.to_frame_at_epoch(x, y, z, src_crs=UTM_G2139, dst_crs=WGS84_ENSEMBLE,
                                 max_accuracy_m=5.0, **kw)
    flags = [leg["validated"] for leg in rec["legs"].values()]
    assert sorted(flags) == [False, True] and rec["validated"] is False
    _, rec = M.to_reference(lon, lat, h, src_crs=G2139, dst_crs=WGS84_ENSEMBLE,
                            max_accuracy_m=5.0, **kw)
    assert rec["validated"] is False and rec["observed"]["validated"] is False
    _, rec = M.to_reference(lon, lat, h, src_crs=ITRF2014, dst_crs=ITRF2014, **kw)
    assert rec["validated"] is None
    _, rec = M.to_reference(lon, lat, h, src_crs=ITRF2014, dst_crs=NAD83, **kw)
    assert rec["validated"] is True


def test_caller_statements_reach_every_group():
    lon, lat, h = (np.concatenate([a, b]) for a, b in zip(_points(), FAR))
    table = {"name": "a table", "version": "2"}
    kw = dict(src_crs=ITRF2014, dst_crs=NAD83, coord_epoch=2022.0, target_epoch=2010.0,
              stations=_stations(), correction=table, correction_motion="crossing_average",
              epoch_basis="assumed")
    # the strict entry keeps the station route; 'auto' leaves it out, plate model or not
    for extra, routes, twice in ((dict(plate_model=Plate(), motion="observed",
                                       allow_mixed_tiers=True), ["observed", "rigid"], 5),
                                 (dict(plate_model=Plate()), ["rigid"], 0),
                                 ({}, ["rigid"], 0)):
        _, rec = M.to_reference(lon, lat, h, **kw, **extra)
        assert [g["route"] for g, _ in rec["groups"]] == routes
        for g, _ in rec["groups"]:
            assert g["correction"] == table and g["correction_motion"] == "crossing_average"
            assert g["lidar_epoch_basis"] == "assumed"
        if twice:
            assert f"{S.STATE['counted_twice']} for 5 of 8 points" in rec["state"]
            assert f"{S.STATE['partly_removed']} for 3 of 8 points" in rec["state"]
        else:
            assert S.STATE["partly_removed"] in rec["state"]
            assert not any("COUNTED TWICE" in line for line in rec["state"])
        assert S.STATE["pointing"] not in rec["state"]
        assert any(line.startswith("LIDAR EPOCH ASSUMED") and "2010" in line
                   and "points" not in line for line in rec["state"])


def test_settings_names_and_small_refusals(tmp_path):
    lon, lat, h = _points()
    kw = dict(src_crs=ITRF2014, dst_crs=NAD83, coord_epoch=2022.0, target_epoch=2010.0)
    # the moving-station screen reaches the lookup
    st = _stations()
    st.loc[0, "vel_e"] = V[0] + 0.5
    base, rec0 = M.to_frame_at_epoch(lon, lat, h, stations=st, method="idw", **kw)
    out, rec = M.to_frame_at_epoch(lon, lat, h, stations=st, method="idw",
                                   exclude_moving_mm_yr=50.0, **kw)
    assert np.abs(_enu(*base, *out)).max() > 0.05
    want = _pj(ITRF2014, NAD83, *_moved(lon, lat, h, *(V * -12.0)), 2010.0)
    assert np.abs(_enu(*want, *out)).max() < 1e-6
    # frame names: case and the frame's other names
    f = tmp_path / "midas.txt"
    f.write_text("")
    for name in ("igs14", "ITRF2014", "epsg:7912"):
        M.to_frame_at_epoch(lon, lat, h, stations=_stations(frame=name), station_frame="IGS14",
                            **kw)
        with pytest.raises(Exception) as e:                     # an empty file, not a bad name
            M.to_frame_at_epoch(lon, lat, h, stations=f, station_frame=name, **kw)
        assert not isinstance(e.value, M.MotionUnavailable)
    with pytest.raises(M.MotionUnavailable, match="IGS14"):
        M.to_frame_at_epoch(lon, lat, h, stations=f, station_frame="igb08", **kw)
    with pytest.raises(M.MotionUnavailable, match="disagree"):
        M.to_frame_at_epoch(lon, lat, h, stations=_stations(frame="ITRF2020"),
                            station_frame="IGS14", **kw)
    # auto takes allow_mixed_tiers=True and refuses the settings it cannot honor
    M.to_reference(lon, lat, h, stations=_stations(), allow_mixed_tiers=True, **kw)
    with pytest.raises(ValueError, match="motion='auto'"):
        M.to_reference(lon, lat, h, stations=_stations(), allow_mixed_tiers=False, **kw)
    with pytest.raises(ValueError, match="on_unmoved applies"):
        M.to_reference(lon, lat, h, motion="rigid", on_unmoved="raise", **kw)
    with pytest.raises(ValueError, match="up_rate"):
        S.motion_record("observed", up_rate="yes")


# ---- the frame decides, global frames by name ----------------------------------------------

FRAMES = (
    # code, a point inside the frame's area of use, whether the frame moves with a plate
    [(f"EPSG:{c}", SITE, False) for c in (7900, 7905, 7907, 7908, 7909, 7910, 7911, 7912, 9989,
                                           9053, 9055, 9056, 9754, 4979, 9018, 10176)]
    + [("EPSG:6319", SITE, True), ("EPSG:4957", SITE, True), ("EPSG:4893", SITE, True),
       ("EPSG:8254", (-114.0, 51.0, 1000.0), True), ("EPSG:7931", (10.0, 50.0, 100.0), True),
       ("EPSG:8403", (10.0, 50.0, 100.0), True), ("EPSG:7915", (10.0, 50.0, 100.0), True),
       ("EPSG:7843", (135.0, -25.0, 100.0), True), ("EPSG:4959", (172.5, -43.6, 50.0), True),
       ("EPSG:6321", (-157.8, 21.3, 10.0), True), ("EPSG:6324", (144.8, 13.5, 10.0), True)])


@pytest.mark.parametrize("code,mid,want", FRAMES)
def test_which_frames_move_with_a_plate(code, mid, want):
    assert M._plate_fixed(pyproj.CRS(code), mid, 2015.0) is want


def test_old_itrf_realizations_differ_by_more_than_realization_noise():
    """Why the global frames are named and not measured: ITRF93 against ITRF2014 moves a
    point by several mm/yr, as much as a slow plate."""
    assert np.hypot(*_frame_rate(ITRF2014, "EPSG:7905", 2015.0)[:2]) > 0.005


def test_rows_into_an_old_itrf_or_another_plate_frame():
    for dst in ("EPSG:7908", "EPSG:7905"):                      # ITRF97, ITRF93
        assert _first_line(ITRF2014, dst) == (S.STATE["plate_none"], 1)
    assert _first_line("EPSG:7908", NAD83) == (S.STATE["not_removed"], 0)
    hawaii = (np.array([-157.8, -157.9]), np.array([21.3, 21.4]), np.array([10.0, 20.0]))
    assert _first_line(NAD83, "EPSG:6321", hawaii) == (S.STATE["not_removed"], 0)   # PA11
    _, rec = M.to_frame_at_epoch(*_points(), src_crs=ITRF2014, dst_crs="EPSG:7908",
                                 coord_epoch=2022.0, target_epoch=2010.0, stations=_stations())
    assert rec["displacement_in_plate_fixed_frame_m"] is None


@needs_grids(G18)
def test_height_keywords_do_not_change_the_plate_motion_line():
    lon, lat, h = _points()
    kw = dict(src_crs=ITRF2014, dst_crs="EPSG:6318+5703", coord_epoch=2022.0, target_epoch=2010.0,
              motion="rigid")
    for extra in ({}, {"geoid": G18}):
        _, rec = M.to_reference(lon, lat, h, **kw, **extra)
        assert rec["state"][0] == S.STATE["not_removed"]


def test_steps_with_no_station_in_range_are_not_checked(tmp_path, monkeypatch):
    monkeypatch.setenv("GROUNDCONTROL_CACHE_DIR", str(tmp_path))
    (tmp_path / "ngl_steps.txt").write_text("S000  14AUG24  2    251.189     10.793 6.0 nc1\n")
    far_st = _stations(lon0=LON0 + 20.0)
    _, rec = M.to_frame_at_epoch(*_points(), src_crs=ITRF2014, dst_crs=NAD83, coord_epoch=2022.0,
                                 target_epoch=2010.0, stations=far_st, plate_model=Plate(),
                                 network=False)
    assert rec["tiers"]["plate_model"] == 5 and S.STATE["steps_unknown"] in rec["state"]
