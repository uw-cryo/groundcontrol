"""Motion record and state lines (groundcontrol.motion_state), and the fallback order of
to_reference. Positions through the routes are checked in the other motion tests."""
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

from _motion_helpers import ITRF2020, LAT0, LON0, NAD83, assert_same_positions
from groundcontrol import motion as M
from groundcontrol import motion_state as S
from groundcontrol import transform as T

# station velocities come with a check of the step catalog: a synthetic one, not a download
pytestmark = pytest.mark.usefixtures("step_catalog")

V = np.array([-0.0321, 0.0145, 0.0031])        # not the shared V: here the land rises
T_OBS, T_REF = 2022.0, 2010.0


# four stations, not the shared six: the spread test sets one velocity per station
def _stations(v=V, frame="IGS14"):
    d = np.array([-0.2, 0.0, 0.2, 0.1])
    st = pd.DataFrame({"sta": ["A", "B", "C", "D"], "lon": LON0 + d, "lat": LAT0 + d[::-1],
                       "vel_e": v[0], "vel_n": v[1], "vel_u": v[2]})
    st.attrs["frame"] = frame
    return st


# not the shared points: closer together and all at one height
def _points(n=5):
    return LON0 + np.linspace(-0.02, 0.02, n), LAT0 + np.linspace(-0.01, 0.01, n), np.full(n, 30.0)


def _rec(route, **kw):
    kw.setdefault("target_epoch", T_REF if route in ("observed", "static") else None)
    return S.motion_record(route, source_crs="ITRF2020", target_crs="NAD83(2011)",
                           observation_epoch_range=(T_OBS, T_OBS), **kw)


TABLE = {"name": "a table", "version": "1"}
CASES = [   # route, correction, correction_motion, (P, R, I, Mbar), first state key
    ("observed", None, None, (1, 0, 0, 0), "ok"),
    ("rigid", None, None, (1, 0, 1, 0), "not_removed"),
    ("rigid", TABLE, "crossing_average", (0, 0, 1, -1), "partly_removed"),
    ("observed", TABLE, "crossing_average", (0, 0, 0, -1), "counted_twice"),
    ("observed", TABLE, "none", (0, 0, 0, 0), "ok"),
    ("static", None, None, (1, 1, 1, 0), "plate_static"),
    ("none", None, None, (1, 1, 1, 0), "plate_none"),
    ("static", TABLE, "crossing_average", (0, 1, 1, -1), "plate_static"),
]


@pytest.mark.parametrize("route,corr,motion,coef,key", CASES)
def test_coefficients_and_state(route, corr, motion, coef, key):
    out = S.residual_motion_terms(_rec(route, correction=corr, correction_motion=motion))
    assert (out["P"], out["R"], out["I"], out["Mbar"]) == coef
    assert out["state"][0] == S.STATE[key]
    assert (S.STATE["pointing"] in out["state"]) == (coef[0] == 1)
    assert out["predicted_m"] is None


def test_state_lines_are_fixed():
    assert S.STATE["counted_twice"] == ("MOTION COUNTED TWICE: the correction table and the "
                                        "velocity route both removed intra-plate motion")
    assert S.STATE["ok"] == "MOTION OK: plate and intra-plate motion each removed once"
    assert S.STATE["other_plate"] == (
        "OTHER PLATE: the points lie off the plate the correction was solved against, and "
        "keep their motion relative to it less the table's average")
    assert all(v.split(":")[0].isupper() for v in S.STATE.values())


def test_unknown_correction_is_nan_and_named():
    out = S.residual_motion_terms(_rec("observed", correction=TABLE))
    assert np.isnan(out["I"]) and np.isnan(out["Mbar"]) and out["P"] == 0
    assert out["state"] == [S.STATE["unknown"]]
    assert _rec("observed", correction=TABLE)["correction_motion"] == "unknown"


def test_no_record_is_undeclared():
    out = S.residual_motion_terms(None)
    assert out["state"] == [S.STATE["undeclared"]] and np.isnan(out["P"])


def test_assumed_epoch_line_names_the_epoch():
    out = S.residual_motion_terms(_rec("observed", lidar_epoch_basis="assumed"))
    assert ("LIDAR EPOCH ASSUMED: the reference surface is taken to be at 2010, not verified"
            in out["state"])
    assert S.STATE["ok"] in out["state"]


def test_bad_record_arguments():
    with pytest.raises(ValueError, match="route"):
        S.motion_record("velocity")
    with pytest.raises(ValueError, match="no correction"):
        S.motion_record("rigid", correction_motion="crossing_average")
    with pytest.raises(ValueError, match="correction_motion"):
        S.motion_record("rigid", correction=TABLE, correction_motion="some")
    with pytest.raises(ValueError, match="lidar_epoch_basis"):
        S.motion_record("rigid", lidar_epoch_basis="guessed")
    assert S.motion_record("rigid")["target_epoch"] == "observation"


def test_summary_counts_every_group():
    groups = [(_rec("observed"), 8672), (_rec("observed", correction=TABLE,
                                              correction_motion="crossing_average"), 1204),
              (None, 100)]
    lines = S.summarize_motion_states(groups)
    assert f"{S.STATE['counted_twice']} for 1,204 of 9,976 points" in lines
    assert f"{S.STATE['undeclared']} for 100 of 9,976 points" in lines
    assert f"{S.STATE['ok']} for 8,672 of 9,976 points" in lines
    assert S.summarize_motion_states([(_rec("rigid"), 5), (_rec("rigid"), 7)]) == [
        S.STATE["not_removed"], S.STATE["pointing"]]


def test_predicted_size_and_sign():
    rec = _rec("observed", correction=TABLE, correction_motion="crossing_average")
    out = S.residual_motion_terms(rec, intraplate_velocity_enu=(0.02, -0.03, 0.001))
    assert out["predicted_m"]["elapsed_yr"] == 12.0
    assert out["predicted_m"]["Mbar"] == pytest.approx((-0.24, 0.36, -0.012))
    assert out["predicted_m"]["I"] is None
    out = S.residual_motion_terms(_rec("rigid"), intraplate_velocity_enu=(0.02, -0.03, 0.0))
    assert out["predicted_m"] is None                  # no interval in a rigid record
    out = S.residual_motion_terms(_rec("rigid"), intraplate_velocity_enu=(0.02, -0.03, 0.0),
                                  elapsed_yr=12.0)
    assert out["predicted_m"]["I"] == pytest.approx((0.24, -0.36, 0.0))


def test_module_needs_only_the_standard_library():
    code = ("import sys, importlib.util as u; "
            "spec = u.spec_from_file_location('ms', sys.argv[1]); m = u.module_from_spec(spec); "
            "spec.loader.exec_module(m); "
            "bad = [k for k in ('numpy', 'pandas', 'pyproj', 'geopandas') if k in sys.modules]; "
            "assert not bad, bad")
    subprocess.run([sys.executable, "-c", code, S.__file__], check=True)


# ---- through the route functions ---------------------------------------------------------

def test_declarations_pass_through_and_change_no_coordinate():
    lon, lat, h = _points()
    kw = dict(src_crs=ITRF2020, dst_crs=NAD83, coord_epoch=T_OBS, target_epoch=T_REF,
              stations=_stations())
    plain, _ = M.to_frame_at_epoch(lon, lat, h, **kw)
    out, rec = M.to_frame_at_epoch(lon, lat, h, correction=TABLE,
                                   correction_motion="crossing_average", epoch_basis="assumed",
                                   **kw)
    assert all(np.array_equal(a, b) for a, b in zip(plain, out))
    assert rec["state"][0] == S.STATE["counted_twice"]
    assert any(line.startswith("LIDAR EPOCH ASSUMED") for line in rec["state"])
    assert rec["motion_provenance"]["observation_epoch_range"] == (T_OBS, T_OBS)


# ---- the fallback order in one call -----------------------------------------------------

def _mixed_points():
    """Three rows inside the station network and two far outside it."""
    lon, lat, h = _points(3)
    return (np.concatenate([lon, [LON0 + 6.0, LON0 + 7.0]]),
            np.concatenate([lat, [LAT0, LAT0 + 1.0]]), np.concatenate([h, [30.0, 30.0]]))


KW = dict(src_crs=ITRF2020, dst_crs=NAD83, target_epoch=T_REF)


def test_auto_uses_stations_then_the_rigid_route_and_counts_each():
    lon, lat, h = _mixed_points()
    ce = np.full(5, T_OBS)
    out, rec = M.to_reference(lon, lat, h, coord_epoch=ce, stations=_stations(), **KW)
    codes = rec["tier_codes"]
    assert list(rec["row_tier"]) == [codes["stations"]] * 3 + [codes["rigid"]] * 2
    assert rec["tiers"] == {"stations": 3, "rigid": 2} and rec["n_out"] == 5
    near, _ = M.to_frame_at_epoch(lon[:3], lat[:3], h[:3], coord_epoch=ce[:3],
                                  stations=_stations(), **KW)
    far, _ = T.transform_xyz(lon[3:], lat[3:], h[3:], src_crs=ITRF2020, dst_crs=NAD83,
                             coord_epoch=ce[3:])
    assert_same_positions([v[:3] for v in out], near)
    assert_same_positions([v[3:] for v in out], far)
    assert rec["state"] == [
        f"{S.STATE['ok']} for 3 of 5 points", S.STATE["pointing"],
        f"{S.STATE['up_epoch']} for 3 of 5 points",
        f"{S.STATE['not_removed']} for 2 of 5 points"]
    assert [n for _, n in rec["groups"]] == [3, 2]


def test_auto_never_replaces_a_named_operation_with_stations():
    lon, lat, h = _points()
    name = "ITRF2020 to NAD83(2011) (1)"
    out, rec = M.to_reference(lon, lat, h, coord_epoch=T_OBS, stations=_stations(),
                              require_operation=name, **KW)
    want, _ = T.transform_xyz(lon, lat, h, src_crs=ITRF2020, dst_crs=NAD83, coord_epoch=T_OBS,
                              require_operation=name)
    assert all(np.array_equal(a, b) for a, b in zip(out, want))
    assert rec["tiers"] == {"named_operation": 5} and rec["observed"] is None
    assert rec["groups"][0][0]["route"] == "rigid" and name in rec["groups"][0][0]["operation"]


def test_auto_between_two_plate_fixed_frames_is_the_conversion_alone():
    import pyproj
    lon, lat, h = _points()
    out, rec = M.to_reference(lon, lat, h, src_crs=NAD83,
                              dst_crs=pyproj.CRS("EPSG:6339").to_3d(), coord_epoch=T_OBS,
                              target_epoch=T_REF, stations=_stations(), epoch_basis="assumed")
    assert rec["tiers"] == {"rigid": 5} and np.isfinite(out[0]).all()
    assert ("LIDAR EPOCH ASSUMED: the reference surface is taken to be at 2010, not verified"
            in rec["state"])


def test_rigid_and_observed_choices():
    lon, lat, h = _mixed_points()
    out, rec = M.to_reference(lon, lat, h, coord_epoch=T_OBS, motion="rigid", **KW)
    want, _ = T.transform_xyz(lon, lat, h, src_crs=ITRF2020, dst_crs=NAD83, coord_epoch=T_OBS)
    assert all(np.array_equal(a, b) for a, b in zip(out, want))
    assert rec["tiers"] == {"rigid": 5} and rec["state"][0] == S.STATE["not_removed"]
    with pytest.raises(M.MotionUnavailable):
        M.to_reference(lon, lat, h, coord_epoch=T_OBS, motion="observed", stations=_stations(),
                       **KW)
    with pytest.raises(ValueError, match="motion"):
        M.to_reference(lon, lat, h, coord_epoch=T_OBS, motion="stations", **KW)


def test_row_without_an_epoch_is_nan_on_every_route():
    lon, lat, h = _points()
    ce = np.array([T_OBS, np.nan, T_OBS, T_OBS, T_OBS])
    for motion in ("auto", "rigid"):
        out, rec = M.to_reference(lon, lat, h, coord_epoch=ce, motion=motion,
                                  stations=_stations(), **KW)
        assert np.isnan(out[0][1]) and np.isfinite(np.delete(out[0], 1)).all()
        assert rec["row_tier"][1] == 0 and rec["tiers"]["not_converted"] == 1


def test_auto_stops_when_the_station_table_cannot_be_read(tmp_path, monkeypatch):
    monkeypatch.setenv("GROUNDCONTROL_CACHE_DIR", str(tmp_path))
    lon, lat, h = _points()
    with pytest.raises(M.MotionUnavailable, match="no station velocity table is cached"):
        M.to_reference(lon, lat, h, coord_epoch=T_OBS, network=False, **KW)


def test_stations_that_disagree_give_state_lines_with_counts():
    st = _stations()
    st["vel_e"] = V[0] + np.array([0.0, 0.020, -0.020, 0.010])
    st["vel_u"] = V[2] + np.array([0.0, 0.012, -0.012, 0.006])
    lon, lat, h = _points()
    _, rec = M.to_frame_at_epoch(lon, lat, h, coord_epoch=T_OBS, stations=st, **KW)
    flags = rec["motion_provenance"]["velocity_flags"]
    assert flags == {"n_rows": 5, "moved": 5, "horizontal_spread": 5, "up_spread": 5,
                     "up_epoch": 5, "wide": 0}
    assert S.STATE["spread_h"] in rec["state"] and S.STATE["spread_u"] in rec["state"]
    _, rec_f = M.to_frame_at_epoch(lon, lat, h, coord_epoch=T_OBS, stations=st,
                                   vertical="frame", **KW)
    assert S.STATE["spread_u"] not in rec_f["state"]      # the up rate was not applied
    part = S.motion_record("observed", target_epoch=T_REF, velocity_flags={
        "n_rows": 200, "horizontal_spread": 12, "up_spread": 0})
    assert f"{S.STATE['spread_h']} for 12 of 200 points" in S.residual_motion_terms(part)["state"]
    lines = S.summarize_motion_states([(part, 200), (_rec("rigid"), 100)])
    assert f"{S.STATE['spread_h']} for 12 of 300 points" in lines
    assert f"{S.STATE['ok']} for 200 of 300 points" in lines
