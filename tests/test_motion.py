"""groundcontrol.motion: points moved between coordinate epochs, then converted.

Offline. The station tables are synthetic; the frame operations are PROJ's
registered ITRF and NAD83(2011) operations, which need no grid file. The
expected values come from pyproj alone, by another route than the module's.
"""
import numpy as np
import pandas as pd
import pyproj
import pytest

from _motion_helpers import ITRF2014, ITRF2020, NAD83, _enu, _frame_rate, _moved, _pj
from groundcontrol import motion as M
from groundcontrol import motion_state as S
from groundcontrol.crs import EulerPoleModel

# station velocities come with a check of the step catalog: a synthetic one, not a download
pytestmark = pytest.mark.usefixtures("step_catalog")

LON0, LAT0 = -122.40, 37.75
TOL_M = 5e-5
#: ITRF2020 to NAD83(2011) here, m/yr: a point fixed in ITRF2020 moves this fast in NAD83
FRAME = _frame_rate(ITRF2020, NAD83, 2016.0, (LON0, LAT0, 50.0))


# not the shared table: scattered stations with a duration column and, on request, a spread
def _stations(v_enu, n=6, lon0=LON0, lat0=LAT0, frame="IGS14", spread=0.0):
    rng = np.random.default_rng(1)
    df = pd.DataFrame({
        "sta": [f"S{i:03d}" for i in range(n)],
        "lon": lon0 + rng.uniform(-0.2, 0.2, n), "lat": lat0 + rng.uniform(-0.2, 0.2, n),
        "vel_e": v_enu[0] + spread * rng.standard_normal(n),
        "vel_n": v_enu[1] + spread * rng.standard_normal(n),
        "vel_u": v_enu[2] + spread * rng.standard_normal(n),
        "duration_yr": np.linspace(1.0, 12.0, n)})
    if frame is not None:
        df.attrs["frame"] = frame
    return df


# not the shared points: scattered, each with its own epoch (the fourth value)
def _points(n=40, half_deg=0.001, seed=0):
    rng = np.random.default_rng(seed)
    return (LON0 + rng.uniform(-half_deg, half_deg, n), LAT0 + rng.uniform(-half_deg, half_deg, n),
            rng.uniform(0.0, 100.0, n), rng.uniform(2018.0, 2024.0, n))


def _max_sep(a, b):
    """Largest east, north or up difference (m) between two sets of positions."""
    return float(np.abs(_enu(*a[:3], *b[:3])).max())


V = np.array([-0.0321, 0.0145, -0.0008])      # a plate-boundary ITRF velocity, m/yr


def test_two_routes_agree():
    """Move in ITRF then convert at the target epoch == convert at each epoch, then move in
    NAD83(2011) by the residual velocity (station velocity plus the operation's rate)."""
    lon, lat, h, ce = _points()
    te = 2010.0
    out, rec = M.to_frame_at_epoch(lon, lat, h, src_crs=ITRF2020, dst_crs=NAD83, coord_epoch=ce,
                                   target_epoch=te, stations=_stations(V), vertical="station")
    rigid = _pj(ITRF2020, NAD83, lon, lat, h, ce)
    resid = V + FRAME
    want = _moved(*rigid, *(r * (te - ce) for r in resid))
    assert _max_sep(out, want) < TOL_M
    assert rec["validated"] and rec["n_moved"] == lon.size
    assert rec["moved_in"] == "source" and rec["tiers"]["observed"] == lon.size
    # the record's sensitivity is that residual velocity
    assert np.allclose(rec["target_epoch_sensitivity_mm_per_yr"], resid * 1000.0, atol=0.01)


def test_stable_plate_null():
    """Stations moving exactly with the plate-fixed frame: the result is the rigid route.
    A double count or an omitted rotation would show as about 0.2 m."""
    lon, lat, h, ce = _points()
    v = -FRAME
    assert 0.010 < np.hypot(v[0], v[1]) < 0.030     # the plate motion is centimeters per year
    out, _ = M.to_frame_at_epoch(lon, lat, h, src_crs=ITRF2020, dst_crs=NAD83, coord_epoch=ce,
                                 target_epoch=2010.0, stations=_stations(v), vertical="station")
    rigid = _pj(ITRF2020, NAD83, lon, lat, h, ce)
    assert _max_sep(out, rigid) < TOL_M


def test_sign_of_the_move():
    """A point at 2022 taken back to 2010 moves against the velocity."""
    out, rec = M.to_frame_at_epoch([LON0], [LAT0], [10.0], src_crs=ITRF2020, dst_crs=ITRF2020,
                                   coord_epoch=2022.0, target_epoch=2010.0,
                                   stations=_stations([0.03, 0.0, 0.0]))
    d = _enu(LON0, LAT0, 10.0, out[0][0], out[1][0], out[2][0])
    assert d[0] == pytest.approx(-0.36, abs=1e-4) and abs(d[1]) < 1e-4
    assert rec["displacement_m"]["e"]["median"] == pytest.approx(-0.36, abs=1e-9)
    assert rec["legs"] == {"to_motion_frame": None, "to_target": None}


def test_height_modes():
    """'frame' changes the height by the frame operation alone; 'station' adds rate x years."""
    lon, lat, h, ce = _points()
    te = 2010.0
    st = _stations(V)
    kw = dict(src_crs=ITRF2020, dst_crs=NAD83, coord_epoch=ce, target_epoch=te, stations=st)
    frame, rec_f = M.to_frame_at_epoch(lon, lat, h, vertical="frame", **kw)
    station, rec_s = M.to_frame_at_epoch(lon, lat, h, **kw)      # the default
    assert rec_s["vertical"] == "station"
    assert rec_f["vertical"] == "frame" and not rec_f["station_up_applied"]
    assert rec_s["station_up_applied"]
    assert np.allclose(station[2] - frame[2], V[2] * (te - ce), atol=TOL_M)
    # frame mode: the height is that of a point with zero up rate in ITRF
    resid = np.array([V[0], V[1], 0.0]) + FRAME
    rigid = _pj(ITRF2020, NAD83, lon, lat, h, ce)
    want = _moved(*rigid, *(r * (te - ce) for r in resid))
    assert np.abs(frame[2] - want[2]).max() < TOL_M
    assert rec_f["station_up_mm_per_yr"]["median"] == pytest.approx(V[2] * 1000.0, abs=1e-6)
    assert rec_f["displacement_m"]["u"]["max_abs"] == 0.0


def test_default_equals_the_existing_three_call_route():
    """The default reproduces fill_velocities -> propagate_epoch -> transform_points, the
    route through the table functions, up rate included."""
    import geopandas as gpd
    from groundcontrol import crs as gcrs, velocity as gvel
    lon, lat, h, ce = _points()
    st = _stations(V)
    g = gpd.GeoDataFrame({"coord_epoch": np.array(ce, float), "h": np.array(h, float)},
                         geometry=gpd.points_from_xy(lon, lat), crs=ITRF2020)
    f = gvel.fill_velocities(g, st, per_row=False)
    p = gcrs.propagate_epoch(f, target_epoch=2010.0, height_col="h")
    o = gcrs.transform_points(p, NAD83, tt=2010.0, source_crs=ITRF2020, height_col="h")
    out, rec = M.to_frame_at_epoch(lon, lat, h, src_crs=ITRF2020, dst_crs=NAD83, coord_epoch=ce,
                                   target_epoch=2010.0, stations=st)
    want = (o.geometry.x.to_numpy(), o.geometry.y.to_numpy(), o["h"].to_numpy(float))
    # two code paths: the bound is ten float64 steps of an Earth-centered coordinate
    assert _max_sep(out, want) < 1e-8
    assert rec["station_up_applied"]
    assert rec["up_spread"]["n_over_threshold"] == 0 and rec["up_spread"]["n_moved"] == len(lon)


def test_same_dynamic_frame_two_epochs():
    """One dynamic frame on both sides: the move alone, no frame leg."""
    lon, lat, h, ce = _points()
    out, rec = M.to_frame_at_epoch(lon, lat, h, src_crs=ITRF2020, dst_crs=ITRF2020,
                                   coord_epoch=ce, target_epoch=2015.0, stations=_stations(V),
                                   vertical="station")
    want = _moved(lon, lat, h, *(v * (2015.0 - ce) for v in V))
    assert _max_sep(out, want) < TOL_M
    assert rec["displacement_in_plate_fixed_frame_m"] is None


def test_plate_fixed_points_to_dynamic_target():
    """Plate-fixed source: convert at the points' epochs, then move in the target frame."""
    lon, lat, h, ce = _points()
    te = 2024.0
    out, rec = M.to_frame_at_epoch(lon, lat, h, src_crs=NAD83, dst_crs=ITRF2020, coord_epoch=ce,
                                   target_epoch=te, stations=_stations(V), vertical="station")
    mid = _pj(NAD83, ITRF2020, lon, lat, h, ce)
    want = _moved(*mid, *(v * (te - ce) for v in V))
    assert _max_sep(out, want) < TOL_M
    assert rec["moved_in"] == "target" and rec["legs"]["to_target"] is None


def test_projected_source_and_target():
    lon, lat, h, ce = _points()
    utm_itrf = pyproj.CRS.from_user_input(
        pyproj.crs.ProjectedCRS(pyproj.CRS("EPSG:32610").coordinate_operation,
                                geodetic_crs=pyproj.CRS("EPSG:9990"))).to_3d()
    to_utm = pyproj.Transformer.from_crs("EPSG:9990", utm_itrf.to_2d(), always_xy=True)
    x, y = to_utm.transform(lon, lat)
    kw = dict(coord_epoch=ce, target_epoch=2010.0, stations=_stations(V))
    ref, _ = M.to_frame_at_epoch(lon, lat, h, src_crs=ITRF2020, dst_crs=NAD83, **kw)
    out, rec = M.to_frame_at_epoch(x, y, h, src_crs=utm_itrf,
                                   dst_crs=pyproj.CRS("EPSG:6339").to_3d(), **kw)
    to_utm = pyproj.Transformer.from_crs("EPSG:6318", "EPSG:6339", always_xy=True)
    e, n = to_utm.transform(ref[0], ref[1])
    assert np.abs(out[0] - e).max() < TOL_M and np.abs(out[1] - n).max() < TOL_M
    assert np.abs(out[2] - ref[2]).max() < TOL_M
    assert rec["legs"]["to_motion_frame"] is not None


def test_zero_interval_needs_no_velocity():
    out, rec = M.to_frame_at_epoch([LON0 + 5.0], [LAT0], [0.0], src_crs=ITRF2020,
                                   dst_crs=ITRF2020, coord_epoch=2010.0, target_epoch=2010.0,
                                   stations=_stations(V))
    assert out[0][0] == LON0 + 5.0 and rec["n_moved"] == 0
    assert rec["tiers"]["no_move_needed"] == 1 and rec["steps"] is None


# ---- refusals -------------------------------------------------------------

def _far_points():
    lon, lat, h, ce = _points(n=10)
    lon = lon.copy()
    lon[:4] += 5.0                                  # 440 km from every station
    return lon, lat, h, ce


def test_rows_without_velocity_stop():
    lon, lat, h, ce = _far_points()
    with pytest.raises(M.MotionUnavailable, match="4 of 10 row") as exc:
        M.to_frame_at_epoch(lon, lat, h, src_crs=ITRF2020, dst_crs=NAD83, coord_epoch=ce,
                            target_epoch=2010.0, stations=_stations(V))
    assert exc.value.diag["rows_not_moved"]["no_velocity"] == 4
    assert exc.value.reason == "rows_not_moved"


def test_rows_without_velocity_are_nan_never_unmoved():
    lon, lat, h, ce = _far_points()
    out, rec = M.to_frame_at_epoch(lon, lat, h, src_crs=ITRF2020, dst_crs=NAD83, coord_epoch=ce,
                                   target_epoch=2010.0, stations=_stations(V), on_unmoved="nan")
    for v in out:
        assert np.isnan(v[:4]).all() and np.isfinite(v[4:]).all()
    assert rec["rows_not_moved"]["no_velocity"] == 4 and rec["n_out"] == 6
    assert rec["quality_counts"]["low_density"] == 4


def test_missing_epoch_stops_or_is_nan():
    lon, lat, h, ce = _points(n=5)
    ce = ce.copy()
    ce[0] = np.nan
    kw = dict(src_crs=ITRF2020, dst_crs=NAD83, coord_epoch=ce, target_epoch=2010.0,
              stations=_stations(V))
    with pytest.raises(M.MotionUnavailable, match="1 have no coordinate epoch"):
        M.to_frame_at_epoch(lon, lat, h, **kw)
    out, rec = M.to_frame_at_epoch(lon, lat, h, on_unmoved="nan", **kw)
    assert np.isnan(out[0][0]) and np.isfinite(out[0][1:]).all()
    assert rec["rows_not_moved"]["no_coord_epoch"] == 1


def test_nan_in_is_nan_out_and_not_a_refusal():
    lon, lat, h, ce = _points(n=5)
    lon = lon.copy()
    lon[2] = np.nan
    out, rec = M.to_frame_at_epoch(lon, lat, h, src_crs=ITRF2020, dst_crs=NAD83, coord_epoch=ce,
                                   target_epoch=2010.0, stations=_stations(V))
    assert np.isnan(out[0][2]) and rec["n_nonfinite_in"] == 1 and rec["n_out"] == 4


def test_mixed_tiers_stop_unless_accepted():
    lon, lat, h, ce = _far_points()
    pmm = EulerPoleModel(-4.0, -90.0, 0.2, name="test pole")
    kw = dict(src_crs=ITRF2020, dst_crs=NAD83, coord_epoch=ce, target_epoch=2010.0,
              stations=_stations(V), plate_model=pmm)
    with pytest.raises(M.MotionUnavailable,
                       match="6 row.*station velocity and 4 a plate model") as exc:
        M.to_frame_at_epoch(lon, lat, h, **kw)
    assert exc.value.reason == "mixed_tiers"
    out, rec = M.to_frame_at_epoch(lon, lat, h, allow_mixed_tiers=True, **kw)
    assert np.isfinite(out[0]).all()
    assert rec["tiers"] == {"observed": 6, "plate_model": 4, "no_move_needed": 0}
    assert rec["plate_model"] == "test pole"


@pytest.mark.parametrize("frame", ["NA", "na", "PA", "NA12", ""])
def test_plate_fixed_station_frame_is_refused(frame):
    lon, lat, h, ce = _points(n=3)
    with pytest.raises(M.MotionUnavailable, match="not one of"):
        M.to_frame_at_epoch(lon, lat, h, src_crs=ITRF2020, dst_crs=NAD83, coord_epoch=ce,
                            target_epoch=2010.0, stations=_stations(V, frame=None),
                            station_frame=frame)


def test_unstated_station_frame_is_refused(tmp_path):
    lon, lat, h, ce = _points(n=3)
    kw = dict(src_crs=ITRF2020, dst_crs=NAD83, coord_epoch=ce, target_epoch=2010.0)
    with pytest.raises(M.MotionUnavailable, match="no stated frame. Pass station_frame="):
        M.to_frame_at_epoch(lon, lat, h, stations=_stations(V, frame=None), **kw)
    f = tmp_path / "midas.txt"
    f.write_text("")
    with pytest.raises(M.MotionUnavailable, match="station_frame= is not stated"):
        M.to_frame_at_epoch(lon, lat, h, stations=f, **kw)


def test_two_plate_fixed_frames_are_refused():
    lon, lat, h, ce = _points(n=3)
    with pytest.raises(M.MotionUnavailable, match="neither"):
        M.to_frame_at_epoch(lon, lat, h, src_crs=NAD83, dst_crs="EPSG:6318+5703", coord_epoch=ce,
                            target_epoch=2010.0, stations=_stations(V))


def test_bad_arguments():
    lon, lat, h, ce = _points(n=3)
    kw = dict(src_crs=ITRF2020, dst_crs=NAD83, coord_epoch=ce, target_epoch=2010.0,
              stations=_stations(V))
    with pytest.raises(ValueError, match="vertical"):
        M.to_frame_at_epoch(lon, lat, h, vertical="horizontal", **kw)
    with pytest.raises(ValueError, match="on_unmoved"):
        M.to_frame_at_epoch(lon, lat, h, on_unmoved="drop", **kw)
    with pytest.raises(ValueError, match="duration_yr"):
        M.to_frame_at_epoch(lon, lat, h, min_duration_yr=3.0,
                            **{**kw, "stations": _stations(V).drop(columns="duration_yr")})


# ---- the station table: cache, offline, pin, record -----------------------

def _midas_text(v, n=5):
    rows = []
    for i in range(n):
        rows.append(" ".join([
            f"T{i:03d}", "MIDAS5", "2008.0", "2024.0", "16.0", "5000", "4900", "9000",
            f"{v[0]:.6f}", f"{v[1]:.6f}", f"{v[2]:.6f}", "0.0002", "0.0002", "0.0008",
            "0", "0", "0", "0.01", "0.01", "0.01", "0.002", "0.002", "0.006", "1",
            f"{LAT0 + 0.05 * i:.6f}", f"{LON0 + 0.05 * i:.6f}", "10.0"]))
    return "\n".join(rows) + "\n"


def test_offline_uses_the_cached_table_whatever_its_age(tmp_path, monkeypatch):
    import os
    monkeypatch.setenv("GROUNDCONTROL_CACHE_DIR", str(tmp_path))
    monkeypatch.setenv("PROJ_NETWORK", "OFF")
    lon, lat, h, ce = _points(n=4)
    kw = dict(src_crs=ITRF2020, dst_crs=NAD83, coord_epoch=ce, target_epoch=2010.0)
    with pytest.raises(M.MotionUnavailable, match="no station velocity table is cached"):
        M.to_frame_at_epoch(lon, lat, h, **kw)
    cached = tmp_path / "ngl_midas_IGS14.txt"
    cached.write_text(_midas_text(V))
    os.utime(cached, (0, 0))                        # decades old
    out, rec = M.to_frame_at_epoch(lon, lat, h, **kw)
    assert np.isfinite(out[0]).all()
    st = rec["stations"]
    assert st["source"] == "cache (network off)" and st["frame"] == "IGS14"
    assert len(st["sha256"]) == 64 and st["file_time_utc"].startswith("1970-01-01")
    assert rec["steps"]["state"] == "not modeled" and rec["steps"]["events"] is None


@pytest.mark.parametrize("cached,error,says", [
    (True, ConnectionError, "network=False"), (False, OSError, "No cached copy exists")])
def test_failed_fetch_is_a_refusal_that_says_if_a_copy_is_cached(tmp_path, monkeypatch, cached,
                                                                 error, says):
    from groundcontrol.sources import ngl
    monkeypatch.setenv("GROUNDCONTROL_CACHE_DIR", str(tmp_path))
    if cached:
        (tmp_path / "ngl_midas_IGS14.txt").write_text(_midas_text(V))

    def boom(frame, max_age_days=None):
        raise error("no route to host")

    monkeypatch.setattr(ngl, "_midas_text", boom)
    lon, lat, h, ce = _points(n=4)
    with pytest.raises(M.MotionUnavailable, match=says) as exc:
        M.to_frame_at_epoch(lon, lat, h, src_crs=ITRF2020, dst_crs=NAD83, coord_epoch=ce,
                            target_epoch=2010.0, network=True)
    # told from a missing cache, which is "station_table_missing"
    assert exc.value.reason == "station_table_fetch_failed" in M.REFUSAL_REASONS


def test_pinned_file_and_table_hashes(tmp_path):
    lon, lat, h, ce = _points(n=4)
    kw = dict(src_crs=ITRF2020, dst_crs=NAD83, coord_epoch=ce, target_epoch=2010.0)
    f1, f2 = tmp_path / "a.txt", tmp_path / "b.txt"
    f1.write_text(_midas_text(V))
    f2.write_text(_midas_text(V * 1.01))
    r1 = M.to_frame_at_epoch(lon, lat, h, stations=f1, station_frame="IGS14", **kw)[1]
    r1b = M.to_frame_at_epoch(lon, lat, h, stations=str(f1), station_frame="IGS14", **kw)[1]
    r2 = M.to_frame_at_epoch(lon, lat, h, stations=f2, station_frame="IGS14", **kw)[1]
    assert r1["stations"]["sha256"] == r1b["stations"]["sha256"] != r2["stations"]["sha256"]
    assert r1["stations"]["source"] == "file"
    t1 = M.to_frame_at_epoch(lon, lat, h, stations=_stations(V), **kw)[1]
    t2 = M.to_frame_at_epoch(lon, lat, h, stations=_stations(V * 1.01), **kw)[1]
    assert t1["stations"]["sha256"] != t2["stations"]["sha256"]
    assert t1["stations"]["source"] == "caller table"


def test_record_states_the_station_frame_term_and_the_spread():
    lon, lat, h, ce = _points()
    te = 2010.0
    st = _stations(V, n=8, spread=0.003)
    _, rec = M.to_frame_at_epoch(lon, lat, h, src_crs=ITRF2020, dst_crs=NAD83, coord_epoch=ce,
                                 target_epoch=te, stations=st, min_duration_yr=2.0)
    want = _frame_rate(ITRF2014, ITRF2020, te, (LON0, LAT0, 50.0)) * 1000.0
    got = rec["stations"]["frame_rate_omitted_mm_per_yr"]
    assert np.allclose(got, want, atol=0.01) and 0.05 < abs(got[2]) < 0.5
    assert rec["stations"]["n_in_table"] == 8 and rec["stations"]["n_after_screens"] == 7
    assert rec["stations"]["settings"]["min_duration_yr"] == 2.0
    sb = rec["spread_bound_m"]["horizontal"]
    assert 0.01 < sb["median"] < 0.2
    assert rec["quality_counts"].get("spread_warning", 0) + rec["quality_counts"].get("ok", 0) \
        == lon.size
    # IGS14 velocities in ITRF2014 itself omit nothing
    _, rec14 = M.to_frame_at_epoch(lon, lat, h, src_crs=ITRF2014, dst_crs=NAD83, coord_epoch=ce,
                                   target_epoch=te, stations=st)
    assert rec14["stations"]["frame_rate_omitted_mm_per_yr"] == [0.0, 0.0, 0.0]


def test_step_events_are_listed_not_guarded(tmp_path, monkeypatch):
    monkeypatch.setenv("GROUNDCONTROL_CACHE_DIR", str(tmp_path))
    (tmp_path / "ngl_steps.txt").write_text(
        "S000  14AUG24  2    251.189     10.793 6.0 nc72282711\n"
        "S001  14AUG24  2    251.189     30.000 6.0 nc72282711\n"
        "S001  05JAN01  2    100.000     30.000 5.5 old\n"
        "S002  16MAR01  1  Antenna_Type_Changed\n"
        "ZZZZ  19JUL06  2    800.000    388.000 7.1 ci38457511\n")
    lon, lat, h, ce = _points()
    out, rec = M.to_frame_at_epoch(lon, lat, h, src_crs=ITRF2020, dst_crs=NAD83, coord_epoch=ce,
                                   target_epoch=2010.0, stations=_stations(V), network=False)
    s = rec["steps"]
    assert np.isfinite(out[0]).all() and rec["n_moved"] == lon.size      # moved all the same
    assert s["state"] == "not modeled" and s["n_stations_with_event"] == 2
    assert s["events"] == [{"event_id": "nc72282711", "date": "2014-08-24", "magnitude": 6.0,
                            "nearest_station_to_epicenter_km": 10.793, "n_stations": 2,
                            "rough_size_mm": pytest.approx(215.633, abs=1e-3),
                            "over_threshold": True}]
    assert rec["motion_provenance"]["step_events"] == 1
    assert any(line.startswith(S.STATE["steps"]) for line in rec["state"])
