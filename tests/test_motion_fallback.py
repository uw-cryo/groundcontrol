"""The order of fallbacks for rows with too few stations nearby: a wider station search,
then a plate model, then the conversion at the row's own epoch. Expected positions come
from the ECEF move and the bare pyproj conversion of _motion_helpers."""
import numpy as np
import pandas as pd
import pyproj
import pytest

from _motion_helpers import (ITRF2014, ITRF2020, LAT0, LON0, NAD83, V, Plate, _err_rows, _moved,
                             _pj, _stations, assert_same_positions)
from groundcontrol import crs as C
from groundcontrol import motion as M
from groundcontrol import motion_state as S
from groundcontrol import transform as T

# station velocities come with a check of the step catalog: a synthetic one, not a download
pytestmark = pytest.mark.usefixtures("step_catalog")

TE = 2010.0
KW = dict(src_crs=ITRF2014, dst_crs=NAD83, target_epoch=TE)
# rows near the stations, about 130 km east of them, and about 900 km east (not the shared FAR)
NEAR = (np.array([LON0, LON0 + 0.02]), np.array([LAT0, LAT0 + 0.01]), np.array([10.0, 20.0]))
MID = (np.array([LON0 + 1.5, LON0 + 1.52]), np.array([LAT0, LAT0 + 0.01]), np.array([30.0, 40.0]))
FAR = (np.array([LON0 + 10.0, LON0 + 10.1]), np.array([LAT0, LAT0]), np.array([50.0, 60.0]))
ALL = tuple(np.concatenate(parts) for parts in zip(NEAR, MID, FAR))
CE = np.array([2022.0, 2021.0, 2020.0, 2019.0, 2018.0, 2017.0])


def _by_station(lon, lat, h, ce):
    dt = TE - ce
    return _pj(ITRF2014, NAD83, *_moved(lon, lat, h, V[0] * dt, V[1] * dt, V[2] * dt), TE)


def _rigid(lon, lat, h, ce):
    return _pj(ITRF2014, NAD83, lon, lat, h, ce)


def test_distances_are_what_the_cases_assume():
    geod = pyproj.Geod(ellps="GRS80")
    st = _stations()
    for pts, lo, hi in ((MID, 75.0, 200.0), (FAR, 200.0, 1e9)):
        d = [geod.inv(np.full(len(st), x), np.full(len(st), y), st.lon.values, st.lat.values)[2]
             / 1e3 for x, y in zip(pts[0], pts[1])]
        assert lo < np.min(d) and np.sort(d[0])[2] < hi      # the third nearest is inside hi


def test_without_the_wide_search_rows_past_the_radius_go_to_the_next_route():
    got, rec = M.to_reference(*ALL, coord_epoch=CE, stations=_stations(), wide_radius_km=None,
                              **KW)
    assert rec["tiers"] == {"stations": 2, "rigid": 4} and not rec["wide_search_by_default"]
    assert _err_rows(got, _by_station(*ALL, CE))[:2].max() < 1e-4
    assert _err_rows(got, _rigid(*ALL, CE))[2:].max() < 1e-6
    assert "observed_wide" not in rec["observed"]["tiers"]
    assert not any(line.startswith(S.STATE["wide"]) for line in rec["state"])


def test_auto_searches_200_km_by_default_and_the_strict_entry_does_not():
    by_default = M.to_reference(*ALL, coord_epoch=CE, stations=_stations(), **KW)
    named = M.to_reference(*ALL, coord_epoch=CE, stations=_stations(), wide_radius_km=200.0, **KW)
    assert M.AUTO_WIDE_RADIUS_KM == 200.0
    assert by_default[1]["wide_search_by_default"] and not named[1]["wide_search_by_default"]
    assert all(np.array_equal(a, b) for a, b in zip(by_default[0], named[0]))
    assert by_default[1]["tiers"] == named[1]["tiers"]
    # a first radius at or past 200 km leaves no wider default
    _, rec = M.to_reference(*ALL, coord_epoch=CE, stations=_stations(), radius_km=250.0, **KW)
    assert not rec["wide_search_by_default"] and rec["observed"]["wide_search"] is None
    _, strict = M.to_frame_at_epoch(*NEAR, coord_epoch=2022.0, stations=_stations(), **KW)
    assert strict["wide_search"] is None
    _, obs = M.to_reference(*NEAR, coord_epoch=2022.0, stations=_stations(), motion="observed",
                            **KW)
    assert not obs["wide_search_by_default"] and obs["observed"]["wide_search"] is None


def test_wide_search_fills_rows_the_first_radius_left_empty():
    got, rec = M.to_reference(*ALL, coord_epoch=CE, stations=_stations(), **KW)
    assert rec["tiers"] == {"stations": 2, "stations_wide": 2, "rigid": 2}
    err = _err_rows(got, _by_station(*ALL, CE))
    assert err[:4].max() < 1e-4                        # near and middle rows: station route
    assert _err_rows(got, _rigid(*ALL, CE))[4:].max() < 1e-6  # far rows: their own epoch
    obs = rec["observed"]
    assert obs["tiers"]["observed"] == 2 and obs["tiers"]["observed_wide"] == 2
    assert sum(obs["tiers"].values()) == obs["n_out"] == 4
    assert list(rec["row_tier"]) == [1, 1, 6, 6, 3, 3]
    assert f"{S.STATE['wide']} for 2 of 6 points" in rec["state"]
    assert f"{S.STATE['ok']} for 4 of 6 points" in rec["state"]
    g = rec["groups"][0][0]
    assert g["velocity_flags"]["wide"] == 2 and g["velocity_flags"]["n_rows"] == 4
    assert g["velocity_source"]["selection"]["wide_radius_km"] == 200.0
    assert obs["stations"]["settings"]["wide_radius_km"] == 200.0
    # rows the first radius serves are not touched by the wide search
    plain, _ = M.to_reference(*ALL, coord_epoch=CE, stations=_stations(), **KW)
    for a, b in zip(got, plain):
        assert np.array_equal(a[:2], b[:2]) and np.array_equal(a[4:], b[4:])


def test_then_the_plate_model_then_the_rows_own_epoch():
    class East:
        name = "east only"

        def velocity_enu(self, lon, lat, h=0.0):
            lon = np.asarray(lon, float)
            ve = np.where(lon > LON0 + 10.05, np.nan, 0.011)   # no model for the last row
            return ve, np.zeros(lon.shape), np.zeros(lon.shape)

    got, rec = M.to_reference(*ALL, coord_epoch=CE, stations=_stations(), wide_radius_km=200.0,
                              plate_model=East(), **KW)
    assert rec["tiers"] == {"stations": 2, "stations_wide": 2, "plate_model": 1, "rigid": 1}
    assert list(rec["row_tier"]) == [1, 1, 6, 6, 2, 3]
    dt = TE - CE[4]
    want = _pj(ITRF2014, NAD83, *_moved(ALL[0][4:5], ALL[1][4:5], ALL[2][4:5], 0.011 * dt, 0.0,
                                        0.0), TE)
    assert _err_rows([v[4:5] for v in got], want).max() < 1e-4
    assert _err_rows([v[5:] for v in got], _rigid(*(v[5:] for v in ALL), CE[5:])).max() < 1e-6
    assert np.isfinite(got[0]).all()                   # every row came back by some route
    assert f"{S.STATE['not_removed']} for 2 of 6 points" in rec["state"]


def test_the_named_plate_model_is_the_bundled_itrf2020_one():
    lon, lat, h = FAR
    got, rec = M.to_frame_at_epoch(lon, lat, h, coord_epoch=2020.0, stations=_stations(),
                                   plate_model="itrf2020", **KW)
    ve, vn, vu = C.ITRF2020PMM(None).velocity_enu(lon, lat, h)
    assert np.isfinite(ve).all()
    dt = TE - 2020.0
    want = _pj(ITRF2014, NAD83, *_moved(lon, lat, h, ve * dt, vn * dt, vu * dt), TE)
    assert _err_rows(got, want).max() < 1e-4
    assert rec["tiers"]["plate_model"] == 2 and rec["plate_model"].startswith("ITRF2020-PMM")
    with pytest.raises(ValueError, match="one of"):
        M.to_frame_at_epoch(lon, lat, h, coord_epoch=2020.0, stations=_stations(),
                            plate_model="nuvel", **KW)


def test_wide_radius_must_be_wider_and_is_off_in_the_strict_entry_by_default():
    with pytest.raises(ValueError, match="larger than"):
        M.to_frame_at_epoch(*NEAR, coord_epoch=2022.0, stations=_stations(), wide_radius_km=50.0,
                            **KW)
    with pytest.raises(M.MotionUnavailable) as exc:
        M.to_frame_at_epoch(*ALL, coord_epoch=CE, stations=_stations(), **KW)
    assert exc.value.reason == "rows_not_moved"
    with pytest.raises(M.MotionUnavailable):            # the far rows still have no route here
        M.to_frame_at_epoch(*ALL, coord_epoch=CE, stations=_stations(), wide_radius_km=200.0,
                            **KW)


def test_dated_row_at_the_target_epoch_with_no_stations_takes_the_next_route():
    # its east and north need no move, but its height needs a station up rate that is not
    # there, so it is not a station row: the rigid route converts it as given, term included
    lon, lat, h = FAR
    term = (np.full(2, 0.1), np.full(2, -0.2))
    src = {k: "x" for k in M.CORRECTION_MOTION_SOURCE_KEYS}
    src.update(reference_epoch=TE, up_usable=False)
    got, rec = M.to_reference(lon, lat, h, coord_epoch=TE, stations=_stations(),
                              survey_epoch=2016.0, correction="table",
                              correction_motion="crossing_average", correction_motion_enu=term,
                              correction_motion_source=src, **KW)
    assert rec["tiers"] == {"rigid": 2}
    assert _err_rows(got, _rigid(lon, lat, h, np.full(2, TE))).max() < 1e-6
    assert rec["observed"]["correction_motion_removed"]["n_rows"] == 0
    assert not any(line.startswith(S.STATE["ok"]) for line in rec["state"])


def test_wide_search_is_not_used_where_its_stations_disagree():
    st = _stations()
    odd = st.iloc[[0]].copy()               # one station moving 1 m/yr among the others
    odd["sta"] = "ODD1"
    odd["lon"] = st.lon.mean() + 0.01
    odd["vel_e"] = 1.0
    bad = pd.concat([st, odd], ignore_index=True)
    got, rec = M.to_reference(*MID, coord_epoch=2020.0, stations=bad, wide_radius_km=200.0,
                              spread_threshold_mm_yr=4.0, **KW)
    ws = rec["observed"]["wide_search"]
    assert rec["tiers"] == {"rigid": 2} and ws["n_rows"] == 0
    assert ws["n_rows_stations_disagree"] == 2
    assert _err_rows(got, _rigid(*MID, np.full(2, 2020.0))).max() < 1e-6
    _, plain = M.to_reference(*MID, coord_epoch=2020.0, stations=_stations(),
                              wide_radius_km=200.0, **KW)
    assert plain["observed"]["wide_search"] == {
        "radius_km": 200.0, "n_rows": 2, "n_rows_stations_disagree": 0,
        "note": plain["observed"]["wide_search"]["note"]}


def test_far_stations_count_for_the_earthquake_line_only_when_a_row_used_them():
    # stations around the middle rows only, plus the usual ones around the near rows
    st = _stations()
    far = st.copy()
    far["lon"] = far["lon"] + 1.5
    far["sta"] = ["W" + str(i).zfill(3) for i in range(len(far))]
    both = pd.concat([st, far], ignore_index=True)
    _, plain = M.to_frame_at_epoch(*NEAR, coord_epoch=2022.0, stations=both, **KW)
    _, wide = M.to_frame_at_epoch(*NEAR, coord_epoch=2022.0, stations=both,
                                  wide_radius_km=200.0, **KW)
    assert wide["tiers"]["observed_wide"] == 0
    assert wide["stations"]["n_in_range"] == plain["stations"]["n_in_range"] == len(st)
    assert wide["state"] == plain["state"]


def test_a_wide_and_plate_mix_is_refused_like_a_station_and_plate_mix():
    lon, lat, h = (np.concatenate([a, b]) for a, b in zip(MID, FAR))
    with pytest.raises(M.MotionUnavailable) as exc:
        M.to_frame_at_epoch(lon, lat, h, coord_epoch=2020.0, stations=_stations(),
                            wide_radius_km=200.0, plate_model="itrf2020", **KW)
    assert exc.value.reason == "mixed_tiers"


def test_one_far_station_is_not_a_disagreement():
    st = _stations().iloc[[0]]
    got, rec = M.to_frame_at_epoch(*MID, coord_epoch=2020.0, stations=st, min_stations=1,
                                   wide_radius_km=200.0, **KW)
    assert rec["wide_search"]["n_rows"] == 2
    assert rec["wide_search"]["n_rows_stations_disagree"] == 0
    assert _err_rows(got, _by_station(*MID, np.full(2, 2020.0))).max() < 1e-4


def test_auto_takes_the_bundled_plate_model_for_a_global_target():
    lon, lat, h = (np.concatenate([a, b]) for a, b in zip(NEAR, FAR))
    ce = np.array([2022.0, 2021.0, 2020.0, 2019.0])
    kw = dict(src_crs=NAD83, dst_crs=ITRF2014, coord_epoch=ce, target_epoch=TE,
              stations=_stations())
    got, rec = M.to_reference(lon, lat, h, **kw)
    assert rec["tiers"] == {"stations": 2, "plate_model": 2} and rec["plate_model_by_default"]
    # truth for the far rows: to ITRF2014 at their own epochs, then back by the plate velocity
    flon, flat, fh = _pj(NAD83, ITRF2014, *FAR, ce[2:])
    ve, vn, vu = C.ITRF2020PMM(None).velocity_enu(flon, flat, fh)
    dt = TE - ce[2:]
    want = _moved(flon, flat, fh, ve * dt, vn * dt, vu * dt)
    assert _err_rows([v[2:] for v in got], want).max() < 1e-4
    assert np.hypot(ve, vn).min() > 0.010                # the plate moves over 1 cm/yr here
    assert not any(line.startswith(S.STATE["plate_none"]) for line in rec["state"])
    # saying none leaves those rows at their own epochs, with the line
    off, rec0 = M.to_reference(lon, lat, h, plate_model=None, **kw)
    assert rec0["tiers"] == {"stations": 2, "rigid": 2} and not rec0["plate_model_by_default"]
    assert _err_rows([v[2:] for v in off], (flon, flat, fh)).max() < 1e-6
    assert f"{S.STATE['plate_none']} for 2 of 4 points" in rec0["state"]
    assert _err_rows([v[2:] for v in got], [v[2:] for v in off]).min() > 0.1
    # naming it gives the same coordinates as the default
    named, rec1 = M.to_reference(lon, lat, h, plate_model="itrf2020", **kw)
    assert all(np.array_equal(a, b) for a, b in zip(got, named))
    assert not rec1["plate_model_by_default"]
    merged = M.merge_records([rec, rec1])
    assert merged["plate_model_by_default"] and merged["tiers"]["plate_model"] == 4
    assert not M.merge_records([rec1, rec1])["plate_model_by_default"]


def test_rows_without_stations_take_the_plate_model_with_a_term_too():
    # the term holds motion inside the plate; the plate's own motion is still owed
    lon, lat, h = (np.concatenate([a, b]) for a, b in zip(NEAR, FAR))
    kw = dict(src_crs=NAD83, dst_crs=ITRF2014, coord_epoch=2020.0, target_epoch=TE,
              stations=_stations(), correction="table")
    src = {k: "x" for k in M.CORRECTION_MOTION_SOURCE_KEYS}
    src.update(reference_epoch=TE, up_usable=False)
    term = (np.full(4, 0.1), np.full(4, -0.2))
    plain, _ = M.to_reference(lon, lat, h, **{k: v for k, v in kw.items() if k != "correction"})
    got, rec = M.to_reference(lon, lat, h, correction_motion="crossing_average",
                              correction_motion_enu=term, correction_motion_source=src, **kw)
    assert rec["tiers"] == {"stations": 2, "plate_model": 2}
    assert rec["plate_model_by_default"] and rec["station_route_skipped"] is None
    assert_same_positions([v[2:] for v in got], [v[2:] for v in plain])
    off, rec = M.to_reference(lon, lat, h, correction_motion="crossing_average",
                              correction_motion_enu=term, correction_motion_source=src,
                              plate_model=None, **kw)
    assert rec["tiers"] == {"stations": 2, "rigid": 2}
    assert f"{S.STATE['plate_none']} for 2 of 4 points" in rec["state"]
    _, rec = M.to_reference(lon, lat, h, correction_motion="none", **kw)
    assert rec["plate_model_by_default"] and rec["tiers"]["plate_model"] == 2


def test_auto_adds_no_plate_model_for_a_target_that_moves_with_the_plate():
    got, rec = M.to_reference(*ALL, coord_epoch=CE, stations=_stations(), **KW)   # to NAD83
    assert rec["tiers"] == {"stations": 2, "stations_wide": 2, "rigid": 2}
    assert not rec["plate_model_by_default"]
    _, strict = M.to_frame_at_epoch(*NEAR, coord_epoch=2022.0, stations=_stations(),
                                    src_crs=NAD83, dst_crs=ITRF2014, target_epoch=TE)
    assert strict["plate_model"] is None                 # the strict entry has no default
    _, obs = M.to_reference(*NEAR, coord_epoch=2022.0, stations=_stations(), src_crs=NAD83,
                            dst_crs=ITRF2014, target_epoch=TE, motion="observed")
    assert obs["observed"]["plate_model"] is None and not obs["plate_model_by_default"]


def test_auto_does_not_add_a_station_velocity_to_a_correction_that_holds_motion():
    # no per-row term to take out first: the station route would remove motion twice
    lon, lat, h = (np.concatenate([a, b]) for a, b in zip(NEAR, FAR))
    kw = dict(src_crs=ITRF2014, dst_crs=NAD83, coord_epoch=2020.0, target_epoch=TE,
              stations=_stations(), correction="table")
    rigid, _ = M.to_reference(lon, lat, h, motion="rigid", **{k: v for k, v in kw.items()
                                                              if k != "stations"})
    moved, base = M.to_reference(lon, lat, h, correction_motion="none", **kw)
    assert base["station_route_skipped"] is None and base["tiers"]["stations"] == 2
    assert not np.allclose(moved[0][:2], rigid[0][:2], rtol=0, atol=1e-9)
    # a statement about up, or plate_model=None, does not bring the station route back
    for extra in ({}, dict(correction_motion_up="none"), dict(plate_model=None)):
        got, rec = M.to_reference(lon, lat, h, correction_motion="crossing_average", **kw,
                                  **extra)
        assert rec["tiers"] == {"rigid": 4}, extra
        assert all(np.array_equal(a, b) for a, b in zip(got, rigid))
        assert rec["station_route_skipped"] == "correction_holds_motion"
        assert rec["observed"] is None and not rec["wide_search_by_default"]
        assert S.STATE["partly_removed"] in rec["state"]
        assert not any("COUNTED TWICE" in line for line in rec["state"])
    # the table is not read, so one that is not there does not stop the call
    _, rec = M.to_reference(lon, lat, h, correction_motion="crossing_average",
                            **{**kw, "stations": "/nonexistent/stations.csv"})
    assert rec["tiers"] == {"rigid": 4}
    # the strict entry is the caller's own choice and says what it did
    _, rec = M.to_reference(lon[:2], lat[:2], h[:2], motion="observed",
                            correction_motion="crossing_average", **kw)
    assert rec["tiers"] == {"stations": 2} and S.STATE["counted_twice"] in rec["state"]
    with pytest.raises(ValueError, match="holds motion"):
        M.to_reference(lon, lat, h, correction_motion="crossing_average", survey_epoch=2015.0,
                       **kw)


def test_auto_refuses_a_correction_whose_motion_is_not_stated():
    lon, lat, h = NEAR
    for dst in (NAD83, ITRF2020):
        kw = dict(src_crs=ITRF2014, dst_crs=dst, coord_epoch=2020.0, target_epoch=TE,
                  stations=_stations(), correction="table")
        for held in ("unknown", None):
            with pytest.raises(M.MotionUnavailable) as err:
                M.to_reference(lon, lat, h, correction_motion=held, **kw)
            assert err.value.reason == "correction_motion_not_stated", (dst, held)
            # a route the caller chose is the caller's, with the line that says so
            for own in ("rigid", "observed"):
                _, rec = M.to_reference(lon, lat, h, correction_motion=held, motion=own, **kw)
                assert S.STATE["unknown"] in rec["state"], (dst, held, own)
    # where 'auto' has no choice to make, or no row to convert, it does not refuse
    nan = np.full(2, np.nan)
    _, rec = M.to_reference(nan, nan, nan, src_crs=ITRF2014, dst_crs=NAD83, coord_epoch=2020.0,
                            target_epoch=TE, stations=_stations(), correction="table")
    assert rec["n_out"] == 0
    _, rec = M.to_reference(lon, lat, h, src_crs=ITRF2014, dst_crs=NAD83, coord_epoch=2020.0,
                            target_epoch=None, correction="table")
    assert rec["tiers"] == {"rigid": 2}


def test_into_a_global_frame_a_held_correction_takes_the_plate_model_for_every_row():
    # the plate's motion is removed by the model and the motion inside the plate stays as
    # the correction left it: no station velocity on top, no plate motion left in
    lon, lat, h = (np.concatenate([a, b]) for a, b in zip(NEAR, FAR))
    kw = dict(src_crs=NAD83, dst_crs=ITRF2014, coord_epoch=2020.0, target_epoch=TE,
              stations=_stations(), correction="table", correction_motion="crossing_average")
    none = _stations().iloc[:0]
    none.attrs["frame"] = "IGS14"
    want, _ = M.to_frame_at_epoch(lon, lat, h, plate_model="itrf2020",
                                  **{**kw, "stations": none})
    stations, _ = M.to_reference(lon, lat, h, **{**kw, "correction": None,
                                                 "correction_motion": None})
    rigid, _ = M.to_reference(lon, lat, h, motion="rigid",
                              **{k: v for k, v in kw.items() if k != "stations"})
    for extra, by_default in (({}, True), (dict(correction_motion_up="none"), True),
                              (dict(plate_model="itrf2020"), False)):
        got, rec = M.to_reference(lon, lat, h, **kw, **extra)
        assert rec["tiers"] == {"plate_model": 4}, extra
        assert all(np.array_equal(a, b) for a, b in zip(got, want))
        assert rec["station_route_skipped"] == "correction_holds_motion"
        assert rec["plate_model_by_default"] is by_default
        assert not rec["wide_search_by_default"]
        assert rec["state"][0] == S.STATE["partly_removed"]
        assert not any("COUNTED TWICE" in line or "PLATE MOTION" in line
                       for line in rec["state"])
    assert not np.allclose(want[0][:2], stations[0][:2], rtol=0, atol=1e-9)   # no stations
    assert not np.allclose(want[0], rigid[0], rtol=0, atol=1e-7)             # plate moved
    # a named plate model does the same into a frame that moves with the plate
    kw2 = {**kw, "src_crs": ITRF2014, "dst_crs": NAD83}
    got, rec = M.to_reference(lon, lat, h, plate_model="itrf2020", **kw2)
    assert rec["tiers"] == {"plate_model": 4} and not rec["plate_model_by_default"]
    # the caller who turns the plate model off gets the conversion at the row's own epoch
    got, rec = M.to_reference(lon, lat, h, plate_model=None, **kw)
    assert rec["tiers"] == {"rigid": 4}
    assert all(np.array_equal(a, b) for a, b in zip(got, rigid))
    assert any(line.startswith(S.STATE["plate_none"]) for line in rec["state"])
    with pytest.raises(ValueError, match="holds motion"):
        M.to_reference(lon, lat, h, survey_epoch=2015.0, **kw)
    # the record does not read as if a station table was used, and a screen on stations
    # that are not used does not stop the call
    st = _stations()
    st["duration_yr"] = 10.0
    again, rec = M.to_reference(lon, lat, h, min_duration_yr=5.0, **{**kw, "stations": st})
    assert all(np.array_equal(a, b) for a, b in zip(again, want))
    assert rec["observed"]["stations"]["sha256"] is None
    assert rec["observed"]["stations"]["source"].startswith("none")
    assert rec["observed"]["station_up_applied"] is False
    assert M.merge_records([rec, rec])["stations_sha256"] == []


def test_a_row_already_at_the_target_epoch_is_not_counted_twice():
    lon, lat, h = NEAR
    kw = dict(src_crs=ITRF2014, dst_crs=NAD83, target_epoch=TE, stations=_stations(),
              correction="table", correction_motion="crossing_average", motion="observed")
    _, rec = M.to_reference(lon, lat, h, coord_epoch=np.array([2020.0, TE]), **kw)
    assert rec["tiers"] == {"stations": 1, "no_move_needed": 1}
    assert f"{S.STATE['counted_twice']} for 1 of 2 points" in rec["state"]
    assert f"{S.STATE['partly_removed']} for 1 of 2 points" in rec["state"]
    _, rec = M.to_reference(lon, lat, h, coord_epoch=TE, **kw)
    assert not any("COUNTED TWICE" in line for line in rec["state"])


def test_auto_takes_the_rigid_route_for_a_frame_the_stations_cannot_serve():
    if not T._is_dynamic(pyproj.CRS("EPSG:8403")):
        pytest.skip("this PROJ database states ETRF2014 as a static frame, which is converted "
                    "as any plate-fixed frame")
    kw = dict(src_crs="EPSG:8403", dst_crs="EPSG:7931", coord_epoch=2020.0, target_epoch=2015.0)
    p = ([10.0], [50.0], [100.0])                        # ETRF2014 to ETRF2000
    rigid, _ = M.to_reference(*p, motion="rigid", **kw)
    got, rec = M.to_reference(*p, stations=_stations(), **kw)
    assert rec["tiers"] == {"rigid": 1}
    assert all(np.array_equal(a, b) for a, b in zip(got, rigid))
    assert rec["station_route_skipped"] == "frame_not_supported"
    assert not rec["plate_model_by_default"] and not rec["wide_search_by_default"]
    assert any(line.startswith("MOTION NOT REMOVED") for line in rec["state"])
    for extra in (dict(motion="observed"), dict(survey_epoch=2015.0),
                  dict(plate_model="itrf2020"),
                  dict(dst_crs=ITRF2014),               # a global target keeps plate motion
                  dict(src_crs="EPSG:9379"),            # IGb14: PROJ has no conversion either
                  dict(src_crs="EPSG:9379", correction="t",
                       correction_motion="crossing_average"),
                  # a held correction does not turn the refusal into a global frame off
                  dict(dst_crs=ITRF2014, correction="t", correction_motion="crossing_average"),
                  dict(dst_crs=ITRF2014, correction="t", correction_motion="crossing_average",
                       plate_model=None)):
        with pytest.raises(M.MotionUnavailable) as err:
            M.to_reference(*p, stations=_stations(), **{**kw, **extra})
        assert err.value.reason == "frame_not_supported", extra


def test_merged_chunks_that_differ_in_the_skipped_route_say_so():
    lon, lat, h = NEAR
    kw = dict(src_crs=ITRF2014, dst_crs=NAD83, coord_epoch=2020.0, target_epoch=TE,
              stations=_stations(), correction="table", correction_motion="crossing_average")
    _, a = M.to_reference(lon, lat, h, **kw)
    _, b = M.to_reference(lon, lat, h, motion="observed", **kw)
    assert M.merge_records([a, a])["station_route_skipped"] == "correction_holds_motion"
    assert M.merge_records([b, b])["station_route_skipped"] is None
    b["motion"] = "auto"                 # as if one chunk had carried a term
    for pair in ([a, b], [b, a]):
        merged = M.merge_records(pair)
        assert merged["station_route_skipped"] == ["correction_holds_motion"]
        again = M.merge_records([merged, a])            # a merged record merges again
        assert again["station_route_skipped"] == ["correction_holds_motion"]


# Point Reyes, Monterey and the Los Angeles coast lie on the Pacific plate; Reno and Denver
# on North America
PACIFIC = (np.array([-122.95, -121.95, -118.45]), np.array([38.05, 36.55, 33.85]),
           np.array([10.0, 20.0, 30.0]))
INLAND = (np.array([-119.8, -105.0]), np.array([39.5, 39.7]), np.array([1400.0, 1600.0]))
HELD = dict(correction="table", correction_motion="crossing_average")


def _none_table():
    none = _stations().iloc[:0]
    none.attrs["frame"] = "IGS14"
    return none


@pytest.mark.parametrize("code, mid, plate", [
    ("EPSG:6319", (-100.0, 40.0, 0.0), "NOAM"), ("EPSG:6319", (-122.3, 47.6, 0.0), "NOAM"),
    ("EPSG:6319", (-155.0, 19.5, 0.0), "NOAM"),          # the frame's plate, not the point's
    ("EPSG:6322", (-155.0, 19.5, 0.0), "PCFC"), ("EPSG:7843", (135.0, -25.0, 0.0), "AUST"),
    ("EPSG:7931", (10.0, 50.0, 0.0), "EURA"), ("EPSG:7912", (-100.0, 40.0, 0.0), None)])
def test_the_plate_a_frame_moves_with_is_measured(code, mid, plate):
    assert M._frame_plate(pyproj.CRS(code), mid, 2015.0) == plate


def test_a_held_correction_takes_one_plate_for_every_row():
    # the correction's average is of motion relative to the frame it was solved against, so
    # the model removes that frame's plate, for rows on the Pacific side too
    lon, lat, h = (np.concatenate([a, b]) for a, b in zip(PACIFIC, INLAND))
    kw = dict(src_crs=NAD83, dst_crs=ITRF2014, coord_epoch=2020.0, target_epoch=TE)
    want, _ = M.to_frame_at_epoch(lon, lat, h, stations=_none_table(),
                                  plate_model=C.ITRF2020PMM("NOAM"), **kw)
    per_row, _ = M.to_frame_at_epoch(lon, lat, h, stations=_none_table(),
                                     plate_model="itrf2020", **kw)
    for extra in ({}, dict(plate_model="itrf2020"), dict(correction_reference="NOAM"),
                  dict(correction_reference=NAD83)):
        got, rec = M.to_reference(lon, lat, h, stations=_stations(), **kw, **HELD, **extra)
        assert rec["tiers"] == {"plate_model": 5}, extra
        assert all(np.array_equal(a, b) for a, b in zip(got, want))
        assert rec["reference_plate"] == "NOAM"
        assert f"{S.STATE['other_plate']} for 3 of 5 points" in rec["state"]
        assert rec["state"][0] == S.STATE["partly_removed"]
    # the plate under each row would take the Pacific side's own motion out a second time
    d = _err_rows(per_row, want)
    assert (d[:3] > 0.3).all() and (d[3:] < 1e-6).all()
    assert rec["correction_reference"] == NAD83
    merged = M.merge_records([rec, rec])
    assert f"{S.STATE['other_plate']} for 6 of 10 points" in merged["state"]
    assert merged["reference_plate"] == "NOAM" and merged["correction_reference"] == NAD83
    # a model object of the caller's own is used as given, with no plate named
    got, rec = M.to_reference(lon, lat, h, stations=_stations(), plate_model=Plate(), **kw,
                              **HELD)
    assert rec["reference_plate"] is None
    assert not any(line.startswith("OTHER PLATE") for line in rec["state"])


def test_the_rigid_route_names_rows_off_the_reference_plate_too():
    lon, lat, h = (np.concatenate([a, b]) for a, b in zip(PACIFIC, INLAND))
    kw = dict(src_crs=ITRF2014, dst_crs=NAD83, coord_epoch=2020.0, target_epoch=TE)
    rigid, _ = M.to_reference(lon, lat, h, motion="rigid", **kw)
    got, rec = M.to_reference(lon, lat, h, stations=_stations(), **kw, **HELD)
    assert rec["tiers"] == {"rigid": 5} and rec["reference_plate"] == "NOAM"
    assert all(np.array_equal(a, b) for a, b in zip(got, rigid))
    assert f"{S.STATE['other_plate']} for 3 of 5 points" in rec["state"]
    # a correction solved against another plate's frame: that plate's model, not the target's
    got, rec = M.to_reference(lon, lat, h, stations=_stations(), correction_reference="PCFC",
                              **kw, **HELD)
    assert rec["tiers"] == {"plate_model": 5} and rec["reference_plate"] == "PCFC"
    assert f"{S.STATE['other_plate']} for 2 of 5 points" in rec["state"]
    assert not np.allclose(got[0], rigid[0], rtol=0, atol=1e-7)
    # no correction, or one that holds no motion: no reference plate and no line
    _, rec = M.to_reference(lon, lat, h, stations=_stations(), **kw)
    assert rec["reference_plate"] is None
    assert not any(line.startswith("OTHER PLATE") for line in rec["state"])


def test_between_two_global_frames_the_reference_of_a_held_correction_is_stated():
    lon, lat, h = INLAND
    kw = dict(src_crs=ITRF2020, dst_crs=ITRF2014, coord_epoch=2020.0, target_epoch=TE,
              stations=_stations())
    with pytest.raises(M.MotionUnavailable) as err:
        M.to_reference(lon, lat, h, **kw, **HELD)
    assert err.value.reason == "correction_reference_not_stated"
    want, _ = M.to_frame_at_epoch(lon, lat, h, plate_model=C.ITRF2020PMM("NOAM"),
                                  **{**kw, "stations": _none_table()})
    for ref in ("NOAM", "noam", NAD83):
        got, rec = M.to_reference(lon, lat, h, correction_reference=ref, **kw, **HELD)
        assert rec["tiers"] == {"plate_model": 2} and rec["reference_plate"] == "NOAM"
        assert all(np.array_equal(a, b) for a, b in zip(got, want))
    # a correction solved against a global frame holds the plate's motion too: no route
    with pytest.raises(M.MotionUnavailable) as err:
        M.to_reference(lon, lat, h, correction_reference=ITRF2014, **kw, **HELD)
    assert err.value.reason == "correction_reference"
    # the caller's own route still runs
    _, rec = M.to_reference(lon, lat, h, motion="rigid", **kw, **HELD)
    assert rec["tiers"] == {"rigid": 2} and rec["reference_plate"] is None
    with pytest.raises(ValueError, match="no correction is named"):
        M.to_reference(lon, lat, h, correction_reference="NOAM", **kw)


def test_nad83_2011_is_north_america_where_the_next_plate_is_as_near():
    # northern New England: the frame's own rate is as far from the model's North America
    # pole as from the next plate's
    lon, lat, h = np.array([-68.8, -72.6]), np.array([44.8, 44.3]), np.array([50.0, 150.0])
    assert M._frame_plate(pyproj.CRS(NAD83), (-68.8, 44.8, 50.0), 2015.0) == "NOAM"
    kw = dict(coord_epoch=2020.0, target_epoch=TE, stations=_stations(), **HELD)
    _, rec = M.to_reference(lon, lat, h, src_crs=NAD83, dst_crs=ITRF2014, **kw)
    assert rec["tiers"] == {"plate_model": 2} and rec["reference_plate"] == "NOAM"
    _, rec = M.to_reference(lon, lat, h, src_crs=ITRF2014, dst_crs=NAD83, **kw)
    assert rec["tiers"] == {"rigid": 2} and rec["reference_plate"] == "NOAM"


def test_the_reference_of_a_correction_is_read_only_where_it_is_used():
    lon, lat, h = INLAND
    kw = dict(src_crs=NAD83, dst_crs=ITRF2014, coord_epoch=2020.0, target_epoch=TE)
    # a route of the caller's own, a correction that holds no motion: recorded, not judged
    for extra in (dict(motion="rigid", **HELD),
                  dict(correction="t", correction_motion="none", stations=_stations())):
        _, rec = M.to_reference(lon, lat, h, correction_reference=ITRF2014, **kw, **extra)
        assert rec["correction_reference"] == ITRF2014 and rec["reference_plate"] is None
    # no row to convert: nothing to choose, so nothing is refused
    nan = np.full(3, np.nan)
    for ref in (None, ITRF2014, "NOAM"):
        _, rec = M.to_reference(nan, nan, nan, stations=_stations(), correction_reference=ref,
                                **kw, **HELD)
        assert rec["n_out"] == 0 and rec["tiers"] == {"not_converted": 3}
    _, rec = M.to_reference(np.array([]), np.array([]), np.array([]), stations=_stations(),
                            **kw, **HELD)
    assert rec["n_points"] == 0
    with pytest.raises(ValueError, match="one CRS or one plate name"):
        M.to_reference(lon, lat, h, correction_reference=["NOAM", "PCFC"], **kw, **HELD)
    # a plate model named wrongly is still an error when the single-plate model replaces it
    with pytest.raises(ValueError, match="plate_model by name"):
        M.to_reference(lon, lat, h, plate_model="nuvel", stations=_stations(), **kw, **HELD)
    # the caller's own plate model does not make a correction against a global frame safe
    with pytest.raises(M.MotionUnavailable) as err:
        M.to_reference(lon, lat, h, correction_reference=ITRF2014,
                       plate_model=C.ITRF2020PMM("NOAM"), stations=_stations(), **kw, **HELD)
    assert err.value.reason == "correction_reference"
    # chunks that state different references say so when merged
    _, a = M.to_reference(lon, lat, h, correction_reference="NOAM", **kw, **HELD)
    _, b = M.to_reference(lon, lat, h, correction_reference="PCFC", **kw, **HELD)
    merged = M.merge_records([b, a])
    assert merged["correction_reference"] == ["NOAM", "PCFC"]
    assert merged["reference_plate"] == ["NOAM", "PCFC"]
    assert M.merge_records([a, a])["correction_reference"] == "NOAM"


def test_frames_fixed_to_a_plate_by_definition_are_not_measured():
    # central Quebec: the rate of NAD83(CSRS) is nearer the model's Caribbean pole (and near
    # -76, 48 the Pacific one) than North America's, and ETRF2000 in northern Norway is as
    # near the next plate as Eurasia
    csrs = "EPSG:8254"
    for mid in ((-76.0, 50.0, 0.0), (-76.0, 48.0, 0.0), (-74.37, 49.92, 100.0)):
        assert M._frame_plate(pyproj.CRS(csrs), mid, 2015.0) == "NOAM"
    assert M._frame_plate(pyproj.CRS("EPSG:7931"), (19.0, 69.6, 0.0), 2015.0) == "EURA"
    lon, lat, h = np.array([-74.37]), np.array([49.92]), np.array([100.0])
    kw = dict(src_crs=csrs, dst_crs=ITRF2014, coord_epoch=2020.0, target_epoch=TE,
              stations=_stations(), **HELD)
    out, rec = M.to_reference(lon, lat, h, **kw)
    named, _ = M.to_reference(lon, lat, h, correction_reference="NOAM", **kw)
    assert rec["reference_plate"] == "NOAM" and rec["tiers"] == {"plate_model": 1}
    assert not any(line.startswith("OTHER PLATE") for line in rec["state"])
    for a, b in zip(out[:3], named[:3]):
        np.testing.assert_array_equal(a, b)


def test_a_chunk_with_no_row_to_move_reads_no_station_table(monkeypatch):
    def no_table(*args, **kwargs):
        raise AssertionError("the station table was read")
    monkeypatch.setattr(M, "_station_table", no_table)
    nan = np.full(3, np.nan)
    for src, dst in ((ITRF2014, NAD83), (NAD83, ITRF2014), ("EPSG:9989", ITRF2014)):
        for extra in ({}, dict(correction_reference="NOAM"), dict(plate_model=None),
                      dict(min_duration_yr=5.0)):
            _, rec = M.to_reference(nan, nan, nan, src_crs=src, dst_crs=dst, coord_epoch=2020.0,
                                    target_epoch=TE, **HELD, **extra)
            assert rec["tiers"] == {"not_converted": 3}
            assert rec["station_route_skipped"] == "correction_holds_motion"
    lon, lat, h = INLAND
    kw = dict(src_crs=ITRF2014, dst_crs=NAD83, coord_epoch=2020.0, target_epoch=TE, **HELD)
    _, good = M.to_reference(lon, lat, h, **kw)
    _, empty = M.to_reference(nan, nan, nan, **kw)
    merged = M.merge_records([good, empty])
    assert merged["station_route_skipped"] == "correction_holds_motion"
    assert not (merged.get("stations") or {}).get("sha256")
