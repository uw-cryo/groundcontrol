"""The interval the station up rate is applied over, and which earthquakes reach the
state line. Expected positions come from the ECEF move and the bare pyproj conversion of
_motion_helpers."""
import numpy as np
import pytest

from _motion_helpers import (FAR, ITRF2014, NAD83, SOURCE, V, Plate, _err_m, _moved, _pj, _points,
                             _stations, assert_same_positions)
from groundcontrol import motion as M
from groundcontrol import motion_state as S

# station velocities come with a check of the step catalog: a synthetic one, not a download
pytestmark = pytest.mark.usefixtures("step_catalog")

TE = 2010.0
KW = dict(src_crs=ITRF2014, dst_crs=NAD83, target_epoch=TE)


def _truth(lon, lat, h, ce, up_to):
    """East and north to TE, up to ``up_to``, then the conversion at TE."""
    dt = TE - ce
    return _pj(ITRF2014, NAD83, *_moved(lon, lat, h, V[0] * dt, V[1] * dt, V[2] * (up_to - ce)),
               TE)


def test_survey_epoch_limits_the_up_rate_and_leaves_east_and_north():
    lon, lat, h = _points(7)
    ce = np.linspace(2019.0, 2024.0, 7)
    got, rec = M.to_reference(lon, lat, h, coord_epoch=ce, stations=_stations(),
                              survey_epoch=2020.0, **KW)
    assert _err_m(got, _truth(lon, lat, h, ce, 2020.0)) < 1e-4
    plain, rec0 = M.to_reference(lon, lat, h, coord_epoch=ce, stations=_stations(), **KW)
    assert _err_m(plain, _truth(lon, lat, h, ce, TE)) < 1e-4
    # the two differ in height by the up rate times the ten years, and not in position
    assert np.allclose(got[2] - plain[2], V[2] * (2020.0 - TE), rtol=0, atol=1e-6)
    assert np.allclose(got[0], plain[0], rtol=0, atol=1e-11)
    assert np.allclose(got[1], plain[1], rtol=0, atol=1e-11)
    up = rec["observed"]["up_interval"]
    assert up["to"] == "survey_epoch" and up["survey_epoch"] == (2020.0, 2020.0)
    assert up["n_rows_to_survey_epoch"] == 7 and up["n_over_threshold_to_target_epoch"] == 0
    assert up["epoch_choice_m"]["max_abs"] == pytest.approx(abs(V[2]) * 10.0)
    assert up["up_removed_to_target_epoch_m"] is None
    assert S.STATE["up_epoch"] not in rec["state"]
    # a survey date after the points moves heights forward to it
    got, _ = M.to_reference(lon, lat, h, coord_epoch=2018.0, stations=_stations(),
                            survey_epoch=2021.0, **KW)
    assert _err_m(got, _truth(lon, lat, h, np.full(7, 2018.0), 2021.0)) < 1e-4


def test_per_row_survey_dates_and_rows_without_one():
    lon, lat, h = _points(6)
    ce = np.full(6, 2022.0)
    sv = np.array([2015.0, 2018.0, 2020.0, np.nan, np.nan, 2022.0])
    got, rec = M.to_reference(lon, lat, h, coord_epoch=ce, stations=_stations(), survey_epoch=sv,
                              **KW)
    want = _truth(lon, lat, h, ce, np.where(np.isfinite(sv), sv, TE))
    assert _err_m(got, want) < 1e-4
    up = rec["observed"]["up_interval"]
    assert (up["n_rows_to_survey_epoch"], up["n_rows_to_target_epoch"]) == (4, 2)
    assert up["to"] == "mixed"
    assert up["epoch_choice_m"]["max_abs"] == pytest.approx(abs(V[2]) * 12.0)   # survey 2022
    assert up["up_removed_to_target_epoch_m"]["max_abs"] == pytest.approx(abs(V[2]) * 12.0)
    assert up["n_over_threshold_to_target_epoch"] == 2            # 4 mm/yr over 12 years
    assert f"{S.STATE['up_epoch']} for 2 of 6 points" in rec["state"]


def test_a_row_at_the_target_epoch_is_moved_in_height_and_counted_as_moved():
    lon, lat, h = _points(4)
    st = _stations(grad=0.02)
    got, rec = M.to_reference(lon, lat, h, coord_epoch=TE, stations=_stations(),
                              survey_epoch=2016.0, **KW)
    assert _err_m(got, _truth(lon, lat, h, np.full(4, TE), 2016.0)) < 1e-4
    obs = rec["observed"]
    assert rec["tiers"] == {"stations": 4} and obs["n_moved"] == 4
    assert obs["displacement_m"]["u"]["median"] == pytest.approx(V[2] * 6.0)
    assert obs["displacement_m"]["e"]["max_abs"] == 0.0
    assert obs["steps"]["interval"] == [2010.0, 2016.0]          # the survey date is covered
    assert obs["up_interval"]["n_rows_to_survey_epoch"] == 4
    # stations that disagree in up are flagged on these rows as on any moved row
    _, a = M.to_frame_at_epoch(lon, lat, h, coord_epoch=TE, stations=st, survey_epoch=2016.0,
                               spread_threshold_mm_yr=0.01, **KW)
    _, b = M.to_frame_at_epoch(lon, lat, h, coord_epoch=TE + 0.001, stations=st,
                               survey_epoch=2016.0, spread_threshold_mm_yr=0.01, **KW)
    assert (a["motion_provenance"]["velocity_flags"]["up_spread"]
            == b["motion_provenance"]["velocity_flags"]["up_spread"] > 0)
    assert a["spread_bound_m"]["up"]["max"] == pytest.approx(
        b["spread_bound_m"]["up"]["max"], rel=1e-3)


def test_a_dated_row_with_no_velocity_is_not_returned_as_done():
    lon, lat, h = FAR
    kw = dict(coord_epoch=TE, stations=_stations(), survey_epoch=2016.0, **KW)
    with pytest.raises(M.MotionUnavailable) as exc:
        M.to_frame_at_epoch(lon, lat, h, **kw)
    assert exc.value.reason == "rows_not_moved"
    got, rec = M.to_frame_at_epoch(lon, lat, h, on_unmoved="nan", **kw)
    assert np.isnan(got[2]).all() and rec["up_interval"]["n_rows_to_survey_epoch"] == 0
    # a plate model has no up rate: its rows are not counted as taken to the survey date
    a, b = _points(5), FAR
    lon, lat, h = (np.concatenate([p, q]) for p, q in zip(a, b))
    _, rec = M.to_frame_at_epoch(lon, lat, h, plate_model=Plate(), allow_mixed_tiers=True,
                                 **{**kw, "coord_epoch": 2022.0})
    assert rec["tiers"]["plate_model"] == 3
    assert rec["up_interval"]["n_rows_to_survey_epoch"] == 5


class _UpPlate(Plate):
    """A plate model of the caller's own, with an up rate of 5 mm/yr."""

    def velocity_enu(self, lon, lat, h=0.0):
        e, n, u = super().velocity_enu(lon, lat, h)
        return e, n, u + 0.005


def test_a_survey_date_does_not_change_plate_model_rows():
    near, far = _points(2), FAR
    lon, lat, h = (np.concatenate([p, q]) for p, q in zip(near, far))
    kw = dict(coord_epoch=2022.0, stations=_stations(), plate_model=_UpPlate(),
              allow_mixed_tiers=True, **KW)
    plain, _ = M.to_frame_at_epoch(lon, lat, h, **kw)
    got, rec = M.to_frame_at_epoch(lon, lat, h, survey_epoch=2020.0, **kw)
    assert np.allclose(got[2][:2] - plain[2][:2], V[2] * 10.0, rtol=0, atol=1e-6)
    assert_same_positions([v[2:] for v in got], [v[2:] for v in plain])
    e, n, u = _UpPlate().velocity_enu(far[0], far[1])
    want = _pj(ITRF2014, NAD83, *_moved(*far, *(v * (TE - 2022.0) for v in (e, n, u))), TE)
    assert _err_m([v[2:] for v in got], want) < 1e-4
    assert rec["tiers"] == {"observed": 2, "plate_model": 3, "no_move_needed": 0}
    up = rec["up_interval"]
    assert (up["n_rows_to_survey_epoch"], up["n_rows_to_target_epoch"]) == (2, 0)
    assert rec["displacement_m"]["u"]["min"] == pytest.approx(0.005 * (TE - 2022.0))
    # a row at the target epoch: the model has no interval to move it over
    _, rec = M.to_frame_at_epoch(*far, survey_epoch=2020.0, **{**kw, "coord_epoch": TE})
    assert rec["tiers"]["plate_model"] == 3 and rec["displacement_m"]["u"]["max_abs"] == 0.0


def test_the_target_epoch_sensitivity_leaves_out_an_up_rate_tied_to_a_survey_date():
    lon, lat, h = _points(5)
    kw = dict(coord_epoch=2022.0, stations=_stations(), **KW)
    _, plain = M.to_frame_at_epoch(lon, lat, h, **kw)
    _, dated = M.to_frame_at_epoch(lon, lat, h, survey_epoch=2016.0, **kw)
    du = (plain["target_epoch_sensitivity_mm_per_yr"][2]
          - dated["target_epoch_sensitivity_mm_per_yr"][2])
    assert du == pytest.approx(V[2] * 1000.0, abs=1e-3)
    a, _ = M.to_frame_at_epoch(lon, lat, h, survey_epoch=2016.0, **kw)
    b, _ = M.to_frame_at_epoch(lon, lat, h, survey_epoch=2016.0, **{**kw, "target_epoch": 2011.0})
    assert (b[2] - a[2]).mean() * 1000.0 == pytest.approx(
        dated["target_epoch_sensitivity_mm_per_yr"][2], abs=0.05)


def test_per_row_inputs_of_any_shape_reach_the_entry():
    lon, lat, h = (np.reshape(v, (2, 3)) for v in _points(6))
    sv = np.array([[2015.0, 2018.0, 2020.0], [np.nan, 2021.0, 2022.0]])
    got, _ = M.to_reference(lon, lat, h, coord_epoch=2022.0, stations=_stations(),
                            survey_epoch=sv, **KW)
    flat, _ = M.to_reference(lon.ravel(), lat.ravel(), h.ravel(), coord_epoch=2022.0,
                             stations=_stations(), survey_epoch=sv.ravel(), **KW)
    assert got[2].shape == (2, 3)
    assert_same_positions([v.ravel() for v in got], flat)
    te = np.full((2, 3), 0.1)
    kw = dict(coord_epoch=2022.0, stations=_stations(), correction="t",
              correction_motion="crossing_average", correction_motion_source=SOURCE, **KW)
    got, _ = M.to_reference(lon, lat, h, correction_motion_enu=(te, -te), **kw)
    flat, _ = M.to_reference(lon.ravel(), lat.ravel(), h.ravel(),
                             correction_motion_enu=(te.ravel(), -te.ravel()), **kw)
    assert_same_positions([v.ravel() for v in got], flat)


@pytest.mark.parametrize("years,flagged", [(4.9, False), (5.1, True)])
def test_the_line_prints_above_two_centimeters_of_up_motion(years, flagged):
    lon, lat, h = _points(5)                                      # up rate 4 mm/yr
    _, rec = M.to_reference(lon, lat, h, coord_epoch=TE + years, stations=_stations(), **KW)
    assert (S.STATE["up_epoch"] in rec["state"]) is flagged
    up = rec["observed"]["up_interval"]
    assert up["up_removed_to_target_epoch_m"]["max_abs"] == pytest.approx(0.004 * years)
    _, rec = M.to_reference(lon, lat, h, coord_epoch=TE + years, stations=_stations(),
                            vertical="frame", **KW)
    assert S.STATE["up_epoch"] not in rec["state"]
    up = rec["observed"]["up_interval"]
    assert up["to"] is None and up["up_removed_to_target_epoch_m"] is None
    assert up["n_rows_to_target_epoch"] == 0


def test_survey_epoch_is_refused_where_no_up_rate_is_applied():
    lon, lat, h = _points(3)
    kw = dict(coord_epoch=2022.0, stations=_stations(), survey_epoch=2020.0, **KW)
    with pytest.raises(ValueError, match="vertical='frame'"):
        M.to_reference(lon, lat, h, vertical="frame", **kw)
    for over in ({"motion": "rigid"}, {"target_epoch": None},
                 {"require_operation": "ITRF2014 to NAD83(2011) (1)"},
                 {"src_crs": NAD83, "dst_crs": "EPSG:4759"}):
        with pytest.raises(ValueError, match="applies none"):
            M.to_reference(lon, lat, h, **{**kw, **over})
    with pytest.raises(ValueError, match="survey_epoch"):
        M.to_reference(lon, lat, h, **{**kw, "survey_epoch": 20200101.0})


def _steps(tmp_path, monkeypatch, text):
    monkeypatch.setenv("GROUNDCONTROL_CACHE_DIR", str(tmp_path))
    (tmp_path / "ngl_steps.txt").write_text(text)
    st = _stations()
    st["sta"] = ["S000", "S001", "S002", "S003", "S004", "S005"]
    lon, lat, h = _points()
    return M.to_frame_at_epoch(lon, lat, h, coord_epoch=2022.0, stations=st, network=False,
                               **KW)[1]


def _named_stations():
    st = _stations()
    st["sta"] = ["S000", "S001", "S002", "S003", "S004", "S005"]
    return st


NEW = "S002  19JUL06  2    562.341    142.000 7.1 ridge\n"


def test_an_old_cached_catalog_is_refreshed_only_with_the_network_on(tmp_path, monkeypatch):
    import os

    import requests

    monkeypatch.setenv("GROUNDCONTROL_CACHE_DIR", str(tmp_path))
    path = tmp_path / "ngl_steps.txt"
    path.write_text("ZZZZ  17SEP08  2   1995.262   1563.000 8.2 far1\n")
    old = os.path.getmtime(path) - 400 * 86400.0
    os.utime(path, (old, old))
    asked = []

    class Answer:
        text = NEW

        def raise_for_status(self):
            pass

    def get(url, **kw):
        asked.append(url)
        return Answer()

    monkeypatch.setattr(requests, "get", get)
    kw = dict(coord_epoch=2022.0, stations=_named_stations(), **KW)
    rec = M.to_frame_at_epoch(*_points(), network=False, **kw)[1]
    cat = rec["steps"]["catalog"]
    assert asked == [] and rec["steps"]["n_events"] == 0
    assert cat["source"] == "cache (network off)" and cat["age_days"] == pytest.approx(400, abs=1)
    rec = M.to_frame_at_epoch(*_points(), network=True, **kw)[1]
    cat = rec["steps"]["catalog"]
    assert len(asked) == 1 and [e["event_id"] for e in rec["steps"]["events"]] == ["ridge"]
    assert cat["source"] == "NGL steps" and cat["age_days"] < 1.0 and cat["path"] == str(path)
    M.to_frame_at_epoch(*_points(), network=True, **kw)            # fresh now: read as it is
    assert len(asked) == 1


def test_a_failed_refresh_is_not_checked_and_names_the_cached_copy(tmp_path, monkeypatch):
    from groundcontrol.sources import ngl

    def fails(*a, **k):
        raise ConnectionError("no route to host")

    monkeypatch.setenv("GROUNDCONTROL_CACHE_DIR", str(tmp_path))
    (tmp_path / "ngl_steps.txt").write_text(NEW)
    monkeypatch.setattr(ngl, "_steps_text", fails)
    rec = M.to_frame_at_epoch(*_points(), coord_epoch=2022.0, stations=_named_stations(),
                              network=True, **KW)[1]
    assert S.STATE["steps_unknown"] in rec["state"] and rec["steps"]["n_events"] is None
    assert rec["steps"]["catalog"].startswith("not available (ConnectionError)")
    assert "network=False" in rec["steps"]["catalog"]


@pytest.mark.parametrize("text", ["", " \n\n", "<html>\n<p>502 Bad Gateway</p>\n</html>\n",
                                  "ZZZZ  17SEP08  2   1995.262   1563.000 8.2 far1\nS000  17SEP\n"])
def test_a_file_that_is_not_a_catalog_is_not_checked(tmp_path, monkeypatch, text):
    rec = _steps(tmp_path, monkeypatch, text)
    assert S.STATE["steps_unknown"] in rec["state"]
    assert rec["steps"]["n_events"] is None
    assert rec["steps"]["catalog"].startswith("not available (ValueError")
    # a catalog that lists none of the stations is a checked one
    rec = _steps(tmp_path, monkeypatch, "ZZZZ  17SEP08  1  Antenna_Type_Changed\n")
    assert rec["steps"]["n_events"] == 0 and S.STATE["steps_unknown"] not in rec["state"]


def test_distant_earthquakes_are_listed_and_do_not_reach_the_state_line(tmp_path, monkeypatch):
    # magnitude 8.2 at 1563 km and 7.8 at 824 km: about 2 mm each by the rough rule
    rec = _steps(tmp_path, monkeypatch,
                 "S000  17SEP08  2   1995.262   1563.000 8.2 far1\n"
                 "S001  12OCT28  2   1258.925    824.000 7.8 far2\n")
    s = rec["steps"]
    assert s["n_events"] == 2 and s["n_events_over_threshold"] == 0 and s["largest"] is None
    assert [e["over_threshold"] for e in s["events"]] == [False, False]
    assert s["events"][0]["rough_size_mm"] == pytest.approx((1995.262 / 1563.0) ** 2, rel=1e-3)
    assert not any(line.startswith("EARTHQUAKE") for line in rec["state"])
    assert rec["motion_provenance"]["step_events"] == 0


def test_a_near_earthquake_reaches_the_line_and_is_named(tmp_path, monkeypatch):
    rec = _steps(tmp_path, monkeypatch,
                 "S000  17SEP08  2   1995.262   1563.000 8.2 far1\n"
                 "S002  19JUL06  2    562.341    142.000 7.1 ridge\n"
                 "S003  14AUG24  2    158.489     11.000 6.0 napa\n"
                 "S004  20MAY15  2    281.838     89.300 6.5 edge\n")
    s = rec["steps"]
    assert s["n_events"] == 4 and s["n_events_over_threshold"] == 2
    assert [e["event_id"] for e in s["events"]][:2] == ["ridge", "napa"]      # over first
    sizes = {e["event_id"]: e["rough_size_mm"] for e in s["events"]}
    assert sizes["ridge"] == pytest.approx(15.7, abs=0.1)
    assert sizes["napa"] == pytest.approx(207.6, abs=0.5)
    assert sizes["edge"] == pytest.approx(9.96, abs=0.01)                    # just under 1 cm
    line = (f"{S.STATE['steps']} (largest: M6.0 2014-08-24, over 100 mm at a station "
            "11 km from the epicenter)")
    assert line in rec["state"]
    terms = S.residual_motion_terms(rec["motion_provenance"])
    assert S.STATE["steps"] in terms["state_rows"] and line in terms["state"]
    assert rec["motion_provenance"]["step_largest"]["rough_size_mm"] == pytest.approx(207.6, abs=.5)
    assert rec["motion_provenance"]["step_events"] == 2


def test_events_of_unknown_size_count_and_never_outrank_a_known_one(tmp_path, monkeypatch):
    rec = _steps(tmp_path, monkeypatch, "S000  17SEP08  2   1995.262        nan 8.2 odd\n")
    s = rec["steps"]
    assert s["n_events"] == 1 and s["n_events_over_threshold"] == 1
    assert s["largest"] == {"text": "M8.2 2017-09-08, size unknown", "rough_size_mm": None}
    assert any(line.startswith(S.STATE["steps"]) for line in rec["state"])
    rec = _steps(tmp_path, monkeypatch,
                 "S000  17SEP08  2   1995.262        nan 8.2 odd\n"
                 "S002  19JUL06  2    562.341    142.000 7.1 ridge\n")
    assert rec["steps"]["largest"]["text"] == (
        "M7.1 2019-07-06, roughly 16 mm at a station 142 km from the epicenter; "
        "1 more of unknown size")
    # at the source the rule gives meters; the text stops at "over 100 mm"
    rec = _steps(tmp_path, monkeypatch, "S000  14AUG24  2    158.489      0.000 6.0 here\n")
    assert "over 100 mm" in rec["steps"]["largest"]["text"]


def test_chunks_that_name_different_stations_for_one_event_give_one_line(tmp_path, monkeypatch):
    recs = []
    for km in (11.0, 12.0, 13.0):
        rec = _steps(tmp_path, monkeypatch, f"S003  19JUL06  2    562.341 {km:10.3f} 7.1 ridge\n")
        recs.append({"operation": "x", "motion": "auto", "source_crs": "a", "target_crs": "b",
                     "target_epoch": TE, "epoch_basis": None, "require_operation": None,
                     "tier_codes": {}, "n_points": 5, "n_out": 5, "tiers": {"stations": 5},
                     "groups": rec["groups"], "validated": True, "observed": rec})
    merged = M.merge_records(recs)
    lines = [line for line in merged["state"] if line.startswith(S.STATE["steps"])]
    assert len(merged["groups"]) == 1 and len(lines) == 1
    assert "11 km from the epicenter" in lines[0] and "points" not in lines[0]
    assert lines == [line for line in S.summarize_motion_states(
        [g for r in recs for g in r["groups"]]) if line.startswith(S.STATE["steps"])]
    # a group record that has no up_epoch flag still merges
    old = {k: v for k, v in recs[0]["groups"][0][0].items()}
    old["velocity_flags"] = {k: v for k, v in old["velocity_flags"].items() if k != "up_epoch"}
    for order in ([old, recs[1]["groups"][0][0]], [recs[1]["groups"][0][0], old]):
        both = [dict(recs[0], groups=[(order[0], 5)]), dict(recs[1], groups=[(order[1], 5)])]
        flags = M.merge_records(both)["groups"][0][0]["velocity_flags"]
        assert flags["n_rows"] == 10 and flags["up_epoch"] == 5
