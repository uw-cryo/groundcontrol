"""The motion term of a correction: taken out once, then the station route.

Truth is built here from a pointing-only position, a station velocity and a term, with the
ECEF move and the bare pyproj conversion of _motion_helpers, never from the entry."""
import numpy as np
import pytest

from _motion_helpers import (FAR, ITRF2014, NAD83, SOURCE, V, Plate, _enu, _err_m, _moved, _pj,
                             _points, _stations, assert_same_positions)
from groundcontrol import motion as M
from groundcontrol import motion_state as S

# station velocities come with a check of the step catalog: a synthetic one, not a download
pytestmark = pytest.mark.usefixtures("step_catalog")

TE = 2010.0
KW = dict(src_crs=ITRF2014, dst_crs=NAD83, target_epoch=TE, correction="table t1",
          correction_motion="crossing_average")


def _case(n=9):
    """Pointing-only points, their epochs, a term per row, and the points as corrected."""
    lon, lat, h = _points(n)
    ce = np.linspace(2019.0, 2024.0, n)
    te = 0.02 * (ce - TE) + 0.01            # east, m: grows with time, as the real term does
    tn = -0.03 * (ce - TE)
    clon, clat, ch = _moved(lon, lat, h, te, tn, 0.0)      # the shift held the term
    return (lon, lat, h), ce, (te, tn), (clon, clat, ch)


def _truth(lon, lat, h, ce):
    """Station route on the pointing-only points, built outside the module."""
    dt = TE - ce
    return _pj(ITRF2014, NAD83, *_moved(lon, lat, h, V[0] * dt, V[1] * dt, V[2] * dt), TE)


def test_term_taken_out_once_gives_the_truth():
    p, ce, term, c = _case()
    got, rec = M.to_reference(*c, coord_epoch=ce, stations=_stations(),
                              correction_motion_enu=term, correction_motion_source=SOURCE, **KW)
    assert _err_m(got, _truth(*p, ce)) < 1e-4
    assert S.STATE["ok"] in rec["state"]
    assert S.STATE["up_in_correction"] in rec["state"]
    assert not any("COUNTED TWICE" in line or "POINTING" in line for line in rec["state"])
    done = rec["observed"]["correction_motion_removed"]
    assert done["n_rows"] == ce.size and done["n_term_unknown"] == 0 and done["up"] is False
    assert done["source"] == SOURCE
    assert done["removed_m"]["e"]["min"] == pytest.approx(-term[0].max())
    (g, k), = rec["groups"]
    assert k == ce.size and g["correction_motion_removed"] is True
    assert g["correction_motion_source"] == SOURCE and g["correction_motion_up_removed"] is False
    # without the term the same points are wrong by the term, and the line says twice
    plain, rec0 = M.to_reference(*c, coord_epoch=ce, stations=_stations(), motion="observed",
                                 **KW)
    assert _err_m(plain, _truth(*p, ce)) == pytest.approx(np.hypot(*term).max(), abs=2e-4)
    assert S.STATE["counted_twice"] in rec0["state"]
    assert S.STATE["up_in_correction"] not in rec0["state"]


def test_rows_with_no_term_keep_the_points_and_are_counted():
    p, ce, (te, tn), c = _case()
    te = te.copy()
    te[[1, 4]] = np.nan
    got, rec = M.to_reference(*c, coord_epoch=ce, stations=_stations(),
                              correction_motion_enu=(te, tn), correction_motion_source=SOURCE,
                              **KW)
    plain, _ = M.to_reference(*c, coord_epoch=ce, stations=_stations(), motion="observed", **KW)
    want = _truth(*p, ce)
    ok = np.isfinite(te)
    assert _err_m([v[ok] for v in got], [v[ok] for v in want]) < 1e-4
    assert_same_positions([v[~ok] for v in got], [v[~ok] for v in plain])
    assert f"{S.STATE['counted_twice']} for 2 of 9 points" in rec["state"]
    assert f"{S.STATE['ok']} for 7 of 9 points" in rec["state"]
    done = rec["observed"]["correction_motion_removed"]
    assert (done["n_rows"], done["n_term_unknown"]) == (7, 2)
    # each group's record describes its own rows
    (g1, k1), (g0, k0) = rec["groups"]
    assert (k1, k0) == (7, 2)
    assert g1["velocity_flags"]["n_rows"] == g1["velocity_flags"]["moved"] == 7
    assert g0["velocity_flags"]["n_rows"] == g0["velocity_flags"]["moved"] == 2
    assert g1["observation_epoch_range"] == pytest.approx((ce[ok].min(), ce[ok].max()))
    assert g0["observation_epoch_range"] == pytest.approx((ce[1], ce[4]))
    assert g1["correction_motion_source"] == SOURCE and g0["correction_motion_source"] is None
    assert g1["correction_motion_source"] is not SOURCE          # a copy, not the caller's dict


def test_served_table_with_term_equals_pointing_only_table_declared_none():
    p, ce, term, c = _case()
    a, _ = M.to_reference(*c, coord_epoch=ce, stations=_stations(), correction_motion_enu=term,
                          correction_motion_source=SOURCE, **KW)
    b, rec = M.to_reference(*p, coord_epoch=ce, stations=_stations(),
                            **{**KW, "correction_motion": "none",
                               "correction_motion_up": "crossing_average"})
    assert _err_m(a, b) < 1e-5
    assert S.STATE["ok"] in rec["state"] and S.STATE["up_in_correction"] in rec["state"]
    _, rec = M.to_reference(*p, coord_epoch=ce, stations=_stations(), vertical="frame",
                            **{**KW, "correction_motion": "none",
                               "correction_motion_up": "crossing_average"})
    assert S.STATE["up_in_correction"] not in rec["state"]


def test_rows_off_the_station_route_keep_the_term_and_say_partly_removed():
    p, ce, (te, tn), c = _case()
    lon, lat, h = (np.concatenate([a, b]) for a, b in zip(c, FAR))
    ce2 = np.concatenate([ce, [2021.0, 2022.0, 2023.0]])
    term = (np.concatenate([te, [0.05, 0.05, 0.05]]), np.concatenate([tn, [0.02, 0.02, 0.02]]))
    far = np.arange(lon.size) >= ce.size
    for extra in ({}, {"plate_model": Plate()}):
        got, rec = M.to_reference(lon, lat, h, coord_epoch=ce2, stations=_stations(),
                                  correction_motion_enu=term, correction_motion_source=SOURCE,
                                  **KW, **extra)
        plain, _ = M.to_reference(lon, lat, h, coord_epoch=ce2, stations=_stations(), **KW,
                                  **extra)
        assert_same_positions([v[far] for v in got], [v[far] for v in plain])
        assert _err_m([v[~far] for v in got], _truth(*p, ce)) < 1e-4
        assert f"{S.STATE['partly_removed']} for 3 of 12 points" in rec["state"]
        assert f"{S.STATE['ok']} for 9 of 12 points" in rec["state"]
        assert rec["observed"]["correction_motion_removed"]["n_not_on_station_route"] == 3


def test_a_row_that_needs_no_move_still_has_the_term_taken_out():
    p, _, term, c = _case()
    ce = np.full(p[0].size, 2022.0)
    got, rec = M.to_reference(*c, coord_epoch=ce, stations=_stations(),
                              correction_motion_enu=term, correction_motion_source=SOURCE,
                              **{**KW, "target_epoch": 2022.0, "dst_crs": ITRF2014})
    assert _err_m(got, p) < 1e-5
    assert rec["tiers"] == {"no_move_needed": ce.size}
    assert S.STATE["ok"] in rec["state"]


def test_up_component_only_when_the_source_says_it_is_usable():
    p, ce, (te, tn), _ = _case()
    tu = np.full(ce.size, 0.04)
    c = _moved(*p, te, tn, tu)
    kw = dict(coord_epoch=ce, stations=_stations(), correction_motion_enu=(te, tn, tu), **KW)
    with pytest.raises(ValueError, match="up_usable"):
        M.to_reference(*c, correction_motion_source=SOURCE, **kw)
    got, rec = M.to_reference(*c, correction_motion_source={**SOURCE, "up_usable": True}, **kw)
    assert _err_m(got, _truth(*p, ce)) < 1e-4
    assert S.STATE["up_in_correction"] not in rec["state"]
    assert rec["groups"][0][0]["correction_motion_up_removed"] is True


def test_term_is_refused_where_it_cannot_be_right():
    p, ce, term, c = _case()
    kw = dict(coord_epoch=ce, stations=_stations(), correction_motion_enu=term,
              correction_motion_source=SOURCE)

    def bad(match, exc=ValueError, **over):
        with pytest.raises(exc, match=match):
            M.to_reference(*c, **{**KW, **kw, **over})

    bad("station route", motion="rigid")
    bad("station route", target_epoch=None)
    bad("station route", require_operation="ITRF2014 to NAD83(2011) (1)")
    bad("station route", src_crs=NAD83, dst_crs="EPSG:4759")
    bad("crossing_average", correction_motion="none")
    bad("crossing_average", correction_motion="unknown")
    bad("crossing_average", correction=None, correction_motion=None)
    bad("correction_motion_source", correction_motion_source=None)
    bad("lacks", correction_motion_source={k: v for k, v in SOURCE.items()
                                           if k != "term_sha256"})
    bad("shape", correction_motion_enu=(term[0][:3], term[1][:3]))
    bad(r"\(east, north\)", correction_motion_enu=term[0])
    bad("over 2 m", correction_motion_enu=(term[0] * 1000.0, term[1]))
    bad("over 2 m", correction_motion_enu=(9.0, -4.0))                # a term given in mm
    bad("infinite", correction_motion_enu=(np.full(ce.size, np.inf), term[1]))
    bad("lacks", correction_motion_source={**SOURCE, "table_md5": None})
    bad("True or False", correction_motion_source={**SOURCE, "up_usable": "False"})
    up = {**SOURCE, "up_usable": True}
    three = (term[0], term[1], np.full(ce.size, 0.03))
    bad("vertical='frame'", correction_motion_enu=three, correction_motion_source=up,
        vertical="frame")
    for stated in ("none", "unknown"):
        bad("correction_motion_up must be", correction_motion_enu=three,
            correction_motion_source=up, correction_motion_up=stated)
    bad("without correction_motion_enu", correction_motion_enu=None)
    with pytest.raises(ValueError):
        S.motion_record("rigid", correction="t", correction_motion="crossing_average",
                        correction_motion_removed=True)
    with pytest.raises(ValueError):
        S.motion_record("observed", correction="t", correction_motion="none",
                        correction_motion_removed=True)
    with pytest.raises(ValueError):
        S.motion_record("observed", correction_motion_up="crossing_average")
    with pytest.raises(ValueError):
        S.motion_record("observed", correction="t", correction_motion_up="sideways")


def test_direct_entry_and_merge_carry_the_removed_groups():
    p, ce, (te, tn), c = _case(12)
    te = te.copy()
    te[0] = np.nan
    kw = dict(stations=_stations(), correction_motion_source=SOURCE, **KW)
    got, rec = M.to_frame_at_epoch(*c, coord_epoch=ce, correction_motion_enu=(te, tn), **kw)
    assert _err_m([v[1:] for v in got], [v[1:] for v in _truth(*p, ce)]) < 1e-4
    whole = M.to_reference(*c, coord_epoch=ce, correction_motion_enu=(te, tn), **kw)[1]
    parts = [M.to_reference(*(v[sl] for v in c), coord_epoch=ce[sl],
                            correction_motion_enu=(te[sl], tn[sl]), **kw)[1]
             for sl in (slice(0, 5), slice(5, None))]
    merged = M.merge_records(parts)
    assert sorted(merged["state"]) == sorted(whole["state"]) == sorted(rec["state"])
    assert sorted(n for _, n in merged["groups"]) == [1, 11]


def test_the_move_helper_against_the_ecef_move_written_in_the_tests():
    from pyproj import CRS
    lon, lat, h = _points(7)
    e, n, u = np.linspace(-0.5, 0.5, 7), np.linspace(0.3, -0.3, 7), np.linspace(-0.1, 0.1, 7)
    got = M._move_enu(CRS(ITRF2014), lon, lat, h, e, n, u)
    want = _moved(lon, lat, h, e, n, u)
    for a, b, tol in zip(got, want, (1e-11, 1e-11, 1e-6)):
        assert np.allclose(a, b, rtol=0, atol=tol)
    back = np.array([_enu(lo, la, hh, a, b, c)
                     for lo, la, hh, a, b, c in zip(lon, lat, h, *got)])
    assert np.allclose(back, np.column_stack([e, n, u]), rtol=0, atol=1e-6)


def test_a_record_with_no_term_keeps_the_plain_state_lines():
    rec = S.motion_record("observed", target_epoch=2010.0, correction="t",
                          correction_motion="crossing_average", up_rate="applied")
    assert rec["correction_motion_up"] == "crossing_average"
    assert S.residual_motion_terms(rec)["state"] == [S.STATE["counted_twice"]]
    rec = S.motion_record("observed", target_epoch=2010.0, correction="t",
                          correction_motion="none", up_rate="applied")
    assert S.residual_motion_terms(rec)["state"] == [S.STATE["ok"]]
    bare = {k: v for k, v in rec.items() if not k.startswith("correction_motion_")}
    bare["correction_motion"] = "none"      # a record that holds no term keys at all
    assert S.residual_motion_terms(bare)["state"] == [S.STATE["ok"]]


def test_an_undeclared_up_statement_is_never_motion_ok_alone():
    p, ce, term, c = _case()
    kw = dict(coord_epoch=ce, stations=_stations())
    _, rec = M.to_reference(*p, **kw, **{**KW, "correction_motion": "none",
                                         "correction_motion_up": "unknown"})
    assert S.STATE["up_unknown"] in rec["state"]
    _, rec = M.to_reference(*c, correction_motion_enu=term, correction_motion_source=SOURCE,
                            correction_motion_up="unknown", **kw, **KW)
    assert S.STATE["up_unknown"] in rec["state"]
    assert S.STATE["up_in_correction"] not in rec["state"]
    _, rec = M.to_reference(*p, vertical="frame", **kw,
                            **{**KW, "correction_motion": "none",
                               "correction_motion_up": "unknown"})
    assert S.STATE["up_unknown"] not in rec["state"]
    _, rec = M.to_reference(*p, motion="observed", **kw,
                            **{**KW, "correction_motion": "unknown"})
    assert S.STATE["up_unknown"] not in rec["state"] and S.STATE["unknown"] in rec["state"]


def test_longitudes_stay_on_the_branch_they_came_in_on():
    from pyproj import CRS
    lon = np.array([200.0, 200.0, 179.9999999, -179.9999999, 359.9999999, 10.0])
    lat = np.full(lon.size, 40.0)
    h = np.full(lon.size, 50.0)
    e = np.array([0.4, -0.4, 0.4, -0.4, 0.4, 0.4])
    got = M._move_enu(CRS(ITRF2014), lon, lat, h, e, 0.0 * e, 0.0 * e)
    assert np.abs(got[0] - lon).max() < 1e-5
    want = _moved(lon, lat, h, e, 0.0 * e, 0.0 * e)
    assert np.allclose((got[0] - want[0] + 180.0) % 360.0 - 180.0, 0.0, rtol=0, atol=1e-11)
    # through the entry: rows with and without a term come back on one branch
    n = 4
    plon, plat, ph = np.full(n, 200.0) + np.arange(n) * 1e-3, np.full(n, 62.0), np.full(n, 30.0)
    st = _stations(lon0=200.0, lat0=62.0)
    te = np.array([0.3, 0.3, np.nan, np.nan])
    for dst, same_branch in ((ITRF2014, True), ("EPSG:9989", False)):
        got, _ = M.to_reference(plon, plat, ph, coord_epoch=2022.0, stations=st,
                                correction_motion_enu=(te, 0.0 * te),
                                correction_motion_source=SOURCE, **{**KW, "dst_crs": dst})
        assert np.ptp(got[0]) < 0.01            # rows with and without a term, one branch
        if same_branch:                         # no conversion ran: the input's branch
            assert np.all((got[0] > 199.0) & (got[0] < 201.0))


def test_the_velocity_is_looked_up_at_the_position_without_the_term(monkeypatch):
    """A pointing-only table and the served table with its term take the same stations."""
    from groundcontrol import velocity as GV
    seen = []
    real = GV.interpolate_velocity

    def spy(lon, lat, *a, **k):
        seen.append((np.array(lon), np.array(lat)))
        return real(lon, lat, *a, **k)
    monkeypatch.setattr(GV, "interpolate_velocity", spy)
    p, ce, term, c = _case()
    far = (np.concatenate([c[0], FAR[0]]), np.concatenate([c[1], FAR[1]]),
           np.concatenate([c[2], FAR[2]]))
    t2 = tuple(np.concatenate([v, [0.3, 0.3, 0.3]]) for v in term)
    ce2 = np.concatenate([ce, [2022.0] * 3])
    got, rec = M.to_reference(*far, coord_epoch=ce2, stations=_stations(),
                              correction_motion_enu=t2, correction_motion_source=SOURCE, **KW)
    lon, lat = seen[0]
    assert np.allclose(lon[:ce.size], p[0], rtol=0, atol=1e-10) and np.allclose(lat[:ce.size], p[1],
                                                                        rtol=0, atol=1e-10)
    # rows that fall off the station route get the position as given back
    plain, _ = M.to_reference(*far, coord_epoch=ce2, stations=_stations(), **KW)
    assert_same_positions([v[ce.size:] for v in got], [v[ce.size:] for v in plain])
    assert rec["observed"]["correction_motion_removed"]["n_rows"] == ce.size


@pytest.mark.parametrize("up, key", [("crossing_average", "up_in_correction"),
                                     ("unknown", "up_unknown")])
def test_up_lines_count_the_rows_whose_heights_were_moved(up, key):
    lon, lat, h = _points(5)
    kw = {**KW, "stations": _stations(), "correction": "t", "correction_motion": "none",
          "correction_motion_up": up}
    te = KW["target_epoch"]
    _, rec = M.to_reference(lon, lat, h, coord_epoch=te, **kw)
    assert not any(line.startswith("UP MOTION") for line in rec["state"])
    ce = np.array([te, te, 2022.0, 2022.0, 2022.0])
    _, rec = M.to_reference(lon, lat, h, coord_epoch=ce, **kw)
    assert f"{S.STATE[key]} for 3 of 5 points" in rec["state"]
    assert f"{S.STATE[key]} for 6 of 10 points" in M.merge_records([rec, rec])["state"]
    _, rec = M.to_reference(lon, lat, h, coord_epoch=2022.0, **kw)
    assert S.STATE[key] in rec["state"]
    # a record that carries no row counts speaks for the whole group
    plain = S.motion_record("observed", target_epoch=te, correction="t", correction_motion="none",
                            correction_motion_up=up, up_rate="applied")
    assert S.STATE[key] in S.residual_motion_terms(plain)["state"]
