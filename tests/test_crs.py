"""crs.py unit tests — decyear per the hardened B9 spec + fail-loud transformer selection.

All offline. The geoid/Helmert fixture tests (docs/crs_implementation.md §8)
land with the committed clipped-grid fixtures.
"""

import numpy as np
import pandas as pd
import pytest

from groundcontrol.crs import (
    NoTransformPathError,
    RequiredOperationError,
    decyear,
    decyear_inv,
    get_transformer,
)


# ---------------------------------------------------------------------------
# decyear known values (exact, per plan B9)
# ---------------------------------------------------------------------------

def test_decyear_year_start_exact():
    assert decyear("2010-01-01T00:00:00") == 2010.0


def test_decyear_midyear_nonleap_exact():
    # 2010: 365 d; Jan 1 00:00 -> Jul 2 12:00 = 182.5 d = exactly half
    assert decyear("2010-07-02T12:00:00") == 2010.5


def test_decyear_midyear_leap_exact():
    # 2020: 366 d; Jan 1 00:00 -> Jul 2 00:00 = 183 d = exactly half
    assert decyear("2020-07-02T00:00:00") == 2020.5


def test_decyear_polymorphic_scalar_types():
    v = decyear("2010-07-02T12:00:00")
    assert decyear(pd.Timestamp("2010-07-02T12:00:00")) == v
    import datetime
    assert decyear(datetime.datetime(2010, 7, 2, 12)) == v


def test_decyear_series_preserves_index():
    s = pd.Series(pd.to_datetime(["2010-01-01", "2020-07-02"]), index=[10, 20])
    out = decyear(s)
    assert isinstance(out, pd.Series)
    assert list(out.index) == [10, 20]
    assert out.loc[10] == 2010.0
    assert out.loc[20] == 2020.5


def test_decyear_tz_aware_converts_to_utc():
    # 2010-07-02T05:00 in UTC-7 == 2010-07-02T12:00 UTC == exactly 2010.5
    aware = pd.Timestamp("2010-07-02T05:00:00-07:00")
    assert decyear(aware) == 2010.5


def test_decyear_nat_to_nan():
    assert np.isnan(decyear(pd.NaT))
    out = decyear(pd.Series([pd.Timestamp("2010-01-01"), pd.NaT]))
    assert out.iloc[0] == 2010.0 and np.isnan(out.iloc[1])


def test_decyear_inv_roundtrip_subsecond():
    stamps = pd.to_datetime(
        ["2010-01-01T00:00:00", "2010-07-02T12:34:56", "2020-12-31T23:59:59", "1996-02-29T06:00:00"]
    )
    rt = decyear_inv(decyear(pd.Series(stamps)))
    dt = (pd.Series(rt.to_numpy()) - pd.Series(stamps)).abs()
    assert (dt < pd.Timedelta(seconds=1)).all()


def test_decyear_inv_scalar_and_nan():
    assert abs(decyear_inv(2010.5) - pd.Timestamp("2010-07-02T12:00:00")) < pd.Timedelta(seconds=1)
    assert pd.isna(decyear_inv(float("nan")))


# ---------------------------------------------------------------------------
# get_transformer — fail-loud selection
# ---------------------------------------------------------------------------

def test_get_transformer_selects_real_operation():
    # grid-free path, always available: geographic -> UTM
    t = get_transformer("EPSG:4326", "EPSG:32612")
    # a TransformerGroup member exposes a real pipeline (not the placeholder)
    assert "unavailable" not in (t.definition or "unavailable")
    x, y = t.transform(-111.7, 32.8)
    assert 380_000 < x < 440_000 and 3_600_000 < y < 3_660_000


def test_get_transformer_aoi_takes_degrees():
    t = get_transformer("EPSG:4326", "EPSG:32612", aoi_bounds_4326=(-112.0, 32.6, -111.5, 33.0))
    assert t is not None


def test_get_transformer_raises_no_path_not_indexerror(monkeypatch):
    """Empty TransformerGroup must raise NoTransformPathError with diagnostics (B6)."""
    import groundcontrol.crs as gc_crs

    class _FakeTG:
        transformers = []
        unavailable_operations = []
        best_available = False

        def __init__(self, *a, **k):
            pass

    monkeypatch.setattr(gc_crs, "TransformerGroup", _FakeTG)
    with pytest.raises(NoTransformPathError) as ei:
        get_transformer("EPSG:4326", "EPSG:32612")
    assert "allow_ballpark=False" in str(ei.value)
    assert "unavailable_operations" in ei.value.diagnostics


# ---------------------------------------------------------------------------
# get_transformer(require_operation=...) — selection pinned by operation name
# ---------------------------------------------------------------------------

class _FakeT:
    def __init__(self, description, accuracy=0.1):
        self.description = description
        self.accuracy = accuracy


class _FakeGrid:
    def __init__(self, short_name, available=False):
        self.short_name = short_name
        self.available = available


class _FakeOp:
    def __init__(self, name, grids=()):
        self.name = name
        self.grids = list(grids)


def _fake_tg(monkeypatch, transformers, unavailable=(), best_available=True):
    import groundcontrol.crs as gc_crs

    class _FakeTG:
        def __init__(self, *a, **k):
            self.transformers = list(transformers)
            self.unavailable_operations = list(unavailable)
            self.best_available = best_available

    monkeypatch.setattr(gc_crs, "TransformerGroup", _FakeTG)


_A = _FakeT("Conv + Frame A to Frame B (1) + Frame B to Local (7) + Projection", 0.131)
_B = _FakeT("Conv + Frame C to Frame B (2) + Frame B to Local (1) + Projection", 0.14)
_C = _FakeT("Conv + Frame D to Frame B (1) + Frame B to Local (1) + Projection", 0.14)


def test_require_operation_default_is_first_candidate(monkeypatch):
    """No keyword (or None): the top-ranked candidate, exactly as before."""
    _fake_tg(monkeypatch, [_A, _B, _C])
    assert get_transformer("EPSG:4326", "EPSG:32612") is _A
    assert get_transformer("EPSG:4326", "EPSG:32612", require_operation=None) is _A


def test_require_operation_returns_the_named_candidate(monkeypatch):
    _fake_tg(monkeypatch, [_A, _B, _C])
    # a bare string is one name, not a sequence of characters
    assert get_transformer("EPSG:4326", "EPSG:32612",
                           require_operation="Frame B to Local (7)") is _A
    # every name must be present; the match need not be PROJ's first choice
    assert get_transformer("EPSG:4326", "EPSG:32612",
                           require_operation=("Frame C to Frame B (2)",
                                              "Frame B to Local (1)")) is _B
    # a full description is itself a valid (unique) requirement
    assert get_transformer("EPSG:4326", "EPSG:32612",
                           require_operation=[_C.description]) is _C


def test_require_operation_guards_a_reordered_ranking(monkeypatch):
    """The reason for the keyword: a database update that reorders the candidates
    changes the unguarded result and leaves the guarded one alone."""
    _fake_tg(monkeypatch, [_B, _A, _C])
    assert get_transformer("EPSG:4326", "EPSG:32612") is _B
    assert get_transformer("EPSG:4326", "EPSG:32612",
                           require_operation="Frame B to Local (7)") is _A


def test_require_operation_no_match_raises(monkeypatch):
    _fake_tg(monkeypatch, [_B, _C])
    with pytest.raises(RequiredOperationError) as ei:
        get_transformer("EPSG:4326", "EPSG:32612", require_operation="Frame B to Local (7)")
    assert isinstance(ei.value, NoTransformPathError)  # existing handlers still catch it
    assert "none of the 2 available candidates match" in str(ei.value)
    assert _B.description in str(ei.value)
    d = ei.value.diagnostics
    assert d["require_operation"] == ["Frame B to Local (7)"] and d["matches"] == []
    assert [c["name"] for c in d["candidates"]] == [_B.description, _C.description]


def test_require_operation_no_match_names_the_missing_grid(monkeypatch):
    blocked = _FakeOp(_A.description, [_FakeGrid("local_model.tif"), _FakeGrid("ok.tif", True)])
    other = _FakeOp("Something else", [_FakeGrid("unrelated.tif")])
    _fake_tg(monkeypatch, [_B, _C], unavailable=[blocked, other], best_available=False)
    import warnings as _w

    full_decorated = _A.description + " (with axis order normalized for visualization)"
    for req in ("Frame B to Local (7)",
                ("Frame A to Frame B (1)", "Frame B to Local (7)"),
                full_decorated):  # as copied from Transformer.description
        with _w.catch_warnings():
            _w.simplefilter("error")  # nothing is used, so no "using a lower-accuracy" warning
            with pytest.raises(RequiredOperationError) as ei:
                get_transformer("EPSG:4326", "EPSG:32612", require_operation=req)
        msg = str(ei.value)
        assert "1 matching operation(s) are unavailable" in msg, req
        assert "local_model.tif" in msg and "unrelated.tif" not in msg and "ok.tif" not in msg
        # the blocked operation is named in full, beside its own missing grid
        assert f"{_A.description} (missing grids: ['local_model.tif'])" in msg, req
        assert "Something else" not in msg
    # several blocked operations: each is named with its own grid, capped at five
    many = [_FakeOp(f"Frame Q{i} to Frame B (1) + Frame B to Local (7)",
                    [_FakeGrid(f"model_{i}.tif")]) for i in range(7)]
    _fake_tg(monkeypatch, [_B, _C], unavailable=many + [other], best_available=False)
    with pytest.raises(RequiredOperationError) as ei:
        get_transformer("EPSG:4326", "EPSG:32612", require_operation="Frame B to Local (7)")
    msg = str(ei.value)
    assert "7 matching operation(s) are unavailable" in msg
    for i in range(5):
        assert (f"Frame Q{i} to Frame B (1) + Frame B to Local (7) "
                f"(missing grids: ['model_{i}.tif'])") in msg
    assert "Frame Q5" not in msg and "and 2 more" in msg
    assert "diagnostics['unavailable_matches']" in msg
    # the matching unavailable operations are kept apart from the non-matching one
    d = ei.value.diagnostics
    assert len(d["unavailable_operations"]) == 8
    assert [u["name"] for u in d["unavailable_matches"]] == [op.name for op in many]
    _fake_tg(monkeypatch, [_B, _C], unavailable=[blocked, other], best_available=False)
    # an unavailable operation carrying only one of two names is not reported as the match
    with pytest.raises(RequiredOperationError) as ei:
        get_transformer("EPSG:4326", "EPSG:32612",
                        require_operation=("Frame B to Local (7)", "Frame Z to Frame B (1)"))
    assert "are unavailable" not in str(ei.value)
    # a successful selection still warns that a better operation is unavailable
    with pytest.warns(UserWarning, match="Best transform"):
        assert get_transformer("EPSG:4326", "EPSG:32612",
                               require_operation="Frame C to Frame B (2)") is _B


def test_require_operation_ambiguous_raises(monkeypatch):
    _fake_tg(monkeypatch, [_A, _B, _C])
    with pytest.raises(RequiredOperationError) as ei:
        get_transformer("EPSG:4326", "EPSG:32612", require_operation="Frame B to Local (1)")
    assert "2 of 3 available candidates match" in str(ei.value)
    assert ei.value.diagnostics["matches"] == [_B.description, _C.description]


@pytest.mark.parametrize("fragment", [
    "x",                       # a letter of pyproj's own "axis order" decoration
    "(7)", "Local (7)",        # the tail of a leg
    "Frame B to Local",        # a leg without its variant number
    "Frame B to Local (7",     # truncated: would also reach (70)-(79)
    "Inverse of Frame B to Local (7)",  # the inverse is a different leg
    "frame b to local (7)",    # case
])
def test_require_operation_matches_whole_legs_only(monkeypatch, fragment):
    deco = " (with axis order normalized for visualization)"
    _fake_tg(monkeypatch, [_FakeT(_A.description + deco)])
    with pytest.raises(RequiredOperationError):
        get_transformer("EPSG:4326", "EPSG:32612", require_operation=fragment)


def test_require_operation_leg_forms(monkeypatch):
    deco = " (with axis order normalized for visualization)"
    inv = _FakeT("Inverse of Frame B to Local (7) + Local to Local + height (1)" + deco)
    fwd = _FakeT("Frame B to Local (7) + Projection" + deco)
    _fake_tg(monkeypatch, [inv, fwd])
    g = lambda req: get_transformer("EPSG:4326", "EPSG:32612", require_operation=req)  # noqa: E731
    assert g("Frame B to Local (7)") is fwd            # not the inverse leg
    assert g("Inverse of Frame B to Local (7)") is inv
    assert g("Local to Local + height (1)") is inv     # a name that itself contains " + "
    assert g("Projection") is fwd                      # last leg, before the decoration
    assert g(fwd.description) is fwd                   # full description, decoration and all
    assert g("Frame B to Local (7) + Projection") is fwd


def test_require_operation_long_candidate_list_is_capped(monkeypatch):
    _fake_tg(monkeypatch, [_FakeT(f"Leg {i} (1) + Projection") for i in range(25)])
    with pytest.raises(RequiredOperationError) as ei:
        get_transformer("EPSG:4326", "EPSG:32612", require_operation="Leg 99 (1)")
    assert "and 15 more" in str(ei.value) and "Leg 12 (1)" not in str(ei.value)
    assert len(ei.value.diagnostics["candidates"]) == 25


@pytest.mark.parametrize("bad", ["", "  ", [], (), [""], ["Frame B to Local (7)", ""], [7], 7,
                                 True, b"Frame B to Local (7)", " Frame B to Local (7)",
                                 "Frame B to Local (7)\n"])
def test_require_operation_rejects_an_empty_requirement(monkeypatch, bad):
    """An empty or malformed name is refused (ValueError), never used to select."""
    _fake_tg(monkeypatch, [_A])
    with pytest.raises(ValueError, match="require_operation"):
        get_transformer("EPSG:4326", "EPSG:32612", require_operation=bad)


def test_require_operation_empty_group_still_no_path(monkeypatch):
    """With nothing available the existing error is raised, not the name error."""
    _fake_tg(monkeypatch, [], best_available=False)
    with pytest.raises(NoTransformPathError) as ei:
        get_transformer("EPSG:4326", "EPSG:32612", require_operation="Frame B to Local (7)")
    assert not isinstance(ei.value, RequiredOperationError)


def test_require_operation_every_real_candidate_is_reachable():
    """Real PROJ: naming a candidate's full description returns that candidate."""
    from pyproj.aoi import AreaOfInterest
    from pyproj.transformer import TransformerGroup

    src, dst, aoi = "EPSG:9989", "EPSG:4937", (8.0, 61.0, 9.0, 62.0)
    try:
        tg = TransformerGroup(src, dst, area_of_interest=AreaOfInterest(*aoi),
                              allow_ballpark=False, always_xy=True)
    except Exception as e:  # noqa: BLE001 — EPSG:9989 needs a recent PROJ database
        pytest.skip(f"{src} -> {dst} not resolvable in this PROJ: {e}")
    names = [t.description for t in tg.transformers]
    if len(names) < 2 or len(set(names)) != len(names):
        pytest.skip(f"need >= 2 distinctly named candidates, got {names}")
    assert get_transformer(src, dst, aoi_bounds_4326=aoi).description == names[0]
    pt = (8.3, 61.6, 1400.0, 2022.5)
    for ref in tg.transformers:
        got = get_transformer(src, dst, aoi_bounds_4326=aoi, require_operation=ref.description)
        assert got.description == ref.description and got.accuracy == ref.accuracy
        np.testing.assert_allclose(got.transform(*pt)[:3], ref.transform(*pt)[:3],
                                   rtol=0, atol=1e-9, equal_nan=True)


# Published national routes from ITRF2020 at epoch, pinned by name. Expected
# values: this route evaluated with PROJ 9.9.0 (E, N in m; H in m).
_NZ_LEGS = ("Inverse of ITRF2014 to ITRF2020 (1)", "ITRF2014 to ITRF96 (2)",
            "ITRF96 to NZGD2000 (7)", "NZGD2000 to NZVD2016 height (2)")
_NO_LEGS = ("ITRF2020 to ETRF2014 (1)", "ETRF2014 to NKG_ETRF14 (1)",
            "NKG_ETRF14 to ETRS89-NOR [EUREF89] (1)", "ETRS89-NOR [EUREF89] to NN2000:2018 height (1)")
_NATIONAL = {
    "nz": ("EPSG:9989", "EPSG:2193+7839", (166.0, -47.5, 174.5, -40.4), _NZ_LEGS, 0.131, [
        ((169.6, -45.2, 500.0, 2019.5), (1332963.4216, 4989205.8095, 491.6853)),
        ((172.5, -43.5, 100.0, 2025.5), (1559578.6832, 5183536.4689, 87.9101)),
    ]),
    "no": ("EPSG:9989", "EPSG:25833+5941", (4.0, 57.5, 13.0, 65.0), _NO_LEGS, 0.029, [
        ((8.3, 61.6, 1400.0, 2019.5), (144924.2604, 6847913.0128, 1351.9917)),
        ((10.75, 59.9, 100.0, 2025.5), (262337.6392, 6647905.0285, 60.7329)),
    ]),
}


@pytest.mark.parametrize("key", sorted(_NATIONAL))
def test_require_operation_national_routes(key):
    """ITRF2020 at epoch -> a national compound CRS: the named route is found
    exactly once and reproduces recorded values; a wrong name is refused."""
    from pyproj.aoi import AreaOfInterest
    from pyproj.transformer import TransformerGroup

    import pyproj

    src, dst, aoi, legs, max_acc, checks = _NATIONAL[key]
    try:
        tg = TransformerGroup(src, dst, area_of_interest=AreaOfInterest(*aoi),
                              allow_ballpark=False, always_xy=True)
    except Exception as e:  # noqa: BLE001
        pytest.skip(f"{src} -> {dst} not resolvable in this PROJ: {e}")
    if not any(all(n in t.description for n in legs) for t in tg.transformers):
        # The New Zealand names are in every EPSG release CI installs, so with
        # grid download on, absence is a failure, not a skip. The Norway names
        # are EPSG v13 (PROJ >= 9.9): older databases name these legs differently.
        if key == "nz" and pyproj.network.is_network_enabled():
            pytest.fail(f"the nz route is missing with PROJ_NETWORK on: "
                        f"{[t.description for t in tg.transformers]}")
        pytest.skip(f"the {key} route is not offered by PROJ {pyproj.proj_version_str} "
                    "(leg names of a newer EPSG release, or grids not on disk)")
    t = get_transformer(src, dst, aoi_bounds_4326=aoi, require_operation=legs)
    assert all(n in t.description for n in legs) and "allpark" not in t.description
    assert 0 <= t.accuracy <= max_acc + 1e-9  # no extra degraded leg rode along
    for pt, want in checks:
        np.testing.assert_allclose(t.transform(*pt)[:3], want, rtol=0, atol=2e-3)
    with pytest.raises(RequiredOperationError):
        get_transformer(src, dst, aoi_bounds_4326=aoi,
                        require_operation=legs + ("no such operation (99)",))


# ---------------------------------------------------------------------------
# transform_points — the packaged quickstart §2 pattern
# ---------------------------------------------------------------------------

def _pts_gdf(crs="EPSG:4979", vertical=None):
    import geopandas as gpd
    import pandas as pd
    from shapely.geometry import Point
    g = gpd.GeoDataFrame(
        {"height": [100.0, 200.0],
         "transform_id": pd.array([pd.NA, pd.NA], dtype="string")},
        geometry=[Point(-111.7, 32.8), Point(-111.6, 32.9)], crs=crs)
    if vertical is not None:
        g["vertical_crs"] = pd.array([vertical, vertical], dtype="string")
    return g


def test_transform_points_3d_source_to_utm3d():
    from groundcontrol.crs import transform_points
    import pyproj
    target = pyproj.CRS("EPSG:32612").to_3d()
    out = transform_points(_pts_gdf("EPSG:4979"), target, tt=2020.0)
    # geographic->projected conversion: heights unchanged, x/y in meters
    assert out["height"].tolist() == [100.0, 200.0]
    assert 380_000 < out.geometry.x.iloc[0] < 440_000
    assert out.crs.equals(target)
    assert out["transform_id"].iloc[0].startswith("transform_points:")


def test_transform_points_infers_compound_from_vertical_crs(monkeypatch):
    """2D gdf.crs + uniform vertical_crs column -> compound source string."""
    import groundcontrol.crs as gc
    captured = {}

    class _T:
        description, accuracy = "fake", 0.1

        def transform(self, x, y, z, t, errcheck=False):
            return x, y, z, t

    def fake_get_transformer(src, tgt, aoi_bounds_4326=None, **kw):
        captured["src"] = src
        return _T()

    monkeypatch.setattr(gc, "get_transformer", fake_get_transformer)
    g = _pts_gdf("EPSG:6318", vertical="EPSG:5703")
    gc.transform_points(g, "EPSG:7912", tt=2010.0)
    assert captured["src"] == "EPSG:6318+5703"


def test_transform_points_refuses_ambiguous_vertical():
    from groundcontrol.crs import transform_points
    import pytest as _pt
    g = _pts_gdf("EPSG:6318", vertical="EPSG:5703")
    g.loc[g.index[1], "vertical_crs"] = "EPSG:7968"  # mixed
    with _pt.raises(ValueError, match="uniform"):
        transform_points(g, "EPSG:7912", tt=2010.0)
    g2 = _pts_gdf("EPSG:6318")  # no vertical info at all
    with _pt.raises(ValueError, match="vertical"):
        transform_points(g2, "EPSG:7912", tt=2010.0)


def test_transform_points_requires_finite_tt():
    from groundcontrol.crs import transform_points
    import numpy as np
    import pytest as _pt
    with _pt.raises(ValueError, match="tt"):
        transform_points(_pts_gdf("EPSG:7912"), "EPSG:9989",
                         tt=np.array([2020.0, np.nan]))


# ---------------------------------------------------------------------------
# get_transformer warns on a route that is 1 m or worse, has no stated
# accuracy, or is a null operation between different datums
# ---------------------------------------------------------------------------

_ATL = (-84.48, 33.59, -84.38, 33.69)


def _weak_warnings(src, dst):
    import warnings as _w

    from groundcontrol.crs import get_transformer
    with _w.catch_warnings(record=True) as rec:
        _w.simplefilter("always")
        get_transformer(src, dst, aoi_bounds_4326=_ATL)
    return [str(r.message) for r in rec if "check the selected route" in str(r.message)]


def test_get_transformer_warns_on_cross_datum_null_operation():
    msgs = _weak_warnings("EPSG:6319", "EPSG:7661")     # NAD83(2011) -> WGS 84 (G1150)
    assert len(msgs) == 1
    assert "stated accuracy is 4 m" in msgs[0]
    assert "null operation between" in msgs[0]


def test_get_transformer_quiet_on_identity_and_projection():
    assert _weak_warnings("EPSG:6318", "EPSG:6318") == []          # null, same datum
    assert _weak_warnings("EPSG:6318", "EPSG:6342") == []          # a projection


def test_warn_weak_route_threshold_and_unknown(caplog):
    """Unit check of the rule on stand-in routes between two datums: 1 m or
    more and an unknown (-1, None) accuracy warn; 0.2 m does not."""
    import warnings as _w

    from groundcontrol.crs import LOW_ACCURACY_M, _warn_weak_route

    class Route:
        def __init__(self, acc):
            self.accuracy, self.definition, self.description = acc, "proj=pipeline", "r"

    assert LOW_ACCURACY_M == 1.0
    for acc, warns in ((0.2, False), (1.0, True), (11.735, True), (-1.0, True), (None, True)):
        with _w.catch_warnings(record=True) as rec:
            _w.simplefilter("always")
            _warn_weak_route("EPSG:6318", "EPSG:9000", Route(acc))
        assert bool(rec) is warns, acc


def test_warn_weak_route_unknown_accuracy_within_one_datum_is_quiet():
    """A projection or unit change has no accuracy: PROJ 9.9 reports -1 for
    EPSG:6318 -> EPSG:6342, PROJ 9.7 reports 0. Neither warns; the same -1
    across datums (horizontal or vertical) does."""
    import warnings as _w

    from groundcontrol.crs import _warn_weak_route

    class Route:
        accuracy, definition, description = -1.0, "proj=pipeline", "r"

    for src, dst, warns in (("EPSG:6318", "EPSG:6342", False),
                            ("EPSG:6318+5703", "EPSG:6342+5703", False),
                            ("EPSG:6318+5703", "EPSG:6318+6360", False),
                            ("EPSG:4326", "EPSG:32616", False),
                            ("EPSG:6318", "EPSG:4269", True),
                            ("EPSG:6318+5703", "EPSG:6318+3855", True)):
        with _w.catch_warnings(record=True) as rec:
            _w.simplefilter("always")
            _warn_weak_route(src, dst, Route())
        assert bool(rec) is warns, (src, dst)
