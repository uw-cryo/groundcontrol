"""Weighted kernel statistics, as a pure-array function. Oracles: numpy and hand values."""

import numpy as np
import pytest

from groundcontrol.accuracy import NMAD_CONSTANT
from groundcontrol.sample import KERNEL_STATS, _check_stats, _kernel_stats, _weighted_median

ALL = KERNEL_STATS


def _one(z, w, stats=ALL, mvf=0.0):
    out = _kernel_stats(np.array([z], float), np.array([w], float), stats, mvf)
    return {k: v[0] for k, v in out.items()}


def test_equal_weights_give_numpy_median_exactly():
    """Test 11. Equal weights of any constant equal numpy.median, over 20,000
    random draws of 1 to 40 values, exactly."""
    rng = np.random.default_rng(0)
    done = 0
    for n in range(1, 41):
        m = 500
        z = rng.normal(1500.0, 30.0, size=(m, n)).round(rng.integers(0, 4))
        c = 10.0 ** rng.uniform(-8, 3, size=(m, 1))
        got = _weighted_median(z, np.broadcast_to(c, z.shape).copy())
        np.testing.assert_array_equal(got, np.median(z, axis=1))
        done += m
    assert done == 20000


def test_integer_multiple_weights_give_the_repeated_median_exactly():
    """Test 11. Weights k_i times a constant equal numpy.median(numpy.repeat(z, k)),
    over 20,000 random draws, exactly."""
    rng = np.random.default_rng(1)
    for i in range(20000):
        n = int(rng.integers(1, 12))
        z = rng.normal(0.0, 5.0, n).round(int(rng.integers(0, 3)))
        k = rng.integers(1, 6, n)
        c = 10.0 ** rng.uniform(-6, 2)
        got = _weighted_median(z[None], (k * c)[None].astype(float))[0]
        assert got == np.median(np.repeat(z, k)), (i, z, k, c)


@pytest.mark.parametrize("z,w,expected", [
    ([10, 20], [1, 1], 15.0),
    ([10, 20], [1, 1e-6], 10.0),
    ([10, 20, 30], [1, 1.5, 1e-3], 20.0),
    ([10, 20, 30], [1, 1.5, 1e-6], 20.0),
    ([10, 20, 30], [1, 1.5, 1e-12], 20.0),
    ([10, 20, 30], [1, 1e-12, 1], 20.0),
])
def test_weighted_median_fixed_cases(z, w, expected):
    """Test 11, hand values. [10, 20] with weights [1, 1e-6] is 10, where a median
    that splits every tie between neighbors returns 15."""
    assert _weighted_median(np.array([z], float), np.array([w], float))[0] == expected


def test_nmad_is_the_weighted_median_of_absolute_deviations():
    z, w = [1.0, 2.0, 4.0, 8.0, 100.0], [1.0, 1.0, 1.0, 1.0, 1.0]
    r = _one(z, w)
    assert r["median"] == 4.0
    assert r["nmad"] == pytest.approx(NMAD_CONSTANT * np.median(np.abs(np.array(z) - 4.0)))


def test_stdev_population_form():
    """Test 12. Equal weights: numpy.std to 1e-12. Two pixels, values 0 and 10,
    weights 1 and 3: mean 7.5, stdev sqrt(18.75)."""
    rng = np.random.default_rng(2)
    z = rng.normal(100.0, 3.0, size=(200, 17))
    out = _kernel_stats(z, np.full(z.shape, 0.37), ("stdev", "mean"), 1.0)
    np.testing.assert_allclose(out["stdev"], np.std(z, axis=1), rtol=1e-12)
    np.testing.assert_allclose(out["mean"], np.mean(z, axis=1), rtol=1e-14)
    r = _one([0.0, 10.0], [1.0, 3.0])
    assert r["mean"] == 7.5 and r["stdev"] == pytest.approx(np.sqrt(18.75), rel=1e-15)


def test_one_pixel_has_zero_spread():
    r = _one([7.0], [0.3])
    assert r["stdev"] == 0.0 and r["nmad"] == 0.0 and r["mean"] == 7.0 and r["count"] == 1


def test_a_constant_kernel_returns_its_value_exactly():
    """Any weights on a constant kernel give the value itself and a spread of 0."""
    rng = np.random.default_rng(3)
    z = np.full((300, 25), 1500.37)
    w = rng.uniform(1e-6, 1.0, z.shape)
    out = _kernel_stats(z, w, ALL, 0.0)
    for name in ("mean", "median", "min", "max"):
        assert (out[name] == 1500.37).all(), name
    assert (out["stdev"] == 0.0).all() and (out["nmad"] == 0.0).all()


def test_negative_heights_and_min_max():
    """Test 13, array part. An all-negative kernel (-86 m) is ordinary data; min and
    max are unweighted over pixels with positive weight."""
    z = [-86.0, -86.5, -85.25, -90.0]
    r = _one(z, [1.0, 0.5, 0.25, 0.0])
    assert r["min"] == -86.5 and r["max"] == -85.25 and r["count"] == 3
    assert r["mean"] == pytest.approx((-86.0 - 0.5 * 86.5 - 0.25 * 85.25) / 1.75, rel=1e-15)


def test_full_rule_and_fraction():
    """valid_fraction is exactly 1.0 when no counted pixel is invalid, whatever the
    weights add up to; one invalid counted pixel makes it < 1. An invalid pixel of
    weight 0 does not count."""
    z = np.array([[1.0, 2.0, np.nan, 4.0]])
    full = _kernel_stats(z, np.array([[0.3, 0.9, 0.0, 0.01]]), ("mean",), 1.0)
    assert full["valid_fraction"][0] == 1.0 and np.isfinite(full["mean"][0])
    part = _kernel_stats(z, np.array([[0.3, 0.9, 1.8e-3, 0.01]]), ("mean",), 1.0)
    assert 0.99 < part["valid_fraction"][0] < 1.0 and np.isnan(part["mean"][0])
    assert part["count"][0] == 3
    loose = _kernel_stats(z, np.array([[0.3, 0.9, 1.8e-3, 0.01]]), ("mean",), 0.99)
    assert np.isfinite(loose["mean"][0])
    none = _kernel_stats(np.array([[np.nan, np.nan]]), np.array([[1.0, 1.0]]), ALL, 0.0)
    assert none["count"][0] == 0 and none["valid_fraction"][0] == 0.0
    assert all(np.isnan(none[k][0]) for k in ALL)


def test_offsets_are_weighted_pixel_centers():
    z = np.array([[1.0, 2.0, np.nan]])
    w = np.array([[1.0, 3.0, 1.0]])
    dx, dy = np.array([[-1.0, 1.0, 5.0]]), np.array([[0.5, 0.5, 9.0]])
    out = _kernel_stats(z, w, ("mean",), 0.0, dx, dy)
    assert out["off_x"][0] == 0.5 and out["off_y"][0] == 0.5


def test_stat_names_are_checked():
    with pytest.raises(ValueError, match="valid names"):
        _check_stats(("mean", "p90"))
    with pytest.raises(ValueError, match="empty"):
        _check_stats(())
    with pytest.raises(ValueError, match="sequence of names"):
        _check_stats("mean")
    assert _check_stats(["median", "nmad"]) == ("median", "nmad")
