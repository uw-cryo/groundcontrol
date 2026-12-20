"""The linear point mode's interpolation step equals xarray's, bit for bit.

Until 0.5 each read group went through ``xarray.DataArray.interp``. The sampler
now calls the same scipy interpolator directly. These tests hold the two equal
in value and in which points are NaN, on random grids with voids, with query
points on pixel centers, outside the outer centers, and beside voids.
"""
import numpy as np
import pytest
import xarray as xr

from groundcontrol.sample import _bilinear


def _xarray(a, xc, yc, xq, yq):
    da = xr.DataArray(a, coords={"y": yc, "x": xc}, dims=("y", "x"))
    return da.interp(x=xr.DataArray(xq, dims="z"), y=xr.DataArray(yq, dims="z"),
                     method="linear").values


@pytest.mark.parametrize("pixel", [0.5, 1.0, 1.7409, 30.0, 1.0 / 3600.0])
def test_equals_xarray_interp_bit_for_bit(pixel):
    rng = np.random.default_rng(int(pixel * 1e6))
    points = finite = 0
    for _ in range(40):
        ny, nx = rng.integers(2, 60, 2)
        xc = rng.uniform(-1e6, 1e6) + (np.arange(nx) + 0.5) * pixel
        yc = rng.uniform(-5e6, 5e6) + (np.arange(ny) + 0.5) * pixel * rng.choice([1.0, 1.3])
        a = rng.normal(1000.0, 300.0, (ny, nx))
        a[rng.random((ny, nx)) < 0.03] = np.nan
        n = 400
        xq = rng.uniform(xc[0] - pixel, xc[-1] + pixel, n)
        yq = rng.uniform(yc[0] - pixel, yc[-1] + pixel, n)
        xq[:40] = xc[rng.integers(0, nx, 40)]            # exactly on pixel centers
        yq[20:60] = yc[rng.integers(0, ny, 40)]
        want = _xarray(a, xc, yc, xq, yq)
        got = _bilinear(a, xc, yc, xq, yq)
        np.testing.assert_array_equal(got, want)         # NaN positions included
        points += n
        finite += int(np.isfinite(got).sum())
    assert points == 16000 and finite > 4000             # the comparison held real values


def test_a_void_beside_the_point_gives_nan_also_at_zero_weight():
    xc, yc = np.arange(4) + 0.5, np.arange(3) + 0.5
    a = np.arange(12, dtype="float64").reshape(3, 4)
    a[1, 2] = np.nan
    # exactly on center (1.5, 1.5): the interval to the right holds the void at weight 0
    got = _bilinear(a, xc, yc, np.array([1.5, 0.75]), np.array([1.5, 0.75]))
    assert np.isnan(got[0])
    assert got[1] == _xarray(a, xc, yc, np.array([0.75]), np.array([0.75]))[0]


def test_outside_the_outer_centers_is_nan():
    xc, yc = np.arange(4) + 0.5, np.arange(3) + 0.5
    a = np.ones((3, 4))
    got = _bilinear(a, xc, yc, np.array([0.25, 3.75, 2.0, 2.0, 2.0]),
                    np.array([1.0, 1.0, 0.25, 2.75, 1.0]))
    assert np.isnan(got[:4]).all() and got[4] == 1.0


@pytest.mark.parametrize("shape", [(1, 5), (5, 1), (1, 1)])
def test_one_pixel_wide_window_keeps_the_xarray_rule(shape):
    ny, nx = shape
    xc, yc = np.arange(nx) + 0.5, np.arange(ny) + 0.5
    a = np.arange(ny * nx, dtype="float64").reshape(shape) + 7.0
    xq, yq = np.array([xc[0], xc[-1]]), np.array([yc[0], yc[-1]])
    try:
        want = _xarray(a, xc, yc, xq, yq)
    except Exception as err:                             # the rule may be a refusal
        with pytest.raises(type(err)):
            _bilinear(a, xc, yc, xq, yq)
        return
    np.testing.assert_array_equal(_bilinear(a, xc, yc, xq, yq), want)
