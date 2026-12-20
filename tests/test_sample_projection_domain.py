"""Grid coordinates that are no place on the ellipsoid.

A projected raster can hold pixels whose coordinates PROJ cannot invert, or
inverts to a longitude and latitude its forward projection then refuses. The
samplers refuse such a point with a ValueError that names the cause, and
``sample_gradient(frame="grid")`` returns NaN window extents there.
"""
import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin

from groundcontrol.sample import sample_gradient, sample_kernel

UTM = "EPSG:32610"
#: finite inverse (lon 153.0, lat 5.7), but PROJ's forward UTM refuses that longitude
REFUSED = (-16197335.272902902, -34683422.453759916)
#: no inverse at all: PROJ returns inf
NO_INVERSE = (-1.62e7, -4.16e7)


def _raster(path, center, px=1000.0, n=64):
    yy, xx = np.mgrid[0:n, 0:n]
    with rasterio.open(path, "w", driver="GTiff", height=n, width=n, count=1, dtype="float32",
                       crs=UTM, transform=from_origin(center[0] - px * n / 2,
                                                      center[1] + px * n / 2, px, px)) as d:
        d.write((2.0 * xx + 3.0 * yy).astype("float32"), 1)
    return str(path)


@pytest.mark.parametrize("center", [REFUSED, NO_INVERSE])
def test_true_frame_refuses_with_the_cause(tmp_path, center):
    p = _raster(tmp_path / "far.tif", center)
    x, y = np.array([center[0]]), np.array([center[1]])
    with pytest.raises(ValueError, match="outside the projection's domain"):
        sample_kernel(p, x, y, points_crs=UTM, shape="rectangle", length=3000.0, width=3000.0,
                      azimuth=0.0)
    with pytest.raises(ValueError, match="outside the projection's domain"):
        sample_gradient(p, x, y, points_crs=UTM, length=3000.0)


@pytest.mark.parametrize("center", [REFUSED, NO_INVERSE])
def test_grid_frame_gradient_has_nan_extents(tmp_path, center):
    p = _raster(tmp_path / "far.tif", center)
    x, y = np.array([center[0]]), np.array([center[1]])
    out = sample_gradient(p, x, y, points_crs=UTM, k=1, frame="grid")
    assert out["count"][0] == 9
    np.testing.assert_allclose(out["dzdx"][0], 2.0 / 1000.0, rtol=1e-6)
    np.testing.assert_allclose(out["dzdy"][0], -3.0 / 1000.0, rtol=1e-6)
    assert np.isnan(out["window_x"][0]) and np.isnan(out["window_y"][0])
