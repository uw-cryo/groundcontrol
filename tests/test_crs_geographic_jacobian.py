"""crs.geographic_jacobian against pyproj.Geod (no package map in the expected values)."""

import numpy as np
import pyproj
import pytest

from groundcontrol.crs import geographic_jacobian

LATS = [0.0, 30.0, 60.0, 80.0, 89.0, -45.0]
LONS = [0.0, 179.9999, -179.9999, 359.9]


def _geod_rates(geod, lon, lat, step=50.0):
    """Degrees of longitude per meter east and of latitude per meter north, by a
    central difference of +-``step`` meters with ``Geod.fwd``."""
    lon = np.asarray(lon, float)
    lat = np.asarray(lat, float)
    lo_e, _, _ = geod.fwd(lon, lat, np.full(lon.shape, 90.0), np.full(lon.shape, step))
    lo_w, _, _ = geod.fwd(lon, lat, np.full(lon.shape, -90.0), np.full(lon.shape, step))
    _, la_n, _ = geod.fwd(lon, lat, np.full(lon.shape, 0.0), np.full(lon.shape, step))
    _, la_s, _ = geod.fwd(lon, lat, np.full(lon.shape, 180.0), np.full(lon.shape, step))
    dlon = (lo_e - lo_w + 180.0) % 360.0 - 180.0
    return dlon / (2 * step), (la_n - la_s) / (2 * step)


@pytest.mark.parametrize("code", ["EPSG:4326", "EPSG:4269", "EPSG:4979"])
def test_against_geod_at_six_latitudes_and_four_longitudes(code):
    """Test 10. Relative 1e-6 against Geod central differences of 50 m. EPSG:4326
    and EPSG:4269 declare latitude first; row 0 is still longitude."""
    lon, lat = np.meshgrid(LONS, LATS)
    lon, lat = lon.ravel(), lat.ravel()
    A = geographic_jacobian(code, lon, lat)
    de, dn = _geod_rates(pyproj.CRS(code).get_geod(), lon, lat)
    np.testing.assert_allclose(A[:, 0, 0], de, rtol=1e-6)
    np.testing.assert_allclose(A[:, 1, 1], dn, rtol=1e-6)
    assert (A[:, 0, 1] == 0).all() and (A[:, 1, 0] == 0).all()
    # longitude per meter grows toward the pole; latitude per meter barely changes
    assert A[lat == 60, 0, 0][0] > 1.9 * A[lat == 60, 1, 1][0]


def test_refuses_beyond_89_degrees_and_non_geographic():
    with pytest.raises(ValueError, match="89"):
        geographic_jacobian("EPSG:4326", [0.0, 0.0], [10.0, 89.5])
    with pytest.raises(ValueError, match="89"):
        geographic_jacobian("EPSG:4326", 0.0, -89.01)
    with pytest.raises(ValueError, match="needs a geographic CRS"):
        geographic_jacobian("EPSG:32611", 0.0, 10.0)
    A = geographic_jacobian("EPSG:4326", [np.nan, 0.0], [10.0, np.nan])
    assert np.isnan(A).all()


def test_the_moon_uses_its_own_sphere():
    """IAU_2015:30100 (the Moon, a sphere of radius 1737.4 km) at latitude 20,
    against a Geod built from that CRS's ellipsoid. No Earth constant enters."""
    crs = pyproj.CRS("IAU_2015:30100")
    A = geographic_jacobian(crs, 10.0, 20.0)
    de, dn = _geod_rates(crs.get_geod(), [10.0], [20.0])
    np.testing.assert_allclose(A[0, 0], de[0], rtol=1e-6)
    np.testing.assert_allclose(A[1, 1], dn[0], rtol=1e-6)
    np.testing.assert_allclose(A[1, 1], np.degrees(1 / 1737400.0), rtol=1e-9)


def test_angular_unit_of_the_crs():
    """EPSG:4807 (NTF Paris) is in grads: 400 / 360 of the degree values on the same
    ellipsoid."""
    deg = pyproj.CRS.from_proj4("+proj=longlat +ellps=clrk80ign +no_defs")
    a_deg = geographic_jacobian(deg, 2.0, 46.0)
    a_gr = geographic_jacobian("EPSG:4807", 2.0, 46.0)
    np.testing.assert_allclose(a_gr[0, 0], a_deg[0, 0] * 400 / 360, rtol=1e-12)
    np.testing.assert_allclose(a_gr[1, 1], a_deg[1, 1] * 400 / 360, rtol=1e-12)
