"""Shared fixtures for the motion tests: station tables, points and independent truth.

Nothing here calls groundcontrol. Expected positions come from an ECEF move written out
below and from bare pyproj conversions, so a test that compares the package with these
numbers can fail when the package's own move or conversion is wrong.
"""
import numpy as np
import pandas as pd
import pyproj

ITRF2020, ITRF2014, NAD83 = "EPSG:9989", "EPSG:7912", "EPSG:6319"
LON0, LAT0 = -122.3, 37.7
SITE = (LON0, LAT0, 50.0)
V = np.array([-0.0321, 0.0145, -0.004])   # ITRF station velocity (east, north, up), m/yr
A, F = 6378137.0, 1 / 298.257222101       # GRS80, the ellipsoid of all three frames

#: three points over 500 km from every station of ``_stations()``
FAR = (np.array([LON0 + 6.0, LON0 + 7.0, LON0 + 8.0]), np.array([LAT0, LAT0 + 1.0, LAT0 - 1.0]),
       np.array([30.0, 40.0, 50.0]))

#: the statement that comes with a correction's motion term
SOURCE = {"table_version": "t1", "table_md5": "0" * 32, "term_version": "m1",
          "term_sha256": "1" * 64, "reference_epoch": 2010.0,
          "frame_pair": ["EPSG:9989", "EPSG:6319"],
          "velocity_source": {"name": "test", "station_frame": "IGS14"},
          "averaging_rule": "test rule", "epoch_convention": "decimal year", "up_usable": False}


# ---- independent truth -------------------------------------------------------------------

def _ecef(lon, lat, h):
    lam, phi = np.radians(lon), np.radians(lat)
    e2 = F * (2 - F)
    n = A / np.sqrt(1 - e2 * np.sin(phi) ** 2)
    return np.array([(n + h) * np.cos(phi) * np.cos(lam), (n + h) * np.cos(phi) * np.sin(lam),
                     (n * (1 - e2) + h) * np.sin(phi)])


_BACK = pyproj.Transformer.from_pipeline(
    "+proj=pipeline +step +inv +proj=cart +ellps=GRS80 +step +proj=unitconvert +xy_in=rad "
    "+xy_out=deg")


def _moved(lon, lat, h, e, n, u):
    """The geodetic position after an east, north, up displacement (m)."""
    lam, phi = np.radians(lon), np.radians(lat)
    x, y, z = _ecef(lon, lat, h)
    x = x - np.sin(lam) * e - np.sin(phi) * np.cos(lam) * n + np.cos(phi) * np.cos(lam) * u
    y = y + np.cos(lam) * e - np.sin(phi) * np.sin(lam) * n + np.cos(phi) * np.sin(lam) * u
    z = z + np.cos(phi) * n + np.sin(phi) * u
    return _BACK.transform(x, y, z)


def _enu(lon0, lat0, h0, lon1, lat1, h1):
    """East, north, up (m) from the first position to the second."""
    d = _ecef(np.asarray(lon1), np.asarray(lat1), np.asarray(h1)) - _ecef(lon0, lat0, h0)
    lam, phi = np.radians(lon0), np.radians(lat0)
    return np.array([
        -np.sin(lam) * d[0] + np.cos(lam) * d[1],
        -np.sin(phi) * np.cos(lam) * d[0] - np.sin(phi) * np.sin(lam) * d[1] + np.cos(phi) * d[2],
        np.cos(phi) * np.cos(lam) * d[0] + np.cos(phi) * np.sin(lam) * d[1] + np.sin(phi) * d[2]])


def _err_rows(got, want):
    """3D distance (m) between two sets of geodetic positions, per point."""
    d = _ecef(*(np.asarray(v, float) for v in got)) - _ecef(*(np.asarray(v, float) for v in want))
    return np.sqrt((d ** 2).sum(axis=0))


def _err_m(got, want):
    """Largest 3D distance (m) between two sets of geodetic positions."""
    return float(_err_rows(got, want).max())


def _pj(src, dst, lon, lat, h, t):
    """The bare pyproj conversion at epoch ``t`` (one value or one per point)."""
    tr = pyproj.Transformer.from_crs(src, dst, always_xy=True)
    return tr.transform(lon, lat, h, np.broadcast_to(np.asarray(t, float), np.shape(lon)))[:3]


def _frame_rate(src, dst, epoch, at=SITE):
    """East, north, up velocity (m/yr) in ``dst`` of a point fixed in ``src``."""
    return _enu(*_pj(src, dst, *at, epoch - 0.5), *_pj(src, dst, *at, epoch + 0.5))


# ---- inputs ------------------------------------------------------------------------------

def _stations(v=V, lon0=LON0, lat0=LAT0, frame="IGS14", grad=0.0):
    d = np.array([-0.2, -0.1, 0.0, 0.1, 0.2, 0.15])
    st = pd.DataFrame({"sta": list("ABCDEF"), "lon": lon0 + d, "lat": lat0 + d[::-1] * 0.7,
                       "vel_e": v[0] + grad * d, "vel_n": v[1] - grad * d,
                       "vel_u": v[2] + 0.2 * grad * d})
    st.attrs["frame"] = frame
    return st


def _points(n=5, lon0=LON0, lat0=LAT0):
    return (lon0 + np.linspace(-0.03, 0.03, n), lat0 + np.linspace(-0.02, 0.02, n),
            np.linspace(10.0, 90.0, n))


def write_step_catalog(cache, text=None):
    """Write the NGL step catalog a package cache directory holds.

    By default one earthquake at a station of no test's table: the catalog can be read and
    lists nothing for the stations in range.
    """
    path = cache / "ngl_steps.txt"
    path.write_text("ZZZZ  19JUL06  2    800.000    388.000 7.1 ci38457511\n"
                    if text is None else text)
    return path


def write_station_table(cache):
    """Write the MIDAS velocity table a package cache directory holds: one station, in the
    South Pacific, far from every test's points."""
    fields = ["ZZZZ", "MIDAS5", "2008.0", "2024.0", "16.0", "5800", "5700", "5000",
              "0.01", "0.01", "0.01", "0.0002", "0.0002", "0.0008", "0", "0", "0",
              "0.01", "0.01", "0.01", "0.002", "0.002", "0.006", "1", "-45.0", "-130.0", "10.0"]
    path = cache / "ngl_midas_IGS14.txt"
    path.write_text(" ".join(fields) + "\n")
    return path


def assert_same_positions(got, want):
    """Two sets of (longitude, latitude, height) are one set, to floating-point error.

    For positions computed in different calls or array sizes: numpy may take another code
    path for them and change the last bits. A height goes through Earth-centered coordinates,
    where one float64 step is 0.9e-9 m, so the bound is ten steps. NaN matches NaN.
    """
    assert len(got) == len(want) == 3
    for a, b, atol in zip(got, want, (1e-12, 1e-12, 1e-8)):
        np.testing.assert_allclose(a, b, rtol=0, atol=atol)


class Plate:
    """A plate model that varies with longitude and has no up rate."""
    name = "test plate"

    def velocity_enu(self, lon, lat, h=0.0):
        k = np.asarray(lon, float) - LON0
        return 0.010 + 0.001 * k, -0.020 + 0.002 * k, np.zeros(np.size(lon))
