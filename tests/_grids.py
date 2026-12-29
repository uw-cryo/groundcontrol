"""Where the tests find a PROJ grid file, the mark that skips a test without it, and PROJ's
version.

With the PROJ network on, PROJ reads parts of a remote grid and never stores the file, so a
test that reads a grid itself would find nothing to read. ``grid_path`` then fetches the whole
file once into the PROJ user-writable directory, with the package's own fetch code. With the
network off a missing grid is None, and a test marked ``needs_grids`` is skipped (conftest.py).
"""
import os

import pyproj
import pytest
from pyproj.sync import get_proj_endpoint

from groundcontrol import transform as T

G18, G12A, G12B = "us_noaa_g2018u0.tif", "us_noaa_g2012ba0.tif", "us_noaa_g2012bu0.tif"
E08, E96 = "us_nga_egm08_25.tif", "us_nga_egm96_15.tif"
NADCON = ("us_noaa_nadcon5_nad83_1986_nad83_harn_conus.tif",
          "us_noaa_nadcon5_nad83_harn_nad83_fbn_conus.tif",
          "us_noaa_nadcon5_nad83_fbn_nad83_2007_conus.tif",
          "us_noaa_nadcon5_nad83_2007_nad83_2011_conus.tif")

#: NGVD29 to NAVD88 in the western US, and the geoid model of NAD83(HARN)
NGVD29 = ("us_noaa_vertconw.tif", "us_noaa_g1999u01.tif")

PROJ_VERSION = tuple(int(v) for v in pyproj.proj_version_str.split(".")[:2])

#: read once: a test may change the environment or refresh PROJ later on
NETWORK = pyproj.network.is_network_enabled()

_FOUND = {}


def _installed(name):
    dirs = [pyproj.datadir.get_user_data_dir(), *pyproj.datadir.get_data_dir().split(os.pathsep)]
    for d in dirs:
        path = os.path.join(d, name)
        if os.path.isfile(path):
            return path
    return None


def grid_path(name):
    """The local path of the PROJ grid ``name``, or None where it cannot be had.

    A fetch that fails raises, for every test that asks: a skip would read as if the grid
    comparisons had nothing to say.
    """
    if name not in _FOUND:
        path = _installed(name)
        if path is None and NETWORK:
            grid = {"name": name, "url": f"{get_proj_endpoint()}/{name}",
                    "direct_download": True, "open_license": True}
            try:
                path = T._fetch_grids([grid], "auto", {})[0]["path"]
                T._refresh_proj()
            except T.MissingGridError as exc:
                path = exc
        _FOUND[name] = path
    if isinstance(_FOUND[name], Exception):
        raise _FOUND[name]
    return _FOUND[name]


def needs_grids(*names):
    """Skip the test (or the one parameter set) unless every grid is a local file."""
    return pytest.mark.proj_grids(*names)
