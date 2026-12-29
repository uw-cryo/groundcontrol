"""What every test gets: a package cache of its own, no HTTP, and the grids it names.

Without these a result would depend on the files earlier runs left on the machine.
"""
import urllib.request
from urllib.parse import urlsplit

import pytest
import requests
from pyproj.sync import get_proj_endpoint

from _grids import grid_path
from _motion_helpers import write_station_table, write_step_catalog


def pytest_configure(config):
    config.addinivalue_line(
        "markers", "proj_grids(*names): PROJ grid files the test reads as local files")


def pytest_runtest_setup(item):
    names = {n for mark in item.iter_markers("proj_grids") for n in mark.args}
    missing = sorted(n for n in names if grid_path(n) is None)
    if missing:
        pytest.skip(f"PROJ grid(s) not installed and the PROJ network is off: {missing}")


@pytest.fixture(scope="session")
def _session_cache(tmp_path_factory):
    """Holds a station velocity table with no station near any test, and nothing else.

    The fetch command reads that table for every site and carries on without it. Its tests
    are about other things and do not supply one.
    """
    cache = tmp_path_factory.mktemp("groundcontrol_cache")
    write_station_table(cache)
    return cache


@pytest.fixture(autouse=True)
def _isolated(request, _session_cache):
    """A cache directory of the test session, and an HTTP request fails the test that made it.

    The package sends HTTP through requests and urllib. The stop is below ``requests.get``,
    so a test that replaces ``requests.get`` sees no difference. ``pytest.fail`` raises a
    BaseException, which code that handles a failed fetch with ``except Exception`` lets
    through. PROJ reads its grids in C and is not affected; whole grid files from the PROJ
    server are let through too. Tests marked ``network`` keep the machine's cache and HTTP.
    """
    if request.node.get_closest_marker("network"):
        yield
        return
    grids = urlsplit(get_proj_endpoint()).hostname

    def check(url):
        if urlsplit(url).hostname != grids:
            pytest.fail(f"{request.node.nodeid} sent an HTTP request to {url}. Give the test its "
                        "own input, or mark it 'network'.")

    send, open_ = requests.Session.send, urllib.request.OpenerDirector.open

    def checked_send(self, prepared, *args, **kwargs):
        check(prepared.url)
        return send(self, prepared, *args, **kwargs)

    def checked_open(self, fullurl, *args, **kwargs):
        check(fullurl if isinstance(fullurl, str) else fullurl.full_url)
        return open_(self, fullurl, *args, **kwargs)

    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("GROUNDCONTROL_CACHE_DIR", str(_session_cache))
        mp.setattr(requests.Session, "send", checked_send)
        mp.setattr(urllib.request.OpenerDirector, "open", checked_open)
        yield


@pytest.fixture
def step_catalog(tmp_path_factory, monkeypatch):
    """A package cache that holds a step catalog with no event at the tests' stations."""
    cache = tmp_path_factory.mktemp("step_catalog")
    write_step_catalog(cache)
    monkeypatch.setenv("GROUNDCONTROL_CACHE_DIR", str(cache))
    return cache
