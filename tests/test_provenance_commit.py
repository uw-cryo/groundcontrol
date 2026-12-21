"""The provenance record names the commit of the code that wrote it.

The version string alone cannot tell a tagged release from an untagged commit
that still carries the previous version, so the record also holds the commit.
"""
import json
import re
import subprocess
from pathlib import Path

import pytest

from groundcontrol import io

REPO = Path(io.__file__).resolve().parents[2]


def _in_checkout():
    try:
        subprocess.run(["git", "-C", str(REPO), "rev-parse", "HEAD"], capture_output=True,
                       check=True, timeout=10)
        return (REPO / "pyproject.toml").exists()
    except (OSError, subprocess.SubprocessError):
        return False


def test_environment_has_the_commit_key():
    env = io._environment()
    assert "groundcontrol_commit" in env
    c = env["groundcontrol_commit"]
    assert c is None or re.fullmatch(r"[0-9a-f]{40}(\+dirty)?", c)
    json.dumps(env)


@pytest.mark.skipif(not _in_checkout(), reason="not running from a git checkout")
def test_checkout_reports_its_head():
    head = subprocess.run(["git", "-C", str(REPO), "rev-parse", "HEAD"], capture_output=True,
                          text=True, check=True).stdout.strip()
    assert io.package_commit().removesuffix("+dirty") == head


def test_pep610_commit_when_not_a_checkout(monkeypatch):
    def no_git(*a, **k):
        raise FileNotFoundError("git")
    monkeypatch.setattr(io.subprocess, "run", no_git)

    class Dist:
        def read_text(self, name):
            assert name == "direct_url.json"
            return json.dumps({"url": "https://example.org/x.git",
                               "vcs_info": {"vcs": "git", "commit_id": "a" * 40}})
    import importlib.metadata as md
    monkeypatch.setattr(md, "distribution", lambda name: Dist())
    assert io.package_commit() == "a" * 40


def test_none_for_a_plain_install(monkeypatch):
    def no_git(*a, **k):
        raise FileNotFoundError("git")
    monkeypatch.setattr(io.subprocess, "run", no_git)

    class Dist:
        def read_text(self, name):
            return None
    import importlib.metadata as md
    monkeypatch.setattr(md, "distribution", lambda name: Dist())
    assert io.package_commit() is None


def test_checkout_imported_through_pythonpath(tmp_path):
    """A package in a git work tree, found on sys.path with no install at all."""
    import os
    import sys
    pkg = tmp_path / "src" / "gc_demo_pkg"
    pkg.mkdir(parents=True)
    (pkg / "__init__.py").write_text("x = 1\n")
    env = dict(os.environ, GIT_AUTHOR_NAME="t", GIT_AUTHOR_EMAIL="t@example.org",
               GIT_COMMITTER_NAME="t", GIT_COMMITTER_EMAIL="t@example.org")

    def git(*a):
        return subprocess.run(["git", "-C", str(tmp_path), *a], capture_output=True, text=True,
                              check=True, env=env).stdout.strip()
    try:
        git("init", "-q")
    except (OSError, subprocess.SubprocessError):
        pytest.skip("git is not available")
    git("add", "-A")
    git("commit", "-q", "-m", "one")
    head = git("rev-parse", "HEAD")
    sys.path.insert(0, str(tmp_path / "src"))
    try:
        assert io.package_commit("gc_demo_pkg") == head
        (pkg / "__init__.py").write_text("x = 2\n")
        assert io.package_commit("gc_demo_pkg") == head + "+dirty"
    finally:
        sys.path.remove(str(tmp_path / "src"))


def test_missing_package_and_failing_git_give_none(monkeypatch):
    assert io.package_commit("no_such_package_gc_xyz") is None

    def boom(*a, **k):
        raise subprocess.CalledProcessError(128, "git")
    monkeypatch.setattr(io.subprocess, "run", boom)
    import importlib.metadata as md

    def no_dist(name):
        raise md.PackageNotFoundError(name)
    monkeypatch.setattr(md, "distribution", no_dist)
    assert io.package_commit() is None
