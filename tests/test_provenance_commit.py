"""The provenance record names the commit of the code that wrote it.

The version string alone cannot tell a tagged release from an untagged commit
that still carries the previous version, so the record also holds the commit.
"""
import json
import os
import re
import subprocess
from pathlib import Path

import pytest

from groundcontrol import io

REPO = Path(io.__file__).resolve().parents[2]
# git sets these for a hook; with them set, a git call here would act on the caller's repository
_ENV = {k: v for k, v in os.environ.items()
        if k not in ("GIT_DIR", "GIT_WORK_TREE", "GIT_INDEX_FILE")}


def _in_checkout():
    try:
        # the work tree must track the package: unpacked source inside another repo is not one
        subprocess.run(["git", "-C", str(Path(io.__file__).parent), "ls-files", "--error-unmatch",
                        "io.py"], capture_output=True, check=True, timeout=10, env=_ENV)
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
                          text=True, check=True, env=_ENV).stdout.strip()
    assert io.package_commit().removesuffix("+dirty") == head


def test_pep610_commit_when_not_a_checkout(monkeypatch):
    def no_git(*a, **k):
        raise FileNotFoundError("git")
    monkeypatch.setattr(io.subprocess, "run", no_git)

    import groundcontrol

    class Dist:
        files = ["groundcontrol/__init__.py"]

        def locate_file(self, f):
            return Path(groundcontrol.__file__).parents[1] / f

        def read_text(self, name):
            assert name == "direct_url.json"
            return json.dumps({"url": "https://example.org/x.git",
                               "vcs_info": {"vcs": "git", "commit_id": "a" * 40}})
    import importlib.metadata as md
    monkeypatch.setattr(md, "distribution", lambda name: Dist())
    assert io.package_commit() == "a" * 40


def test_a_revision_of_another_vcs_is_not_a_git_commit(monkeypatch):
    def no_git(*a, **k):
        raise FileNotFoundError("git")
    monkeypatch.setattr(io.subprocess, "run", no_git)

    import groundcontrol

    class Dist:
        files = ["groundcontrol/__init__.py"]

        def locate_file(self, f):
            return Path(groundcontrol.__file__).parents[1] / f

        def read_text(self, name):
            return json.dumps({"url": "https://example.org/x",
                               "vcs_info": {"vcs": "hg", "commit_id": "d" * 40}})
    import importlib.metadata as md
    monkeypatch.setattr(md, "distribution", lambda name: Dist())
    assert io.package_commit() is None


def test_a_shadowed_install_is_not_reported(monkeypatch, tmp_path):
    """Code imported from an untracked tree, with a git-URL install of the same name elsewhere."""
    def no_git(*a, **k):
        raise FileNotFoundError("git")
    monkeypatch.setattr(io.subprocess, "run", no_git)

    class Dist:
        files = ["groundcontrol/__init__.py"]

        def locate_file(self, f):
            return tmp_path / "site-packages" / f

        def read_text(self, name):
            return json.dumps({"url": "https://example.org/x.git",
                               "vcs_info": {"vcs": "git", "commit_id": "b" * 40}})
    import importlib.metadata as md
    monkeypatch.setattr(md, "distribution", lambda name: Dist())
    assert io.package_commit() is None


@pytest.mark.skipif(not _in_checkout(), reason="not running from a git checkout")
def test_unreadable_work_tree_state_gives_none(monkeypatch):
    """HEAD is read but the status call fails: no commit is reported as clean on a guess."""
    real = subprocess.run

    def run(cmd, *a, **k):
        if "status" in cmd:
            raise subprocess.TimeoutExpired(cmd, 10)
        return real(cmd, *a, **k)
    monkeypatch.setattr(io.subprocess, "run", run)

    class Dist:
        files = ["groundcontrol/__init__.py"]

        def locate_file(self, f):
            return Path(io.__file__).parents[1] / f

        def read_text(self, name):
            return json.dumps({"vcs_info": {"vcs": "git", "commit_id": "c" * 40}})
    import importlib.metadata as md
    monkeypatch.setattr(md, "distribution", lambda name: Dist())
    assert io.package_commit() is None


def test_none_for_a_plain_install(monkeypatch):
    def no_git(*a, **k):
        raise FileNotFoundError("git")
    monkeypatch.setattr(io.subprocess, "run", no_git)

    import groundcontrol

    class Dist:
        files = ["groundcontrol/__init__.py"]
        asked = []

        def locate_file(self, f):
            return Path(groundcontrol.__file__).parents[1] / f

        def read_text(self, name):
            self.asked.append(name)
            return None
    import importlib.metadata as md
    monkeypatch.setattr(md, "distribution", lambda name: Dist())
    assert io.package_commit() is None
    assert Dist.asked == ["direct_url.json"]  # the owning distribution was asked, and has none


def test_checkout_imported_through_pythonpath(tmp_path):
    """A package in a git work tree, found on sys.path with no install at all."""
    import sys
    pkg = tmp_path / "src" / "gc_demo_pkg"
    pkg.mkdir(parents=True)
    (pkg / "__init__.py").write_text("x = 1\n")
    env = dict(_ENV, GIT_AUTHOR_NAME="t", GIT_AUTHOR_EMAIL="t@example.org",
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
