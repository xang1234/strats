"""Fixtures that more than one test module uses."""

import os
import sys
import types

import pytest
from test_execution import FakeTWS
from test_gates import git

from strats.execution import ibkr


@pytest.fixture
def repo(tmp_path, monkeypatch):
    for key, value in {
        "GIT_CONFIG_GLOBAL": os.devnull,
        "GIT_CONFIG_NOSYSTEM": "1",
        "GIT_AUTHOR_NAME": "test",
        "GIT_AUTHOR_EMAIL": "test@example.com",
        "GIT_COMMITTER_NAME": "test",
        "GIT_COMMITTER_EMAIL": "test@example.com",
    }.items():
        monkeypatch.setenv(key, value)
    root = tmp_path / "research"
    root.mkdir()
    git(root, "init", "-q")
    (root / ".gitignore").write_text("__pycache__/\n")
    return root


@pytest.fixture
def tws(monkeypatch):
    """A FakeTWS behind a stand-in ib_async module, so IBKR() connects to it."""
    tws = FakeTWS()
    module = types.ModuleType("ib_async")
    module.IB = lambda: tws
    module.Order = module.Contract = types.SimpleNamespace
    module.RequestError = type("RequestError", (Exception,), {})
    monkeypatch.setitem(sys.modules, "ib_async", module)
    monkeypatch.setattr(ibkr, "ACK_SECONDS", 0.05)
    return tws
