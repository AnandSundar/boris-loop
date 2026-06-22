"""Tests for demo.py.

The demo is primarily exercised manually with a real API key; these
tests cover the failure modes a CI run can hit without one (missing
key, loop returns max_iters error) and a happy path with a stub.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest

import demo


def test_demo_exits_nonzero_when_api_key_missing(monkeypatch, capsys):
    """When ANTHROPIC_API_KEY is unset, main() exits 1 with a stderr message
    that names the env var (and never reaches the API)."""
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    # Use a tmp cwd so the chdir inside demo doesn't pollute the test dir.
    monkeypatch.chdir(Path(os.environ.get("TEMP", "/tmp")))

    rc = demo.main()

    assert rc == 1
    err = capsys.readouterr().err
    assert "ANTHROPIC_API_KEY" in err


def test_demo_exits_zero_on_successful_finish(monkeypatch, tmp_path, capsys):
    """With a stubbed loop, main() returns 0 and prints the result."""
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-test")
    monkeypatch.chdir(tmp_path)

    def stub_boris_loop(task, **kwargs):
        return "all done"

    # Patch the source: main() does `from boris import boris_loop` inside
    # its body, so patching the boris module reaches the import.
    monkeypatch.setattr("boris.boris_loop", stub_boris_loop)

    rc = demo.main()

    assert rc == 0
    err = capsys.readouterr().err
    assert "loop finished: all done" in err


def test_demo_exits_nonzero_on_max_iters(monkeypatch, tmp_path, capsys):
    """When the loop returns a max_iters error string, main() exits 1."""
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-test")
    monkeypatch.chdir(tmp_path)

    def stub_boris_loop(task, **kwargs):
        return "boris_loop: max_iters (20) reached without finish"

    monkeypatch.setattr("boris.boris_loop", stub_boris_loop)

    rc = demo.main()

    assert rc == 1


def test_demo_chdirs_to_script_dir(monkeypatch, tmp_path):
    """demo.main() changes cwd to the script directory so report.md lands
    next to demo.py regardless of where the user invokes from."""
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-test")
    # Start in a different cwd; main() should chdir to demo's directory.
    monkeypatch.chdir(tmp_path)

    # Use a stub that doesn't actually run the loop.
    monkeypatch.setattr("boris.boris_loop", lambda task, **kw: "ok")

    demo.main()

    # After main(), the cwd is the demo's directory.
    assert Path.cwd().resolve() == Path(demo.__file__).resolve().parent
