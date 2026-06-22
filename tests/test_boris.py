"""Tests for the core loop in boris.py.

Covers:
- single-iteration finish, multi-iteration finish, text-only final
- verbose=True vs verbose=False stderr output
- max_iters cap (returns error string, no raise)
- unknown tool name does not crash the loop
- make_client reads env var and raises RuntimeError if missing
- end-to-end read_file → write_file → finish writes a real file to disk
"""

from __future__ import annotations

import sys
from types import SimpleNamespace

import pytest
from anthropic.types import TextBlock, ToolUseBlock

import boris
from tools import ALL_TOOLS


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _finish_block(result: str) -> ToolUseBlock:
    return ToolUseBlock(
        id="toolu_finish_0",
        name="finish",
        input={"result": result},
        type="tool_use",
    )


def _tool_block(name: str, args: dict, id_: str = "toolu_x_0") -> ToolUseBlock:
    return ToolUseBlock(id=id_, name=name, input=args, type="tool_use")


def _text_block(text: str) -> TextBlock:
    return TextBlock(text=text, type="text", citations=None)


def _msg(*blocks) -> SimpleNamespace:
    """A simple message-like object with a `.content` attribute."""
    return SimpleNamespace(content=list(blocks))


# ---------------------------------------------------------------------------
# Happy paths
# ---------------------------------------------------------------------------


def test_finish_on_first_call_returns_result(fake_client, capsys):
    """Mock returns a finish on the first call; loop returns its result and
    made exactly one API call."""
    fake_client.responses.append(_msg(_finish_block("done")))

    out = boris.boris_loop("do a thing", client=fake_client)

    assert out == "done"
    assert len(fake_client.calls) == 1


def test_multi_iteration_dispatches_and_finishes(fake_client, tmp_path, monkeypatch):
    """Call 1: read_file; call 2: finish. Two API calls; the second call's
    messages contains the tool_result from call 1."""
    monkeypatch.chdir(tmp_path)
    f = tmp_path / "data.txt"
    f.write_text("hello", encoding="utf-8")

    fake_client.responses.append(
        _msg(_tool_block("read_file", {"path": "data.txt"}, id_="call_1"))
    )
    fake_client.responses.append(
        _msg(_finish_block("all done"))
    )

    out = boris.boris_loop("read then finish", client=fake_client, verbose=False)

    assert out == "all done"
    assert len(fake_client.calls) == 2
    # The second call's messages must include the tool_result for call_1.
    second_messages = fake_client.calls[1]["messages"]
    user_msg = second_messages[-1]
    assert user_msg["role"] == "user"
    assert any(
        r.get("type") == "tool_result" and r.get("tool_use_id") == "call_1"
        for r in user_msg["content"]
    )
    # And the tool_result's content should include the file's actual content.
    tool_result = next(
        r for r in user_msg["content"] if r.get("tool_use_id") == "call_1"
    )
    assert "hello" in tool_result["content"]


def test_text_only_response_returned(fake_client):
    """If the model returns text with no tool_use blocks, the loop returns the
    concatenated text immediately."""
    fake_client.responses.append(_msg(_text_block("the answer is 42")))

    out = boris.boris_loop("what is the answer", client=fake_client, verbose=False)

    assert out == "the answer is 42"
    assert len(fake_client.calls) == 1


# ---------------------------------------------------------------------------
# Verbose output
# ---------------------------------------------------------------------------


def test_verbose_true_writes_iter_lines(fake_client, capsys):
    """verbose=True prints 'iter N: tool=<name>' to stderr."""
    fake_client.responses.append(
        _msg(_tool_block("read_file", {"path": "x.txt"}, id_="a"))
    )
    fake_client.responses.append(_msg(_finish_block("done")))

    boris.boris_loop("x", client=fake_client, verbose=True)

    err = capsys.readouterr().err
    assert "iter 1: tool=read_file" in err


def test_verbose_false_silent(fake_client, capsys):
    """verbose=False writes nothing to stderr."""
    fake_client.responses.append(_msg(_finish_block("done")))

    boris.boris_loop("x", client=fake_client, verbose=False)

    err = capsys.readouterr().err
    assert err == ""


# ---------------------------------------------------------------------------
# Edge cases
# ---------------------------------------------------------------------------


def test_make_client_reads_env(monkeypatch):
    """make_client uses the ANTHROPIC_API_KEY env var when no key is passed."""
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-test")
    client = boris.make_client()
    # We don't actually call the API; just verify the client was constructed.
    assert client is not None
    # The SDK does not expose the key, but we can verify construction succeeded.


def test_make_client_raises_when_key_missing(monkeypatch):
    """make_client raises RuntimeError naming the env var when no key."""
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="ANTHROPIC_API_KEY"):
        boris.make_client()


def test_max_iters_one_returns_after_one_iteration(fake_client, tmp_path, monkeypatch):
    """With max_iters=1, a non-finishing tool_use runs once and the loop
    returns the max_iters error string."""
    monkeypatch.chdir(tmp_path)
    (tmp_path / "x.txt").write_text("x", encoding="utf-8")

    fake_client.responses.append(
        _msg(_tool_block("read_file", {"path": "x.txt"}, id_="a"))
    )
    # No second scripted response — the loop must NOT call again.

    out = boris.boris_loop("x", client=fake_client, max_iters=1, verbose=False)

    assert "max_iters (1) reached" in out
    assert len(fake_client.calls) == 1


def test_max_iters_breach_no_raise(fake_client, tmp_path, monkeypatch):
    """If the model never finishes, the loop returns the max_iters error
    string and does not raise, after exactly max_iters calls."""
    monkeypatch.chdir(tmp_path)
    (tmp_path / "x.txt").write_text("x", encoding="utf-8")

    fake_client.responses.extend(
        [_msg(_tool_block("read_file", {"path": "x.txt"}, id_=f"a{i}")) for i in range(3)]
    )

    out = boris.boris_loop(
        "x", client=fake_client, max_iters=3, verbose=False
    )

    assert "max_iters (3) reached" in out
    assert len(fake_client.calls) == 3


# ---------------------------------------------------------------------------
# Error paths
# ---------------------------------------------------------------------------


def test_unknown_tool_does_not_crash_loop(fake_client, capsys):
    """A tool_use with an unknown name yields a tool_result error string;
    the loop continues without raising."""
    fake_client.responses.append(
        _msg(_tool_block("no_such_tool", {"x": 1}, id_="bad"))
    )
    fake_client.responses.append(_msg(_finish_block("done")))

    out = boris.boris_loop("x", client=fake_client, verbose=False)

    # The loop survived and finished.
    assert out == "done"
    # The tool_result for `bad` was an error string naming the unknown tool.
    user_msg = fake_client.calls[1]["messages"][-1]
    bad_result = next(
        r for r in user_msg["content"] if r.get("tool_use_id") == "bad"
    )
    assert "unknown tool" in bad_result["content"]
    assert "no_such_tool" in bad_result["content"]


# ---------------------------------------------------------------------------
# Integration
# ---------------------------------------------------------------------------


def test_end_to_end_read_write_finish(fake_client, tmp_path, monkeypatch):
    """Full read → write → finish cycle against a real tmp directory; the
    final report file is on disk with the model's chosen content."""
    monkeypatch.chdir(tmp_path)
    (tmp_path / "source.txt").write_text("source content here", encoding="utf-8")

    fake_client.responses.append(
        _msg(_tool_block("read_file", {"path": "source.txt"}, id_="r1"))
    )
    fake_client.responses.append(
        _msg(_tool_block("write_file", {"path": "report.md", "content": "# report\nsource content here\n"}, id_="w1"))
    )
    fake_client.responses.append(
        _msg(_finish_block("wrote report.md"))
    )

    out = boris.boris_loop("summarize", client=fake_client, verbose=False)

    assert out == "wrote report.md"
    assert (tmp_path / "report.md").read_text(encoding="utf-8") == "# report\nsource content here\n"
    assert len(fake_client.calls) == 3


# ---------------------------------------------------------------------------
# Single-screen invariant (R1)
# ---------------------------------------------------------------------------


def test_boris_py_under_120_lines():
    """The single-screen invariant from R1: boris.py is at most 120 lines."""
    path = boris.__file__
    if path.endswith("__init__.py"):
        path = path.rsplit("/", 1)[0] + "/boris.py"
    # boris.py is the module file we just wrote; read it directly.
    import os
    here = os.path.dirname(path)
    src_path = os.path.join(here, "boris.py")
    with open(src_path, encoding="utf-8") as f:
        line_count = sum(1 for _ in f)
    assert line_count <= 120, f"boris.py is {line_count} lines; the plan caps at 120"
