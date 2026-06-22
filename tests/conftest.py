"""Shared pytest fixtures for the Boris Loop test suite.

The most important fixture is `fake_client`: a drop-in replacement for
`anthropic.Anthropic` whose `messages.create` records every call and
returns scripted responses. Tests push responses into the queue and
assert on the recorded calls.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import pytest


@dataclass
class FakeClient:
    """Records messages.create calls; returns scripted responses in order."""

    responses: list[Any] = field(default_factory=list)
    calls: list[dict[str, Any]] = field(default_factory=list)

    class _Messages:
        def __init__(self, outer: "FakeClient") -> None:
            self._outer = outer

        def create(self, **kwargs: Any) -> Any:
            self._outer.calls.append(kwargs)
            if not self._outer.responses:
                raise AssertionError(
                    "FakeClient: no scripted response left; the loop made more "
                    "API calls than the test planned for."
                )
            return self._outer.responses.pop(0)

    @property
    def messages(self) -> "_Messages":
        return FakeClient._Messages(self)


@pytest.fixture
def fake_client() -> FakeClient:
    return FakeClient()
