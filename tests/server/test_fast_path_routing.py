"""Tests for Stewpid verified deterministic fast-path execution and fallback."""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from openjarvis.learning.routing.intent import PredictiveIntentClassifier
from openjarvis.server.fast_path import try_execute_fast_path


class _FakeTool:
    def __init__(self, name: str, payload: dict) -> None:
        self.spec = SimpleNamespace(name=name)
        self._payload = payload
        self.calls: list[dict] = []

    def execute(self, **kwargs):
        self.calls.append(kwargs)
        from openjarvis.core.types import ToolResult

        return ToolResult(
            tool_name=self.spec.name,
            content=json.dumps(self._payload),
            success=True,
        )


@pytest.mark.asyncio
async def test_fast_path_skips_greeting_so_llm_and_memory_handle_chat() -> None:
    clf = PredictiveIntentClassifier()
    pred = clf.classify("hello", requested_model="coding combo")
    resp = await try_execute_fast_path(
        prediction=pred,
        user_text="hello",
        agent=None,
        stream=False,
        requested_model="coding combo",
    )
    assert resp is None


@pytest.mark.asyncio
async def test_fast_path_youtube_play_verifies_state() -> None:
    clf = PredictiveIntentClassifier()
    pred = clf.classify("play Kesariya on youtube")
    fake_tool = _FakeTool(
        "brave_play_youtube",
        {
            "ok": True,
            "verified": True,
            "playing": True,
            "muted": False,
            "video_title": "Kesariya",
            "url": "https://www.youtube.com/watch?v=BddP6PYo2gs",
            "reused_tab": True,
        },
    )
    agent = SimpleNamespace(_tools={"brave_play_youtube": fake_tool})
    resp = await try_execute_fast_path(
        prediction=pred,
        user_text="play Kesariya on youtube",
        agent=agent,
        stream=False,
        requested_model="coding combo",
    )
    assert resp is not None
    assert len(fake_tool.calls) == 1
    body = json.loads(resp.body)
    content = body["choices"][0]["message"]["content"]
    assert "Kesariya" in content
    assert "playing=true" in content
    assert body["stewpid_telemetry"]["verified"] is True


@pytest.mark.asyncio
async def test_fast_path_falls_back_to_agent_when_tool_missing_or_failed() -> None:
    clf = PredictiveIntentClassifier()
    pred = clf.classify("pause youtube")

    # Missing tool -> None fallback
    resp_missing = await try_execute_fast_path(
        prediction=pred,
        user_text="pause youtube",
        agent=SimpleNamespace(_tools=[]),
        stream=False,
        requested_model="coding combo",
    )
    assert resp_missing is None

    # Failed tool execution -> None fallback
    fail_tool = _FakeTool("brave_youtube_control", {"ok": False, "error": "No YouTube tab"})
    resp_fail = await try_execute_fast_path(
        prediction=pred,
        user_text="pause youtube",
        agent=SimpleNamespace(_tools=[fail_tool]),
        stream=False,
        requested_model="coding combo",
    )
    assert resp_fail is None
