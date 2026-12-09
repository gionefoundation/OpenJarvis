"""Tests for Stewpid TokenAudit, OmniRouteGuard, multimodal vision routing & REST endpoints."""

from __future__ import annotations

from types import SimpleNamespace

from fastapi.testclient import TestClient

from openjarvis.core.events import EventBus
from openjarvis.core.types import Message, Role
from openjarvis.server.app import create_app
from openjarvis.server.omniroute_guard import OmniRouteGuard
from openjarvis.traces.token_audit import (
    analyze_message_tokens,
    compact_history_budget,
    filter_tool_names_for_intent,
)


def test_token_audit_and_lazy_tool_filtering() -> None:
    msgs = [Message(role=Role.SYSTEM, content="You are Stewpid.")]
    for i in range(14):
        msgs.append(Message(role=Role.USER, content=f"user turn {i} " + ("x" * 200)))
        msgs.append(Message(role=Role.ASSISTANT, content=f"assistant reply {i}"))
    compacted = compact_history_budget(msgs, max_recent_messages=6)
    assert len(compacted) <= 8
    assert any("Earlier conversation summary" in m.text for m in compacted)

    buckets = analyze_message_tokens(compacted)
    assert buckets["system_prompt_tokens"] > 0
    assert buckets["history_tokens"] > 0

    tools = [
        SimpleNamespace(spec=SimpleNamespace(name="brave_play_youtube")),
        SimpleNamespace(spec=SimpleNamespace(name="file_read")),
        SimpleNamespace(spec=SimpleNamespace(name="Snapshot")),
    ]
    assert filter_tool_names_for_intent("simple_qa", "fast_llm", tools) == set()
    yt_tools = filter_tool_names_for_intent("youtube_play", "agent_tools", tools)
    assert "brave_play_youtube" in yt_tools
    assert "file_read" not in yt_tools


def test_omniroute_guard_circuit_breaker_and_vision_routing() -> None:
    guard = OmniRouteGuard(max_concurrent=2, max_queue=4)
    assert guard.select_candidate_chain("fast-completion", has_images=True)[0] == "vision-free"

    guard.record_failure("codex/gpt-5.6-terra-high", "timeout")
    guard.record_failure("codex/gpt-5.6-terra-high", "timeout")
    assert guard.is_circuit_open("codex/gpt-5.6-terra-high") is True
    chain = guard.select_candidate_chain("coding", has_images=False)
    assert chain[0] != "codex/gpt-5.6-terra-high"

    rid = guard.register_request("r-1", device_id="laptop-a", model="fast-completion")
    assert guard.cancel_request(rid) is True
    assert guard.is_cancelled(rid) is True
    guard.finish_request(rid)


def test_multimodal_message_and_stewpid_endpoints() -> None:
    captured: list = []

    class _DummyEngine:
        engine_id = "vllm"
        is_cloud = False

        def health(self):
            return True

        def list_models(self):
            return ["fast-completion", "vision-free"]

        def generate(self, messages, *, model="", **kwargs):
            captured.append((model, messages))
            return {"content": "Red pixel", "usage": {"prompt_tokens": 10, "completion_tokens": 2}}

    app = create_app(_DummyEngine(), "fast-completion", bus=EventBus())
    client = TestClient(app)

    resp = client.post(
        "/v1/chat/completions",
        json={
            "model": "fast-completion",
            "stream": False,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "What color?"},
                        {"type": "image_url", "image_url": {"url": "data:image/png;base64,abc"}},
                    ],
                }
            ],
        },
    )
    assert resp.status_code == 200
    assert captured and captured[0][0] == "vision-free"

    assert client.get("/v1/routing/status").status_code == 200
    assert client.get("/v1/permissions/fs").status_code == 200
    assert client.get("/v1/stewpid/sops").status_code == 200
    assert client.post("/v1/chat/cancel", json={"request_id": "abc"}).status_code == 200
