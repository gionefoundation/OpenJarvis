"""Regression checks for provider failures and bounded chat fallbacks."""

from __future__ import annotations

import asyncio
from unittest.mock import MagicMock

import pytest
from fastapi.testclient import TestClient

from openjarvis.agents._stubs import AgentResult
from openjarvis.core.config import JarvisConfig
from openjarvis.core.events import EventBus
from openjarvis.engine._base import EngineConnectionError
from openjarvis.server.app import create_app
from openjarvis.server.models import ChatCompletionRequest
from openjarvis.server.routes import _handle_agent
from openjarvis.server.omniroute_guard import get_omniroute_guard


def _test_config():
    config = JarvisConfig()
    config.analytics.enabled = False
    config.traces.enabled = False
    config.security.enabled = False
    return config


def _make_engine():
    engine = MagicMock()
    engine.engine_id = "mock"
    engine.health.return_value = True
    engine.list_models.return_value = ["test-model"]
    engine.generate.return_value = {
        "content": "Hello",
        "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
        "model": "test-model",
        "finish_reason": "stop",
    }
    return engine


def _make_agent(content: str = "Hello"):
    agent = MagicMock()
    agent.agent_id = "test"
    agent._model = "test-model"
    agent._tools = []
    agent.run.return_value = AgentResult(content=content, turns=1)
    return agent


def test_provider_failure_returns_actionable_gateway_error():
    engine = _make_engine()
    engine.generate.side_effect = EngineConnectionError("upstream returned 404")
    client = TestClient(create_app(engine, "test-model", config=_test_config()))

    response = client.post(
        "/v1/chat/completions",
        json={
            "model": "test-model",
            "messages": [{"role": "user", "content": "Say hello"}],
        },
    )

    assert response.status_code == 502
    assert "provider" in response.json()["detail"].lower()
    assert "404" in response.json()["detail"]


def test_unavailable_model_name_is_returned_as_not_found():
    engine = _make_engine()
    engine.generate.side_effect = ValueError(
        "Model 'missing/model' not found in any engine (known: test-model)."
    )
    client = TestClient(create_app(engine, "test-model", config=_test_config()))

    response = client.post(
        "/v1/chat/completions",
        json={
            "model": "missing/model",
            "messages": [{"role": "user", "content": "Test model error handling."}],
            "tools": [
                {
                    "type": "function",
                    "function": {
                        "name": "noop",
                        "parameters": {"type": "object", "properties": {}},
                    },
                }
            ],
        },
    )

    assert response.status_code == 404
    assert "select auto" in response.json()["detail"].lower()


def test_coding_combo_uses_one_fast_fallback_when_primary_fails():
    agent = _make_agent()
    agent._model = "original-model"
    agent.run.side_effect = [
        EngineConnectionError("primary route unavailable"),
        AgentResult(content="Fallback is working.", turns=1),
    ]
    request = ChatCompletionRequest(
        model="coding combo",
        messages=[{"role": "user", "content": "Write a small Python example."}],
    )

    response = _handle_agent(agent, "coding combo", request, bus=EventBus())

    assert response.model == "fast-completion"
    assert response.choices[0].message.content == "Fallback is working."
    assert agent.run.call_count == 2
    assert agent._model == "original-model"


def test_empty_agent_reply_is_not_reported_as_success():
    engine = _make_engine()
    agent = _make_agent(content="")
    client = TestClient(
        create_app(engine, "test-model", agent=agent, config=_test_config())
    )

    response = client.post(
        "/v1/chat/completions",
        json={
            "model": "test-model",
            "messages": [{"role": "user", "content": "Say hello"}],
        },
    )

    assert response.status_code == 502
    assert "empty response" in response.json()["detail"].lower()


def test_cancel_flag_is_forwarded_into_the_agent_context():
    agent = _make_agent()
    agent._model = "test-model"
    request_id = "recovery-cancel-test"

    def cancelled_run(_text, *, context):
        return AgentResult(
            content="",
            turns=0,
            metadata={"cancelled": context.metadata["cancel_check"]()},
        )

    agent.run.side_effect = cancelled_run
    get_omniroute_guard().cancel_request(request_id)
    request = ChatCompletionRequest(
        model="test-model",
        messages=[{"role": "user", "content": "This should stop."}],
    )

    with pytest.raises(asyncio.CancelledError):
        _handle_agent(agent, "test-model", request, request_id=request_id)

    agent.run.assert_called_once()
