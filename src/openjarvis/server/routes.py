"""Route handlers for the OpenAI-compatible API server."""

from __future__ import annotations

import asyncio
import logging
import re
import threading
import uuid
import weakref
from dataclasses import replace
from typing import Any

import httpx
from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import StreamingResponse

from openjarvis.core.paths import get_config_dir
from openjarvis.core.types import Message, Role, ToolCall
from openjarvis.engine._base import EngineConnectionError
from openjarvis.server.model_capabilities import is_embed_only_model
from openjarvis.server.models import (
    ChatCompletionChunk,
    ChatCompletionRequest,
    ChatCompletionResponse,
    Choice,
    ChoiceMessage,
    ComplexityInfo,
    DeltaMessage,
    ModelListResponse,
    ModelObject,
    StreamChoice,
    UsageInfo,
)

router = APIRouter()


def _chat_error_message(exc: Exception) -> str:
    """Return a concise, actionable chat error without hiding provider failures."""
    if isinstance(exc, (asyncio.TimeoutError, httpx.TimeoutException)):
        return "The model provider timed out. Try again or select Auto."
    if isinstance(exc, EngineConnectionError):
        detail = str(exc).strip()
        return f"The model provider could not complete this request: {detail[:240]}"
    if isinstance(exc, httpx.HTTPStatusError):
        return f"The model provider returned HTTP {exc.response.status_code}. Try Auto or another available model."
    if isinstance(exc, httpx.TransportError):
        return "The model provider is temporarily unreachable. Try again or select Auto."
    if isinstance(exc, ValueError) and "not found in any engine" in str(exc).lower():
        return "The selected model is unavailable. Select Auto or choose another available model."
    return "Chat failed unexpectedly. Try again or select Auto."


def _agent_model_candidates(model: str, guard) -> list[str]:
    """Return ordered candidate models with fast/healthy routing for Auto and combo routes."""
    requested = (model or "").strip()
    normalized = requested.lower()
    if normalized in {"", "auto", "coding combo"} or normalized.startswith("auto/"):
        chain = [c for c in guard.select_candidate_chain(requested or "auto") if c]
        if chain:
            return chain
    candidates = [requested] if requested else []
    for candidate in guard.select_candidate_chain(requested or "auto"):
        if candidate and candidate not in candidates:
            candidates.append(candidate)
    return candidates or ["fast-completion"]


def _to_messages(chat_messages) -> list[Message]:
    """Convert Pydantic ChatMessage objects to core Message objects."""
    messages = []
    for m in chat_messages:
        role = Role(m.role) if m.role in {r.value for r in Role} else Role.USER
        messages.append(
            Message(
                role=role,
                content=m.content or "",
                name=m.name,
                tool_calls=[
                    ToolCall(
                        id=tool_call.get("id", ""),
                        name=tool_call.get("function", {}).get("name", ""),
                        arguments=tool_call.get("function", {}).get("arguments", "{}"),
                    )
                    for tool_call in (m.tool_calls or [])
                ]
                or None,
                tool_call_id=m.tool_call_id,
            )
        )
    return messages


def _ensure_identity_prompt(messages: list[Message], app_config) -> list[Message]:
    """Return one leading system message, adding identity when needed.

    The desktop UI's chat backend posts only user/assistant turns to
    ``/v1/chat/completions`` (see ``frontend/.../Chat/InputArea.tsx``), so
    nothing grounds the model's identity. Without a system prompt the model
    answers from its training identity (e.g. "I'm Claude", "I am Qwen"),
    which is what #540 reported. The CLI paths inject this via
    ``SystemPromptBuilder`` / ``BaseAgent``; the engine-direct server paths
    did not. This mirrors the agent fallback in ``agents/_stubs.py``.

    If any caller-supplied message already carries a system role, the caller
    has supplied their own grounding and we do not add the server identity.
    All system messages are still folded into one leading entry because some
    chat templates reject multiple or mid-history system roles. Internally
    tagged memory context does not count as caller grounding.

    Resolution of the identity text: the config comes from ``app.state`` when
    wired, otherwise ``load_config()``; the prompt itself is assembled by
    ``SystemPromptBuilder`` from ``agent.default_system_prompt`` plus the
    persona files (SOUL.md/MEMORY.md/USER.md), matching
    ``_build_managed_system_prompt`` in ``agent_manager_routes.py``. Config
    resolution is wrapped so a broken/missing config degrades to "no
    injection" rather than crashing the endpoint, but the failure is logged
    (per REVIEW.md — never silently swallow).
    """

    def _is_caller_system_prompt(m: Message) -> bool:
        return m.role == Role.SYSTEM and not m.metadata.get("memory_context")

    system_messages = [message for message in messages if message.role == Role.SYSTEM]
    caller_supplied_system = any(
        _is_caller_system_prompt(message) for message in system_messages
    )
    identity_already_applied = any(
        message.metadata.get("openjarvis_identity_prompt")
        for message in system_messages
    )

    prompt = ""
    if not caller_supplied_system and not identity_already_applied:
        try:
            cfg = app_config
            if cfg is None:
                from openjarvis.core.config import load_config

                cfg = load_config()

            from openjarvis.prompt.builder import SystemPromptBuilder

            builder = SystemPromptBuilder(
                agent_template=cfg.agent.default_system_prompt or "",
                memory_files_config=getattr(cfg, "memory_files", None),
                system_prompt_config=getattr(cfg, "system_prompt", None),
            )
            prompt = builder.build()
        except Exception:
            logging.getLogger("openjarvis.server").debug(
                "Identity system prompt resolution failed; "
                "serving request without identity grounding",
                exc_info=True,
            )

    system_parts = []
    if prompt:
        system_parts.append(prompt)
    system_parts.extend(message.text for message in system_messages if message.text)
    non_system_messages = [
        message for message in messages if message.role != Role.SYSTEM
    ]

    if not system_parts:
        return non_system_messages

    if system_messages:
        first_system = system_messages[0]
        metadata = dict(first_system.metadata)
        if prompt:
            # Preserve the first system message's metadata while tagging the
            # server-built identity so BaseAgent does not build it a second
            # time if this normalized conversation later reaches agent code.
            metadata["openjarvis_identity_prompt"] = True
        combined_system = replace(
            first_system,
            content="\n\n".join(system_parts),
            metadata=metadata,
        )
    else:
        combined_system = Message(
            role=Role.SYSTEM,
            content=prompt,
            metadata={"openjarvis_identity_prompt": True},
        )

    return [combined_system, *non_system_messages]


@router.post("/v1/chat/completions")
async def chat_completions(request_body: ChatCompletionRequest, request: Request):
    """Handle chat completion requests (streaming and non-streaming)."""
    engine = request.app.state.engine
    agent = getattr(request.app.state, "agent", None)
    model = request_body.model

    # Stewpid predictive intent classification + verified fast paths + OmniRoute guard
    _last_user_text = ""
    _has_images = False
    for _msg in reversed(request_body.messages or []):
        if getattr(_msg, "role", None) == "user":
            _raw_c = getattr(_msg, "content", "")
            if isinstance(_raw_c, str):
                _last_user_text = _raw_c
            elif isinstance(_raw_c, list):
                _text_parts = []
                for p in _raw_c:
                    if isinstance(p, dict):
                        if p.get("type") in {"image_url", "image"}:
                            _has_images = True
                        elif isinstance(p.get("text"), str):
                            _text_parts.append(p["text"])
                _last_user_text = " ".join(_text_parts).strip()
            break
    if not _has_images:
        for _m in request_body.messages or []:
            _rc = getattr(_m, "content", "")
            if isinstance(_rc, list) and any(isinstance(p, dict) and p.get("type") in {"image_url", "image"} for p in _rc):
                _has_images = True
                break

    _prediction = None
    _allowed_tool_names = None
    _device_id = request.headers.get("X-Stewpid-Device", "local")
    _request_id = request.headers.get("X-Request-Id") or f"req-{uuid.uuid4().hex[:10]}"
    _raw_exec_mode = request.headers.get("X-Stewpid-Execution-Mode", "").strip().lower()
    if _raw_exec_mode in {"review", "auto", "turbo"}:
        _execution_mode = _raw_exec_mode
    else:
        try:
            from openjarvis.server.stewpid_routes import get_execution_mode

            _execution_mode = get_execution_mode()
        except Exception:
            _execution_mode = "auto"

    if _last_user_text and not request_body.tools and not _has_images:
        try:
            from openjarvis.learning.routing.intent import (
                PredictiveIntentClassifier,
                select_omniroute_model,
            )
            from openjarvis.server.fast_path import try_execute_fast_path
            from openjarvis.traces.token_audit import filter_tool_names_for_intent

            _prediction = PredictiveIntentClassifier().classify(
                _last_user_text, requested_model=model
            )

            # Wait briefly for background MCP discovery ONLY when intent needs MCP tools
            _needs_mcp = (
                _prediction.route_mode == "deterministic_fast_path"
                or _prediction.route_mode == "agent_tools"
            )
            if _needs_mcp:
                _mcp_ready = getattr(request.app.state, "mcp_ready", None)
                if _mcp_ready is not None and not _mcp_ready.is_set():
                    await asyncio.to_thread(_mcp_ready.wait, 8.0)

            _fast_resp = await try_execute_fast_path(
                prediction=_prediction,
                user_text=_last_user_text,
                agent=agent,
                stream=bool(request_body.stream),
                requested_model=model,
                request=request,
                session_id=getattr(request_body, "session_id", None)
                or request.headers.get("X-Session-Id"),
            )
            if _fast_resp is not None:
                return _fast_resp

            model = select_omniroute_model(_prediction, model)
            if agent is not None and getattr(agent, "_tools", None):
                _allowed_tool_names = filter_tool_names_for_intent(
                    _prediction.intent,
                    _prediction.route_mode,
                    getattr(agent, "_tools", []),
                )
        except Exception:
            logger.debug("Fast path/predictive router skipped on error", exc_info=True)

    # Strictly route image/multimodal requests ONLY to vision-capable models,
    # and map auto/combo aliases (including auto/best-chat) to healthy curated chains.
    try:
        from openjarvis.server.omniroute_guard import get_omniroute_guard

        _guard = get_omniroute_guard()
        _req_lower = (model or "").strip().lower()
        if _has_images:
            model = _guard.select_candidate_chain(model, has_images=True)[0]
        elif _req_lower in {"", "auto", "coding combo"} or _req_lower.startswith("auto/"):
            if _prediction is not None and _prediction.route_mode == "coding_llm":
                model = _guard.select_candidate_chain("coding", has_images=False)[0]
            elif _prediction is not None and _prediction.route_mode == "reasoning_llm":
                model = _guard.select_candidate_chain("reasoning", has_images=False)[0]
            else:
                model = _guard.select_candidate_chain("auto", has_images=False)[0]
    except Exception:
        pass

    use_server_agent = (
        agent is not None
        and not request_body.tools
        and not _has_images
        and (not request_body.stream or bool(getattr(agent, "_tools", None)))
    )
    # When running the real desktop/server agent on a pure text/coding/QA prompt,
    # stream live tokens directly so parallel EdgeTTS dictation starts immediately.
    if (
        use_server_agent
        and request_body.stream
        and getattr(agent, "_is_real_server_agent", False) is True
        and _prediction is not None
        and _prediction.route_mode in {"fast_llm", "coding_llm", "reasoning_llm"}
    ):
        use_server_agent = False

    # Inject memory context into messages before dispatching
    config = getattr(request.app.state, "config", None)
    memory_backend = getattr(request.app.state, "memory_backend", None)
    if (
        config is not None
        and config.agent.context_from_memory
        and request_body.messages
    ):
        try:
            from openjarvis.tools.storage.context import ContextConfig, inject_context

            memory_service = getattr(request.app.state, "memory_service", None)
            facts = (
                await asyncio.to_thread(memory_service.list_facts)
                if memory_service is not None
                else []
            )

            # Extract query from the last user message
            query_text = ""
            for m in reversed(request_body.messages):
                if m.role == "user" and m.content:
                    query_text = (
                        m.content
                        if isinstance(m.content, str)
                        else _last_user_text
                    )
                    break

            if query_text:
                messages = _to_messages(request_body.messages)
                # Direct engine paths need the server identity folded into
                # memory here so adapters receive one leading system message.
                # Agent paths build that same identity in BaseAgent; injecting
                # it at both layers duplicates the prompt around memory.
                if not use_server_agent:
                    messages = _ensure_identity_prompt(messages, config)
                ctx_cfg = ContextConfig(
                    top_k=config.memory.context_top_k,
                    min_score=config.memory.context_min_score,
                    max_context_tokens=config.memory.context_max_tokens,
                )
                enriched = inject_context(
                    query_text,
                    messages,
                    memory_backend,
                    config=ctx_cfg,
                    facts=facts,
                )
                # Rebuild after identity/context merging so downstream engine
                # adapters always receive exactly one system message.
                from openjarvis.server.models import ChatMessage

                new_msgs = []
                for msg in enriched:
                    new_msgs.append(
                        ChatMessage(
                            role=msg.role.value,
                            content=msg.content,
                            name=msg.name,
                            tool_calls=[
                                {
                                    "id": tool_call.id,
                                    "type": "function",
                                    "function": {
                                        "name": tool_call.name,
                                        "arguments": tool_call.arguments,
                                    },
                                }
                                for tool_call in (msg.tool_calls or [])
                            ]
                            or None,
                            tool_call_id=getattr(msg, "tool_call_id", None),
                        )
                    )
                request_body.messages = new_msgs
        except Exception:
            logging.getLogger("openjarvis.server").debug(
                "Memory context injection failed",
                exc_info=True,
            )

    # Run complexity analysis on the last user message
    complexity_info = None
    query_text_for_complexity = _last_user_text
    if not query_text_for_complexity:
        for m in reversed(request_body.messages):
            if m.role == "user" and isinstance(m.content, str) and m.content:
                query_text_for_complexity = m.content
                break
    if query_text_for_complexity:
        try:
            from openjarvis.learning.routing.complexity import (
                adjust_tokens_for_model,
                score_complexity,
            )

            cr = score_complexity(query_text_for_complexity)
            suggested = adjust_tokens_for_model(
                cr.suggested_max_tokens,
                model,
            )
            complexity_info = ComplexityInfo(
                score=cr.score,
                tier=cr.tier,
                suggested_max_tokens=suggested,
            )
            # Bump max_tokens when complexity suggests more than what
            # the client requested — never reduce below the request value.
            if suggested > request_body.max_tokens:
                request_body.max_tokens = suggested
        except Exception:
            logging.getLogger("openjarvis.server").debug(
                "Complexity analysis failed",
                exc_info=True,
            )

    if request_body.stream:
        # When the client passes `tools`, stream the model's raw
        # OpenAI-compat function-calling decision directly from the engine
        # (bypassing the agent) — the streaming mirror of the non-streaming
        # #454 fix. Routing client-supplied tools through a server-side agent
        # would execute the agent's different tool set and drop the raw tool
        # call the caller expects (#414).
        #
        # Without client-supplied tools, keep streaming requests on the
        # configured server agent so its server-side tool loop is available
        # to the desktop UI and other stream:true clients (#735). Fall back to
        # direct token streaming when no tool-bearing agent is configured.
        if request_body.tools:
            return await _handle_stream_tools(
                engine,
                model,
                request_body,
                complexity_info,
                app_config=config,
                bus=getattr(request.app.state, "bus", None),
                memory_service=getattr(request.app.state, "memory_service", None),
            )
        if use_server_agent:
            return await _handle_agent_stream(
                agent,
                model,
                request_body,
                complexity_info,
                trace_store=getattr(request.app.state, "trace_store", None),
                bus=getattr(request.app.state, "bus", None),
                memory_service=getattr(request.app.state, "memory_service", None),
                allowed_tool_names=_allowed_tool_names,
                request_id=_request_id,
                device_id=_device_id,
                execution_mode=_execution_mode,
            )
        return await _handle_stream(
            engine,
            model,
            request_body,
            complexity_info,
            trace_store=getattr(request.app.state, "trace_store", None),
            app_config=config,
            bus=getattr(request.app.state, "bus", None),
            memory_service=getattr(request.app.state, "memory_service", None),
        )

    # Non-streaming: use agent if available, otherwise direct engine call.
    #
    # EXCEPTION: when the client explicitly passed `tools`, they're asking
    # for raw OpenAI-compat function-calling — return the model's
    # tool_call decision verbatim. Routing through `_handle_agent` would
    # call `agent.run(input_text)`, which IGNORES `request_body.tools`,
    # runs the agent's own internal tool loop with its own (different)
    # tool spec, and returns only `result.content` — so the model's
    # tool_calls vanish and the user sees a generic acknowledgement
    # (e.g. "Understood. If you have another request...") that the
    # agent's re-prompted LLM produced. See #414.
    #
    # If a future caller needs agent orchestration WITH client-supplied
    # tools (e.g. injecting MCP tools through this endpoint and wanting
    # the agent to execute them), add an explicit opt-in header rather
    # than removing this guard — silent re-routing is what produced #414.
    # ``_handle_agent`` (sync ``agent.run()``) and ``_handle_direct`` (sync
    # ``engine.generate()``) both make blocking upstream calls; run them in a
    # worker thread so a slow/wedged non-streaming request can't stall the
    # event loop and every other concurrent request with it.
    try:
        if use_server_agent:
            response = await asyncio.wait_for(
                asyncio.to_thread(
                    _handle_agent,
                    agent,
                    model,
                    request_body,
                    complexity_info,
                    trace_store=getattr(request.app.state, "trace_store", None),
                    bus=getattr(request.app.state, "bus", None),
                    allowed_tool_names=_allowed_tool_names,
                    request_id=_request_id,
                    device_id=_device_id,
                    execution_mode=_execution_mode,
                ),
                timeout=90.0,  # Hard cap: prevent wedged OmniRoute from blocking indefinitely
            )
        else:
            bus = getattr(request.app.state, "bus", None)
            response = await asyncio.wait_for(
                asyncio.to_thread(
                    _handle_direct,
                    engine,
                    model,
                    request_body,
                    bus=bus,
                    complexity_info=complexity_info,
                    app_config=config,
                ),
                timeout=90.0,
            )
    except HTTPException:
        raise
    except Exception as exc:
        logging.getLogger("openjarvis.server").exception(
            "Chat completion failed for model %s", model
        )
        if isinstance(exc, (asyncio.TimeoutError, httpx.TimeoutException)):
            status_code = 504
        elif isinstance(exc, (EngineConnectionError, httpx.HTTPError)):
            status_code = 502
        elif isinstance(exc, ValueError) and "not found in any engine" in str(exc).lower():
            status_code = 404
        else:
            status_code = 500
        raise HTTPException(status_code=status_code, detail=_chat_error_message(exc)) from exc

    # Hand the completed exchange to the background memory service.
    _remember_exchange(
        getattr(request.app.state, "memory_service", None),
        query_text_for_complexity,
        response,
        bus=getattr(request.app.state, "bus", None),
        source="server.chat",
    )
    return response


def _response_content(response) -> str:
    """Extract assistant text from an OpenAI-compatible response object."""
    content = ""
    choices = getattr(response, "choices", None)
    if choices:
        content = getattr(choices[0].message, "content", "") or ""
    return content


def _record_completed_exchange(
    memory_service,
    user_text: str,
    assistant_text: str,
    *,
    bus=None,
    source: str = "server.chat",
) -> None:
    """Publish or submit a completed exchange without blocking a reply."""
    if not user_text:
        return
    try:
        if bus is not None:
            from openjarvis.memory import publish_completed_exchange

            publish_completed_exchange(
                bus,
                user_text,
                assistant_text,
                source=source,
            )
        elif memory_service is not None:
            memory_service.submit(user_text, assistant_text)
    except Exception:  # noqa: BLE001 — memory is best-effort, never fail a reply
        logging.getLogger("openjarvis.server").debug(
            "Memory submit failed",
            exc_info=True,
        )


def _remember_exchange(
    memory_service,
    user_text: str,
    response,
    *,
    bus=None,
    source: str = "server.chat",
) -> None:
    """Record a completed non-streaming exchange."""
    _record_completed_exchange(
        memory_service,
        user_text,
        _response_content(response),
        bus=bus,
        source=source,
    )


def _engine_key_for_model(engine: Any, model: str) -> str | None:
    """Resolve the engine that advertised *model* through wrapper layers."""
    from openjarvis.engine.multi import MultiEngine
    from openjarvis.security.guardrails import GuardrailsEngine
    from openjarvis.telemetry.instrumented_engine import InstrumentedEngine

    current = engine
    while current is not None:
        if isinstance(current, MultiEngine):
            return current.engine_key_for(model)
        if isinstance(current, InstrumentedEngine):
            current = current._inner
            continue
        if isinstance(current, GuardrailsEngine):
            current = current._engine
            continue
        engine_id = getattr(current, "engine_id", None)
        return engine_id if isinstance(engine_id, str) else None
    return None


def _local_engine_advertises(
    engine: Any, model: str, *, known_models: set[str] | None = None
) -> bool:
    """Whether a non-cloud engine behind *engine* lists *model* verbatim.

    Local OpenAI-compatible servers such as LM Studio advertise
    ``publisher/model`` IDs (e.g. ``qwen/qwen3-4b-2507``) that look like
    OpenRouter IDs to :func:`~openjarvis.server.cloud_router.is_cloud_model`.
    When a local engine lists the exact ID, it owns the model.
    """
    from openjarvis.engine.multi import MultiEngine
    from openjarvis.security.guardrails import GuardrailsEngine
    from openjarvis.telemetry.instrumented_engine import InstrumentedEngine

    current = engine
    mapped_owner = False
    while True:
        if isinstance(current, InstrumentedEngine):
            current = current._inner
        elif isinstance(current, GuardrailsEngine):
            current = current._engine
        elif isinstance(current, MultiEngine):
            key = current.engine_key_for(model)
            current = next((eng for k, eng in current._engines if k == key), None)
            if current is None:
                return False
            mapped_owner = True
        else:
            break
    if getattr(current, "is_cloud", False) is True:
        return False
    if mapped_owner:
        return True
    if known_models is not None:
        return model in known_models
    try:
        return model in current.list_models()
    except Exception:
        logging.getLogger("openjarvis.server").debug(
            "Local model discovery failed; keeping ambiguous provider IDs local"
        )
        return "/" in model


def _uses_direct_cloud_router(engine: Any, model: str) -> bool:
    """Whether *model* should bypass the configured engine for direct cloud."""
    from openjarvis.server.cloud_router import get_provider, is_cloud_model

    if model.startswith(("codex/", "agy/", "ddgw/", "kiro/", "github/", "gemini/", "auto/")):
        return False
    if not is_cloud_model(model):
        return False
    engine_key = _engine_key_for_model(engine, model)
    if engine_key == "litellm":
        return False
    if engine_key == "nim":
        # Bare org/model IDs belong to the configured NIM backend. Explicit
        # cloud-provider namespaces and native cloud IDs retain their route.
        # Do not make a blocking model-list HTTP request on every chat turn.
        provider = get_provider(model)
        return "/" not in model or model.startswith(f"{provider}/")
    provider = get_provider(model)
    if model.startswith(f"{provider}/"):
        return True
    return not _local_engine_advertises(engine, model)


def _handle_direct(
    engine,
    model: str,
    req: ChatCompletionRequest,
    bus=None,
    complexity_info=None,
    app_config=None,
) -> ChatCompletionResponse:
    """Direct engine call without agent."""
    messages = _to_messages(req.messages)
    messages = _ensure_identity_prompt(messages, app_config)
    kwargs: dict[str, Any] = {}
    if req.tools:
        kwargs["tools"] = req.tools
    from openjarvis.server.omniroute_guard import get_omniroute_guard

    guard = get_omniroute_guard()
    candidates = [c for c in guard.select_candidate_chain(model) if c] or [model]
    result: dict[str, Any] = {}
    last_exc: Exception | None = None
    used_model = model

    def _call_once(cand: str) -> dict[str, Any]:
        if bus:
            from openjarvis.telemetry.instrumented_engine import InstrumentedEngine
            from openjarvis.telemetry.wrapper import instrumented_generate

            if isinstance(engine, InstrumentedEngine):
                return engine.generate(
                    messages,
                    model=cand,
                    temperature=req.temperature,
                    max_tokens=req.max_tokens,
                    **kwargs,
                )
            return instrumented_generate(
                engine,
                messages,
                model=cand,
                bus=bus,
                temperature=req.temperature,
                max_tokens=req.max_tokens,
                **kwargs,
            )
        return engine.generate(
            messages,
            model=cand,
            temperature=req.temperature,
            max_tokens=req.max_tokens,
            **kwargs,
        )

    for candidate in candidates:
        try:
            res = _call_once(candidate)
        except (EngineConnectionError, httpx.HTTPError, TimeoutError, ValueError) as exc:
            last_exc = exc
            guard.record_failure(candidate, str(exc))
            if candidate != candidates[-1]:
                logging.getLogger("openjarvis.server").warning(
                    "Direct route %s failed (%s); falling back to next candidate",
                    candidate,
                    exc,
                )
                continue
            raise
        c_text = res.get("content", "")
        c_tools = res.get("tool_calls")
        if not (c_text or "").strip() and not c_tools:
            guard.record_failure(candidate, "empty response")
            if candidate != candidates[-1]:
                logging.getLogger("openjarvis.server").warning(
                    "Direct route %s returned empty response; falling back to next candidate",
                    candidate,
                )
                continue
        result = res
        used_model = candidate
        break
    else:
        if last_exc is not None:
            raise last_exc

    model = used_model
    content = result.get("content", "")
    usage = result.get("usage", {})
    tool_calls = result.get("tool_calls")

    if not (content or "").strip() and not tool_calls:
        raise HTTPException(
            status_code=502,
            detail="The model provider returned an empty response. Retry or select Auto.",
        )

    choice_msg = ChoiceMessage(role="assistant", content=content)
    # Include tool calls if present
    if tool_calls:
        choice_msg.tool_calls = [
            {
                "id": tc.get("id", ""),
                "type": "function",
                "function": {
                    "name": tc.get("name", ""),
                    "arguments": tc.get("arguments", "{}"),
                },
            }
            for tc in tool_calls
        ]

    return ChatCompletionResponse(
        model=model,
        choices=[
            Choice(
                message=choice_msg,
                finish_reason=result.get("finish_reason", "stop"),
            )
        ],
        usage=UsageInfo(
            prompt_tokens=usage.get("prompt_tokens", 0),
            completion_tokens=usage.get("completion_tokens", 0),
            total_tokens=usage.get("total_tokens", 0),
        ),
        complexity=complexity_info,
    )


# _handle_agent runs on a worker thread (via asyncio.to_thread) for both
# the streaming and non-streaming routes, so concurrent requests against
# the same shared agent execute on real OS threads and can genuinely
# interleave. A lock per agent *instance* serializes the
# override-run-restore critical section below so one request's temporary
# `model` override can never be read as another's "original" value (#759).
# Key by object identity rather than by the agent itself: custom agents may be
# unhashable or may not support weak references.  The values are weak so this
# registry retains neither the agent nor an idle lock.  A caller keeps the lock
# alive from lookup through the full override/run/restore critical section.
_agent_model_locks: "weakref.WeakValueDictionary[int, threading.Lock]" = (
    weakref.WeakValueDictionary()
)
_agent_model_locks_guard = threading.Lock()


def _get_agent_model_lock(agent: Any) -> threading.Lock:
    """Return the lock serializing model overrides for *agent*, creating it
    on first use. One lock per agent instance, not global, so unrelated
    agents don't serialize against each other."""
    agent_id = id(agent)
    with _agent_model_locks_guard:
        lock = _agent_model_locks.get(agent_id)
        if lock is None:
            lock = threading.Lock()
            _agent_model_locks[agent_id] = lock
        return lock


def _handle_agent(
    agent,
    model: str,
    req: ChatCompletionRequest,
    complexity_info=None,
    *,
    trace_store=None,
    bus=None,
    allowed_tool_names: set[str] | None = None,
    request_id: str = "",
    device_id: str = "local",
    execution_mode: str = "auto",
) -> ChatCompletionResponse:
    """Run through agent.

    When *trace_store* is set, the agent run is wrapped in a
    ``TraceCollector`` (mirroring ``system/orchestrator.py``) so every
    completion records a ``Trace`` to ``traces.db``. Previously this endpoint
    called ``agent.run()`` raw, so the server never produced traces:
    ``traces.db`` stayed empty and spec_search's cold-start gate
    (``check_readiness``, min 20 traces) could never open.
    """
    from openjarvis.agents._stubs import AgentContext
    from openjarvis.server.omniroute_guard import get_omniroute_guard

    guard = get_omniroute_guard()
    rid = guard.register_request(request_id or None, device_id=device_id, model=model)
    slot_acquired = guard.acquire_slot(device_id=device_id, timeout=15.0)
    if not slot_acquired:
        guard.finish_request(rid)
        raise HTTPException(
            status_code=503,
            detail="Stewpid is busy with concurrent requests; please retry shortly.",
        )

    # Build context from prior messages
    ctx = AgentContext()
    if allowed_tool_names is not None:
        ctx.metadata["allowed_tool_names"] = allowed_tool_names
    ctx.metadata["request_id"] = rid
    ctx.metadata["cancel_check"] = lambda: guard.is_cancelled(rid)
    ctx.metadata["execution_mode"] = execution_mode
    if len(req.messages) > 1:
        prior = _to_messages(req.messages[:-1])
        for m in prior:
            ctx.conversation.add(m)

    # Last message is the input
    input_text = req.messages[-1].content if req.messages else ""

    # Override agent model for this request if the caller specified one.
    # Locked for the full override-run-restore cycle (#759): only the
    # override/restore lines racing wouldn't be enough, since agent.run()
    # itself reads self._model throughout the call.
    import time as _t

    t_start = _t.perf_counter()
    # Hard timeout: prevent wedged OmniRoute requests from hanging the slot forever.
    # 90s is generous for complex agent tasks; trivial chat should complete in <15s.
    _AGENT_HARD_TIMEOUT_S = 90.0
    try:
        with _get_agent_model_lock(agent):
            original_model = agent._model
            candidates = _agent_model_candidates(model or original_model, guard)
            try:
                last_error = None
                for candidate in candidates:
                    agent._model = candidate
                    try:
                        if trace_store is not None:
                            from openjarvis.traces.collector import TraceCollector

                            collector = TraceCollector(agent, store=trace_store, bus=bus)
                            result = collector.run(input_text, context=ctx)
                        else:
                            result = agent.run(input_text, context=ctx)
                    except (EngineConnectionError, httpx.HTTPError, TimeoutError, ValueError) as exc:
                        last_error = exc
                        guard.record_failure(candidate, str(exc))
                        if candidate == candidates[-1]:
                            raise
                        logging.getLogger("openjarvis.server").warning(
                            "Model route %s failed; trying next configured fallback",
                            candidate,
                        )
                    else:
                        if not (result.content or "").strip() and candidate != candidates[-1]:
                            guard.record_failure(candidate, "empty response")
                            logging.getLogger("openjarvis.server").warning(
                                "Model route %s returned empty response; trying next configured fallback",
                                candidate,
                            )
                            continue
                        model = candidate
                        break
                else:
                    if last_error is not None:
                        raise last_error
                    raise EngineConnectionError("No model route was available")
            finally:
                agent._model = original_model
        if result.metadata.get("cancelled"):
            raise asyncio.CancelledError
        guard.record_success(model, (_t.perf_counter() - t_start) * 1000.0)
    except Exception as exc:
        guard.record_failure(model, str(exc))
        raise
    finally:
        guard.release_slot()
        guard.finish_request(rid)

    usage = UsageInfo(
        prompt_tokens=result.metadata.get("prompt_tokens", 0),
        completion_tokens=result.metadata.get("completion_tokens", 0),
        total_tokens=result.metadata.get("total_tokens", 0),
    )

    if not (result.content or "").strip():
        raise HTTPException(
            status_code=502,
            detail="The model provider returned an empty response. Retry or select Auto.",
        )

    # Include audio metadata if the agent produced audio (e.g. morning digest)
    audio_meta = None
    audio_path = result.metadata.get("audio_path", "")
    if audio_path:
        from pathlib import Path

        from openjarvis.server.models import AudioMeta

        if Path(audio_path).exists():
            audio_meta = AudioMeta(url="/api/digest/audio")

    return ChatCompletionResponse(
        model=model,
        choices=[
            Choice(
                message=ChoiceMessage(
                    role="assistant",
                    content=result.content,
                    audio=audio_meta,
                ),
                finish_reason="stop",
            )
        ],
        usage=usage,
        complexity=complexity_info,
    )


def _extract_text_content(content: Any) -> str:
    """Extract plain text from string or multimodal list message content."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = [
            p["text"]
            for p in content
            if isinstance(p, dict) and isinstance(p.get("text"), str)
        ]
        return " ".join(parts).strip()
    return ""


async def _handle_agent_stream(
    agent,
    model: str,
    req: ChatCompletionRequest,
    complexity_info=None,
    *,
    trace_store=None,
    bus=None,
    memory_service=None,
    allowed_tool_names: set[str] | None = None,
    request_id: str = "",
    device_id: str = "local",
    execution_mode: str = "auto",
):
    """Run the configured agent and return its result as an SSE response.

    Agents own the tool-execution loop, which is synchronous today.  Run that
    loop in a worker thread and stream its final answer once complete.  This
    keeps ``stream:true`` clients (including the desktop UI) on the same agent
    and configured toolkit as non-streaming requests instead of bypassing the
    agent and silently dropping server-side tools.

    Requests that explicitly supply OpenAI ``tools`` continue to use
    ``_handle_stream_tools`` so their raw tool-call deltas are preserved.
    """
    chunk_id = f"chatcmpl-{uuid.uuid4().hex[:12]}"
    query_text = ""
    for message in reversed(req.messages):
        if message.role == "user" and message.content:
            query_text = _extract_text_content(message.content)
            break

    async def generate():
        first_chunk = ChatCompletionChunk(
            id=chunk_id,
            model=model,
            choices=[StreamChoice(delta=DeltaMessage(role="assistant"))],
        )
        yield f"data: {first_chunk.model_dump_json()}\n\n"

        try:
            response = await asyncio.wait_for(
                asyncio.to_thread(
                    _handle_agent,
                    agent,
                    model,
                    req,
                    complexity_info,
                    trace_store=trace_store,
                    bus=bus,
                    allowed_tool_names=allowed_tool_names,
                    request_id=request_id,
                    device_id=device_id,
                    execution_mode=execution_mode,
                ),
                timeout=90.0,  # Hard cap: prevent wedged OmniRoute from blocking indefinitely
            )
        except asyncio.CancelledError:
            from openjarvis.server.omniroute_guard import get_omniroute_guard

            get_omniroute_guard().cancel_request(request_id)
            raise
        except Exception as exc:
            logging.getLogger("openjarvis.server").error(
                "Agent stream error: %s",
                exc,
                exc_info=True,
            )
            # Provide a human-readable message for common failure modes
            error_msg = _chat_error_message(exc)
            error_chunk = ChatCompletionChunk(
                id=chunk_id,
                model=model,
                choices=[
                    StreamChoice(
                        delta=DeltaMessage(
                            content=error_msg,
                        ),
                        finish_reason="stop",
                    )
                ],
            )
            yield f"data: {error_chunk.model_dump_json()}\n\n"
            yield "data: [DONE]\n\n"
            return

        content = _response_content(response)
        if not content.strip():
            error_chunk = ChatCompletionChunk(
                id=chunk_id,
                model=model,
                choices=[
                    StreamChoice(
                        delta=DeltaMessage(
                            content="The model provider returned an empty response. Retry or select Auto.",
                        ),
                        finish_reason="error",
                    )
                ],
            )
            yield f"data: {error_chunk.model_dump_json()}\n\n"
            yield "data: [DONE]\n\n"
            return
        if content:
            # Stream progressive word deltas at a natural reading/dictation pace
            # so parallel TTS starts speaking while text is still printing.
            tokens = re.findall(r"\S+\s*", content)
            step = max(2, len(tokens) // 45) if len(tokens) > 90 else 2
            delay = min(0.08, 3.6 / max(1, (len(tokens) + step - 1) // step))
            if len(tokens) > step:
                for i in range(0, len(tokens), step):
                    piece = "".join(tokens[i : i + step])
                    content_chunk = ChatCompletionChunk(
                        id=chunk_id,
                        model=model,
                        choices=[StreamChoice(delta=DeltaMessage(content=piece))],
                    )
                    yield f"data: {content_chunk.model_dump_json()}\n\n"
                    await asyncio.sleep(delay)
            else:
                content_chunk = ChatCompletionChunk(
                    id=chunk_id,
                    model=model,
                    choices=[StreamChoice(delta=DeltaMessage(content=content))],
                )
                yield f"data: {content_chunk.model_dump_json()}\n\n"

        import json as _json

        finish_chunk = ChatCompletionChunk(
            id=chunk_id,
            model=model,
            choices=[
                StreamChoice(delta=DeltaMessage(), finish_reason="stop"),
            ],
        )
        finish_data = _json.loads(finish_chunk.model_dump_json())
        finish_data["usage"] = response.usage.model_dump()
        if complexity_info is not None:
            finish_data["complexity"] = complexity_info.model_dump()
        # ``_handle_agent`` already decided whether THIS run produced audio.
        # Streaming used to drop that, leaving clients no way to tell a digest
        # reply from any other, so the desktop UI asked /api/digest instead --
        # a global question that says a digest exists, not that this answer is
        # one. Carry the per-response answer here, like usage and complexity.
        audio_meta = response.choices[0].message.audio if response.choices else None
        if audio_meta is not None:
            finish_data["audio"] = audio_meta.model_dump()
        yield f"data: {_json.dumps(finish_data)}\n\n"

        _record_completed_exchange(
            memory_service,
            query_text,
            content,
            bus=bus,
            source="server.chat.stream",
        )
        yield "data: [DONE]\n\n"

    return StreamingResponse(
        generate(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "Connection": "keep-alive"},
    )


async def _handle_stream_tools(
    engine,
    model: str,
    req: ChatCompletionRequest,
    complexity_info=None,
    *,
    app_config=None,
    bus=None,
    memory_service=None,
):
    """Stream a raw OpenAI-compat function-calling response via SSE.

    Used when the client passes `tools` together with `stream:true`.  Sources
    tool_calls from ``engine.stream_full()`` (which forwards the tools to the
    backend and parses tool_calls out of the streamed response) and emits them
    as SSE deltas, bypassing the agent entirely.  This is the streaming mirror
    of the non-streaming ``_handle_direct`` tool path.

    Engines without a tool-aware ``stream_full`` override fall back to the
    base-class default (content tokens + a ``stop`` finish_reason, no
    tool_calls) — identical to the prior plain-stream behaviour, so this never
    regresses non-tool-capable engines.
    """
    messages = _to_messages(req.messages)
    messages = _ensure_identity_prompt(messages, app_config)
    chunk_id = f"chatcmpl-{uuid.uuid4().hex[:12]}"
    use_cloud = await asyncio.to_thread(_uses_direct_cloud_router, engine, model)
    telemetry_engine = (
        "cloud" if use_cloud else (_engine_key_for_model(engine, model) or "ollama")
    )
    query_text = ""
    for _m in reversed(req.messages):
        if _m.role == "user" and _m.content:
            query_text = _m.content
            break

    async def generate():
        full_content = ""
        # Send the role chunk first (OpenAI convention).
        first_chunk = ChatCompletionChunk(
            id=chunk_id,
            model=model,
            choices=[StreamChoice(delta=DeltaMessage(role="assistant"))],
        )
        yield f"data: {first_chunk.model_dump_json()}\n\n"

        finish_reason = "stop"
        try:
            async for sc in engine.stream_full(
                messages,
                model=model,
                temperature=req.temperature,
                max_tokens=req.max_tokens,
                tools=req.tools,
            ):
                if sc.content:
                    full_content += sc.content
                    content_chunk = ChatCompletionChunk(
                        id=chunk_id,
                        model=model,
                        choices=[StreamChoice(delta=DeltaMessage(content=sc.content))],
                    )
                    yield f"data: {content_chunk.model_dump_json()}\n\n"
                if sc.tool_calls:
                    tc_chunk = ChatCompletionChunk(
                        id=chunk_id,
                        model=model,
                        choices=[
                            StreamChoice(delta=DeltaMessage(tool_calls=sc.tool_calls))
                        ],
                    )
                    yield f"data: {tc_chunk.model_dump_json()}\n\n"
                if sc.finish_reason:
                    finish_reason = sc.finish_reason
        except Exception as exc:
            import logging

            logging.getLogger("openjarvis.server").error(
                "Tool stream error: %s",
                exc,
                exc_info=True,
            )
            error_chunk = ChatCompletionChunk(
                id=chunk_id,
                model=model,
                choices=[
                    StreamChoice(
                        delta=DeltaMessage(
                            content=f"\n\n{_chat_error_message(exc)}",
                        ),
                        finish_reason="stop",
                    )
                ],
            )
            yield f"data: {error_chunk.model_dump_json()}\n\n"
            yield "data: [DONE]\n\n"
            return

        import json as _json

        finish_data = ChatCompletionChunk(
            id=chunk_id,
            model=model,
            choices=[StreamChoice(delta=DeltaMessage(), finish_reason=finish_reason)],
        )
        finish_dict = _json.loads(finish_data.model_dump_json())
        # Tag the finish chunk with the engine label, matching _handle_stream
        # so UI/telemetry consumers see the same field on the tools path.
        finish_dict.setdefault("telemetry", {})
        finish_dict["telemetry"]["engine"] = telemetry_engine
        if complexity_info is not None:
            finish_dict["complexity"] = complexity_info.model_dump()
        yield f"data: {_json.dumps(finish_dict)}\n\n"
        if full_content:
            _record_completed_exchange(
                memory_service,
                query_text,
                full_content,
                bus=bus,
                source="server.chat.stream",
            )
        yield "data: [DONE]\n\n"

    return StreamingResponse(
        generate(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "Connection": "keep-alive"},
    )


async def _handle_stream(
    engine,
    model: str,
    req: ChatCompletionRequest,
    complexity_info=None,
    *,
    trace_store=None,
    app_config=None,
    bus=None,
    memory_service=None,
):
    """Stream response using SSE format.

    This no-agent fallback streams straight from the engine, bypassing the
    ``TraceCollector``. When *trace_store* is set we accumulate the streamed
    tokens and record a minimal ``Trace`` once the stream completes
    successfully.
    """
    import time

    from openjarvis.server.cloud_router import stream_cloud, stream_local

    messages = _to_messages(req.messages)
    messages = _ensure_identity_prompt(messages, app_config)
    chunk_id = f"chatcmpl-{uuid.uuid4().hex[:12]}"

    # Last user message — recorded as the trace query.
    query_text = ""
    for _m in reversed(req.messages):
        if _m.role == "user" and _m.content:
            query_text = _extract_text_content(_m.content)
            break

    # Route directly to the right backend — bypasses engine routing entirely
    # so broken MultiEngine state can never misdirect requests.
    use_cloud = await asyncio.to_thread(_uses_direct_cloud_router, engine, model)
    telemetry_engine = (
        "cloud" if use_cloud else (_engine_key_for_model(engine, model) or "ollama")
    )

    from openjarvis.server.omniroute_guard import get_omniroute_guard

    guard = get_omniroute_guard()
    candidates = [c for c in guard.select_candidate_chain(model) if c] or [model]

    async def generate():
        nonlocal model
        started_at = time.time()
        full_content = ""
        # Start with the configured route, then correct it below if the
        # MultiEngine safety path deliberately bypasses that route.
        actual_telemetry_engine = telemetry_engine
        # Send role chunk first
        first_chunk = ChatCompletionChunk(
            id=chunk_id,
            model=model,
            choices=[
                StreamChoice(
                    delta=DeltaMessage(role="assistant"),
                )
            ],
        )
        yield f"data: {first_chunk.model_dump_json()}\n\n"

        last_exc: Exception | None = None
        for cand in candidates:
            cand_cloud = await asyncio.to_thread(_uses_direct_cloud_router, engine, cand)
            actual_telemetry_engine = (
                "cloud" if cand_cloud else (_engine_key_for_model(engine, cand) or "ollama")
            )
            try:
                if cand_cloud:
                    token_iter = stream_cloud(
                        cand, messages, req.temperature, req.max_tokens
                    )
                else:
                    _use_local_fallback = False
                    try:
                        from openjarvis.engine.multi import MultiEngine

                        _inner = getattr(engine, "_inner", engine)
                        if isinstance(_inner, MultiEngine):
                            _routed = _inner._engine_for(cand)
                            if _routed is not None and getattr(_routed, "is_cloud", False):
                                _use_local_fallback = True
                    except Exception:
                        pass
                    if _use_local_fallback:
                        actual_telemetry_engine = "ollama"
                        token_iter = stream_local(
                            cand, messages, req.temperature, req.max_tokens
                        )
                    else:
                        token_iter = engine.stream(
                            messages,
                            model=cand,
                            temperature=req.temperature,
                            max_tokens=req.max_tokens,
                        )
                async for token in token_iter:
                    full_content += token
                    chunk = ChatCompletionChunk(
                        id=chunk_id,
                        model=cand,
                        choices=[
                            StreamChoice(
                                delta=DeltaMessage(content=token),
                            )
                        ],
                    )
                    yield f"data: {chunk.model_dump_json()}\n\n"
                if not full_content.strip():
                    guard.record_failure(cand, "empty response")
                    if cand != candidates[-1]:
                        logging.getLogger("openjarvis.server").warning(
                            "Stream route %s returned empty response; falling back",
                            cand,
                        )
                        continue
                model = cand
                guard.record_success(cand, (time.time() - started_at) * 1000.0)
                break
            except Exception as exc:
                last_exc = exc
                guard.record_failure(cand, str(exc))
                if not full_content.strip() and cand != candidates[-1]:
                    logging.getLogger("openjarvis.server").warning(
                        "Stream route %s failed (%s); falling back",
                        cand,
                        exc,
                    )
                    continue
                logging.getLogger("openjarvis.server").error(
                    "Stream error: %s",
                    exc,
                    exc_info=True,
                )
                error_chunk = ChatCompletionChunk(
                    id=chunk_id,
                    model=cand,
                    choices=[
                        StreamChoice(
                            delta=DeltaMessage(
                                content=f"\n\nError during generation: {exc}",
                            ),
                            finish_reason="stop",
                        )
                    ],
                )
                yield f"data: {error_chunk.model_dump_json()}\n\n"
                yield "data: [DONE]\n\n"
                return

        if not full_content.strip():
            error_chunk = ChatCompletionChunk(
                id=chunk_id,
                model=model,
                choices=[
                    StreamChoice(
                        delta=DeltaMessage(
                            content="The model provider returned an empty response. Retry or select Auto.",
                        ),
                        finish_reason="error",
                    )
                ],
            )
            yield f"data: {error_chunk.model_dump_json()}\n\n"
            yield "data: [DONE]\n\n"
            return

        # Record a trace for the completed stream (best-effort; never breaks
        # the response). Mirrors the agent path so streamed chats also
        # populate traces.db.
        if trace_store is not None and full_content:
            from openjarvis.traces.collector import record_response_trace

            record_response_trace(
                trace_store,
                query=query_text,
                result=full_content,
                model=model,
                engine=actual_telemetry_engine,
                started_at=started_at,
                ended_at=time.time(),
            )

        if full_content:
            _record_completed_exchange(
                memory_service,
                query_text,
                full_content,
                bus=bus,
                source="server.chat.stream",
            )

        # Send finish chunk with usage data if available
        import json as _json

        finish_data = ChatCompletionChunk(
            id=chunk_id,
            model=model,
            choices=[
                StreamChoice(
                    delta=DeltaMessage(),
                    finish_reason="stop",
                )
            ],
        )
        finish_dict = _json.loads(finish_data.model_dump_json())

        # Tag the finish chunk with the backend that actually yielded tokens,
        # including the explicit local fallback around a stale MultiEngine map.
        finish_dict.setdefault("telemetry", {})
        finish_dict["telemetry"]["engine"] = actual_telemetry_engine

        if complexity_info is not None:
            finish_dict["complexity"] = complexity_info.model_dump()

        yield f"data: {_json.dumps(finish_dict)}\n\n"
        yield "data: [DONE]\n\n"

    return StreamingResponse(
        generate(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "Connection": "keep-alive"},
    )


@router.get("/v1/models")
async def list_models(request: Request) -> ModelListResponse:
    """List selectable engine models for the installed-model picker.

    Direct cloud models live in the Cloud Models tab. Models advertised by a
    configured LiteLLM engine remain here because LiteLLM owns their routing
    and may use provider-qualified IDs that resemble OpenRouter IDs.
    """
    from openjarvis.server.cloud_router import is_cloud_model, list_local_models

    # Prefer engine.list_models() so mock engines work in tests.
    # Filter out direct-cloud model IDs that may appear via MultiEngine, but
    # retain provider-qualified IDs owned by configured engines like LiteLLM or NIM.
    # Fall back to direct Ollama query only when the engine returns nothing.
    engine = request.app.state.engine
    all_ids = await asyncio.to_thread(engine.list_models)
    known_models = set(all_ids)
    model_ids = [
        m
        for m in all_ids
        if not is_cloud_model(m)
        or _engine_key_for_model(engine, m) in ("litellm", "nim")
        or _local_engine_advertises(engine, m, known_models=known_models)
    ]
    if not model_ids:
        model_ids = await list_local_models()

    # Keep embed-only models out of the chat model picker. They still work for
    # memory/retrieval via the embedder path; putting them in /v1/models made
    # the UI auto-select nomic-embed-text and fail every generation with 400.
    model_ids = [m for m in model_ids if not is_embed_only_model(m)]

    # Put the server's configured model first. The web UI auto-selects
    # chatModels[0] when it has no stored preference, so without this the
    # picker lands on whatever the engine happens to list first (e.g. a 1B
    # model) instead of [intelligence] default_model.
    active_model = getattr(request.app.state, "model", "")
    if active_model and active_model in model_ids:
        model_ids = [active_model] + [m for m in model_ids if m != active_model]
    model_ids = ["auto"] + [m for m in model_ids if m != "auto"]

    return ModelListResponse(
        data=[
            ModelObject(
                id=mid,
                owned_by=(
                    _engine_key_for_model(engine, mid)
                    if _engine_key_for_model(engine, mid) in ("litellm", "nim")
                    else "openjarvis"
                ),
            )
            for mid in model_ids
        ],
    )


def _find_ollama_engine(engine: Any) -> Any:
    """Unwrap decorator/MultiEngine layers to find a configured Ollama engine."""
    seen: set[int] = set()
    cur = engine
    while cur is not None and id(cur) not in seen:
        seen.add(id(cur))
        if getattr(cur, "engine_id", "") == "ollama":
            return cur
        inner = getattr(cur, "_inner", None)
        if inner is not None:
            cur = inner
            continue
        engines_list = getattr(cur, "_engines", None)
        if isinstance(engines_list, list):
            for k, eng in engines_list:
                if k == "ollama" or getattr(eng, "engine_id", "") == "ollama":
                    return _find_ollama_engine(eng)
        break
    return None


@router.post("/v1/models/pull")
async def pull_model(request: Request):
    """Pull / download a model from the Ollama registry."""
    body = await request.json()
    model_name = body.get("model", "").strip()
    if not model_name:
        raise HTTPException(status_code=400, detail="'model' field is required")

    ollama_engine = _find_ollama_engine(request.app.state.engine)
    engine_name = getattr(request.app.state, "engine_name", "")
    # Only Ollama supports pulling
    if ollama_engine is None and engine_name != "ollama":
        raise HTTPException(
            status_code=501,
            detail="Model pulling is only supported with the Ollama engine",
        )

    import httpx as _httpx

    target_engine = ollama_engine or request.app.state.engine
    host = getattr(target_engine, "_host", "http://localhost:11434")
    try:
        async with _httpx.AsyncClient(base_url=host, timeout=600.0) as client:
            resp = await client.post(
                "/api/pull",
                json={"name": model_name, "stream": False},
            )
        resp.raise_for_status()
    except (_httpx.ConnectError, _httpx.TimeoutException) as exc:
        raise HTTPException(status_code=502, detail=f"Ollama unreachable: {exc}")
    except _httpx.HTTPStatusError as exc:
        raise HTTPException(
            status_code=exc.response.status_code,
            detail=f"Ollama error: {exc.response.text[:300]}",
        )

    return {"status": "ok", "model": model_name}


@router.delete("/v1/models/{model_name:path}")
async def delete_model(model_name: str, request: Request):
    """Delete a model from Ollama."""
    ollama_engine = _find_ollama_engine(request.app.state.engine)
    engine_name = getattr(request.app.state, "engine_name", "")
    if ollama_engine is None and engine_name != "ollama":
        raise HTTPException(status_code=501, detail="Only supported with Ollama engine")

    import httpx as _httpx

    target_engine = ollama_engine or request.app.state.engine
    host = getattr(target_engine, "_host", "http://localhost:11434")
    try:
        async with _httpx.AsyncClient(base_url=host, timeout=30.0) as client:
            resp = await client.request(
                "DELETE",
                "/api/delete",
                json={"name": model_name},
            )
        resp.raise_for_status()
    except (_httpx.ConnectError, _httpx.TimeoutException) as exc:
        raise HTTPException(status_code=502, detail=f"Ollama unreachable: {exc}")
    except _httpx.HTTPStatusError as exc:
        raise HTTPException(
            status_code=exc.response.status_code,
            detail=f"Ollama error: {exc.response.text[:300]}",
        )

    return {"status": "deleted", "model": model_name}


@router.post("/v1/cloud/reload")
async def reload_cloud_engine(request: Request):
    """Hot-reload cloud API keys and (re-)initialize the cloud engine.

    Called by the desktop app immediately after the user saves a cloud API
    key so that cloud models become available without a full app restart.
    """
    import os

    submitted_keys: dict[str, str] | None = None
    try:
        body = await request.json()
        raw_keys = body.get("keys") if isinstance(body, dict) else None
        if isinstance(raw_keys, dict):
            submitted_keys = {
                str(k): str(v)
                for k, v in raw_keys.items()
                if str(k).endswith("_API_KEY")
            }
    except Exception:
        submitted_keys = None

    if submitted_keys is not None:
        for key, value in submitted_keys.items():
            if value:
                os.environ[key] = value
            else:
                os.environ.pop(key, None)
    else:
        # Compatibility fallback for non-desktop/manual configurations.
        keys_path = get_config_dir() / "cloud-keys.env"
        if keys_path.exists():
            for raw_line in keys_path.read_text(encoding="utf-8").splitlines():
                line = raw_line.strip()
                if line and not line.startswith("#") and "=" in line:
                    k, v = line.split("=", 1)
                    val = v.strip()
                    if (val.startswith('"') and val.endswith('"')) or (
                        val.startswith("'") and val.endswith("'")
                    ):
                        if len(val) >= 2:
                            val = val[1:-1]
                    os.environ[k.strip()] = val

    # Try to build a fresh CloudEngine.
    try:
        from openjarvis.engine.cloud import CloudEngine
        from openjarvis.engine.multi import MultiEngine

        cloud = CloudEngine()
        if not cloud.health():
            return {
                "status": "no_cloud",
                "message": "No cloud models available (check API keys)",
            }
    except Exception as exc:
        return {"status": "error", "message": str(exc)}

    # Locate the innermost engine, working through Guardrails/Instrumented layers.
    outer = request.app.state.engine
    inner = outer
    while hasattr(inner, "_inner"):
        inner = inner._inner

    app_cfg = getattr(request.app.state, "config", None)
    if app_cfg is not None and getattr(getattr(app_cfg, "security", None), "enabled", False):
        try:
            from openjarvis.security.setup import setup_security

            sec = setup_security(app_cfg)
            if sec.guardrails is not None:
                from openjarvis.security.guardrails import GuardrailsEngine

                cloud = GuardrailsEngine(
                    cloud,
                    sec.guardrails,
                    bus=getattr(request.app.state, "bus", None),
                )
        except Exception:
            logger.debug("Security wrapping on cloud reload skipped", exc_info=True)

    if isinstance(inner, MultiEngine):
        old_cloud = [e for k, e in inner._engines if k == "cloud"]
        new_engines = [(k, e) for k, e in inner._engines if k != "cloud"]
        new_engines.append(("cloud", cloud))
        inner._engines = new_engines
        inner._refresh_map()
        for old_eng in old_cloud:
            close_fn = getattr(old_eng, "close", None)
            if callable(close_fn):
                try:
                    close_fn()
                except Exception:
                    pass
    else:
        # Wrap the existing engine (which may be security-wrapped) with a new
        # MultiEngine that includes the cloud engine.
        engine_name = getattr(request.app.state, "engine_name", "local")
        new_multi = MultiEngine([(engine_name, inner), ("cloud", cloud)])
        if hasattr(outer, "_inner"):
            outer._inner = new_multi
        else:
            request.app.state.engine = new_multi
        request.app.state.engine_name = "multi"

    return {"status": "ok", "message": "Cloud engine reloaded"}


@router.get("/v1/savings")
async def savings(request: Request):
    """Return savings summary compared to cloud providers.

    Only includes telemetry from the current server session so that
    counters start at zero each time a new model + agent is launched.
    """
    from openjarvis.core.config import DEFAULT_CONFIG_DIR
    from openjarvis.server.savings import compute_savings, savings_to_dict
    from openjarvis.telemetry.aggregator import TelemetryAggregator

    db_path = DEFAULT_CONFIG_DIR / "telemetry.db"
    if not db_path.exists():
        empty = compute_savings(0, 0, 0)
        return savings_to_dict(empty)

    session_start = getattr(request.app.state, "session_start", None)

    agg = TelemetryAggregator(db_path)
    try:
        # current_methodology_only excludes pre-fix legacy rows from
        # the leaderboard's per-token efficiency numerator/denominator
        # — see the comment on _time_filter for the bimodal-Wh/token
        # background.
        summary = agg.summary(since=session_start, current_methodology_only=True)
        # Exclude cloud model tokens from savings — only local
        # inference counts toward cost savings.
        _cloud_prefixes = (
            "gpt-",
            "o1-",
            "o3-",
            "o4-",
            "claude-",
            "gemini-",
            "openrouter/",
        )
        local_models = [
            m
            for m in summary.per_model
            if not any(m.model_id.startswith(p) for p in _cloud_prefixes)
        ]
        result = compute_savings(
            prompt_tokens=sum(m.prompt_tokens for m in local_models),
            completion_tokens=sum(m.completion_tokens for m in local_models),
            total_calls=sum(m.call_count for m in local_models),
            session_start=session_start if session_start else 0.0,
            prompt_tokens_evaluated=sum(
                m.prompt_tokens_evaluated for m in local_models
            ),
        )
        return savings_to_dict(result)
    finally:
        agg.close()


@router.post("/v1/telemetry/reset")
async def reset_telemetry():
    """Clear all stored telemetry records.

    Useful after updating token-counting methodology — clears
    historical records that were computed under the old rules so
    that the savings dashboard and leaderboard submissions start
    fresh with corrected values.
    """
    from openjarvis.core.config import DEFAULT_CONFIG_DIR
    from openjarvis.telemetry.aggregator import TelemetryAggregator

    db_path = DEFAULT_CONFIG_DIR / "telemetry.db"
    if not db_path.exists():
        return {"status": "ok", "records_cleared": 0}

    agg = TelemetryAggregator(db_path)
    try:
        count = agg.clear()
    finally:
        agg.close()
    return {"status": "ok", "records_cleared": count}


@router.get("/v1/info")
async def server_info(request: Request):
    """Return server configuration: model, agent, engine."""
    agent = getattr(request.app.state, "agent", None)
    agent_id = getattr(agent, "agent_id", None) if agent else None
    # Fall back to configured agent name if agent didn't instantiate
    if agent_id is None:
        agent_id = getattr(request.app.state, "agent_name", None)
    return {
        "model": getattr(request.app.state, "model", ""),
        "agent": agent_id,
        "engine": getattr(request.app.state, "engine_name", ""),
    }


@router.get("/health")
async def health(request: Request):
    """Health check endpoint."""
    engine = request.app.state.engine
    healthy = await asyncio.to_thread(engine.health)
    if not healthy:
        raise HTTPException(status_code=503, detail="Engine unhealthy")
    return {"status": "ok"}


# ---------------------------------------------------------------------------
# Channel endpoints
# ---------------------------------------------------------------------------


@router.get("/v1/channels")
async def list_channels(request: Request):
    """List available messaging channels."""
    bridge = getattr(request.app.state, "channel_bridge", None)
    if bridge is None:
        return {"channels": [], "message": "Channel bridge not configured"}
    channels = bridge.list_channels()
    return {"channels": channels, "status": bridge.status().value}


@router.post("/v1/channels/send")
async def channel_send(request: Request):
    """Send a message to a channel."""
    bridge = getattr(request.app.state, "channel_bridge", None)
    if bridge is None:
        raise HTTPException(status_code=503, detail="Channel bridge not configured")

    body = await request.json()
    channel_name = body.get("channel", "")
    content = body.get("content", "")
    conversation_id = body.get("conversation_id", "")

    if not channel_name or not content:
        raise HTTPException(
            status_code=400,
            detail="'channel' and 'content' are required",
        )

    ok = bridge.send(channel_name, content, conversation_id=conversation_id)
    if not ok:
        raise HTTPException(status_code=502, detail="Failed to send message")
    return {"status": "sent", "channel": channel_name}


@router.get("/v1/channels/status")
async def channel_status(request: Request):
    """Return channel bridge connection status."""
    bridge = getattr(request.app.state, "channel_bridge", None)
    if bridge is None:
        return {"status": "not_configured"}
    return {"status": bridge.status().value}


# ---------------------------------------------------------------------------
# Security scan endpoint
# ---------------------------------------------------------------------------


@router.get("/v1/security/scan")
async def security_scan():
    """Run a read-only security environment audit and return findings."""
    from openjarvis.cli.scan_cmd import PrivacyScanner

    scanner = PrivacyScanner()
    results = await asyncio.to_thread(scanner.run_all)
    return {
        "has_warnings": any(r.status == "warn" for r in results),
        "has_failures": any(r.status == "fail" for r in results),
        "findings": [
            {
                "name": r.name,
                "status": r.status,
                "message": r.message,
                "platform": r.platform,
            }
            for r in results
        ],
    }


@router.post("/v1/chat/cancel")
async def cancel_chat(request: Request):
    """Best-effort cancellation for an in-flight chat request."""
    from openjarvis.server.omniroute_guard import get_omniroute_guard

    body = await request.json()
    rid = str(body.get("request_id", "")).strip()
    found = get_omniroute_guard().cancel_request(rid) if rid else False
    return {"status": "ok", "request_id": rid, "cancelled": found}


@router.get("/v1/routing/status")
async def routing_status():
    """Return OmniRoute concurrency, circuit-breaker, and routing mode health."""
    from openjarvis.server.omniroute_guard import CURATED_ROUTING_MODES, get_omniroute_guard

    return {
        "modes": CURATED_ROUTING_MODES,
        "guard": get_omniroute_guard().status_snapshot(),
    }


__all__ = ["router"]
