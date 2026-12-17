"""Verified deterministic fast paths & telemetry for Stewpid.

Executes high-confidence deterministic intents directly against live tools
(zero LLM round-trips), verifies real outcomes before reporting success, and
falls back cleanly to the OrchestratorAgent when uncertain or on error.
"""

from __future__ import annotations

import asyncio
import json
import re
import time
import uuid
from typing import Any, AsyncIterator, Dict, Optional

from fastapi.responses import JSONResponse, StreamingResponse

from openjarvis.learning.routing.intent import IntentPrediction

_HINGLISH_GREET_RE = re.compile(
    r"\b(?:bhai|namaste|kaise|haal|kya|sun|sunno|yaar|acha|accha|theek|thik)\b",
    re.IGNORECASE,
)


def _find_tool(agent: Any, name: str) -> Any | None:
    if agent is None:
        return None
    tools = getattr(agent, "_tools", None)
    if not tools:
        return None
    if isinstance(tools, dict):
        if name in tools:
            return tools[name]
        iterable = tools.values()
    else:
        iterable = tools
    for tool in iterable:
        spec = getattr(tool, "spec", None)
        if getattr(spec, "name", None) == name:
            return tool
    return None


def _run_tool_sync(tool: Any, kwargs: Dict[str, Any]) -> Dict[str, Any]:
    raw = tool.execute(**kwargs)
    if getattr(raw, "success", True) is False:
        err_msg = getattr(raw, "content", None) or getattr(raw, "error", None) or "tool returned failure"
        return {"ok": False, "verified": False, "error": str(err_msg)}
    if getattr(raw, "error", None):
        return {"ok": False, "verified": False, "error": str(raw.error)}
    content = getattr(raw, "content", None)
    if content is None:
        content = getattr(raw, "output", raw)
    if isinstance(content, dict):
        return content
    if isinstance(content, str):
        try:
            parsed = json.loads(content)
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            return {"ok": False, "verified": False, "error": content}
    return {"ok": False, "verified": False, "error": f"Unexpected tool output: {type(content).__name__}"}


def _format_greeting(user_text: str) -> str:
    if _HINGLISH_GREET_RE.search(user_text or ""):
        return "Hey! Stewpid ready hai — batao kya karna hai?"
    return "Hey! Stewpid is ready. What would you like me to do?"


def _format_youtube_play_reply(data: Dict[str, Any]) -> str:
    title = data.get("video_title") or data.get("window_title") or "YouTube video"
    playing = data.get("playing")
    muted = data.get("muted")
    reused = data.get("reused_tab")
    url = data.get("url") or ""
    verified = bool(data.get("verified"))
    tab_note = "in the existing YouTube tab" if reused else "in a Brave tab"
    if verified:
        return (
            f"Playing **{title}** {tab_note} (verified: playing=true, audio=unmuted)."
            + (f"\nURL: {url}" if url else "")
        )
    return (
        f"Opened **{title}** {tab_note}, but playback could not be fully verified "
        f"(playing={playing}, muted={muted})."
        + (f"\nURL: {url}" if url else "")
    )


def _format_youtube_control_reply(data: Dict[str, Any]) -> str:
    ctrl = str(data.get("control", "status")).lower()
    playing = data.get("playing")
    muted = data.get("muted")
    tab = data.get("tab_title") or "YouTube"
    verified = bool(data.get("verified"))
    if ctrl == "status":
        return f"YouTube tab **{tab}** — playing={playing}, muted={muted}."
    if verified:
        return f"YouTube **{ctrl}** applied on **{tab}** (verified: playing={playing}, muted={muted})."
    return f"Attempted YouTube **{ctrl}** on **{tab}**, current state: playing={playing}, muted={muted}."


def _format_open_url_reply(data: Dict[str, Any]) -> str:
    url = data.get("url") or ""
    reused = data.get("reused_tab")
    title = data.get("window_title") or url
    where = "reused matching Brave tab" if reused else "opened in Brave"
    return f"Opened **{url}** ({where}: {title})."


def _format_list_tabs_reply(data: Dict[str, Any]) -> str:
    tabs = data.get("tabs") or []
    if not tabs:
        return "No open Brave tabs were found."
    lines = [f"Open Brave tabs ({len(tabs)}):"]
    for idx, t in enumerate(tabs, 1):
        mark = " *(active)*" if t.get("selected") else ""
        lines.append(f"{idx}. {t.get('title', 'Untitled')}{mark}")
    return "\n".join(lines)


async def try_execute_fast_path(
    *,
    prediction: IntentPrediction,
    user_text: str,
    agent: Any,
    stream: bool,
    requested_model: str,
    request: Any = None,
    session_id: Optional[str] = None,
) -> Any | None:
    """Attempt deterministic verified execution (with SOP + permissions); return Response or None to fall back."""
    t_tool_start = time.perf_counter()
    intent = prediction.intent
    entities = prediction.entities
    reply_text: Optional[str] = None
    verified = True
    sop_name: Optional[str] = None

    # SOP slot clarification when user asks an incomplete parameterized action (e.g. "open website")
    if prediction.route_mode != "deterministic_fast_path" and intent in {"youtube_play", "brave_open_url"}:
        try:
            from openjarvis.learning.sop_engine import get_sop_engine

            sop_match = get_sop_engine().match(intent=intent, user_text=user_text, entities=entities)
            if sop_match.needs_clarification and sop_match.clarification_prompt:
                reply_text = sop_match.clarification_prompt
                intent = f"{intent}:clarify"
            else:
                return None
        except Exception:
            return None
    elif prediction.route_mode != "deterministic_fast_path":
        return None

    if reply_text is None and intent == "greeting":
        reply_text = _format_greeting(user_text)
    elif reply_text is None and intent == "youtube_play":
        sop_name = "play_youtube_in_gyan_personal"
        tool = _find_tool(agent, "brave_play_youtube")
        if tool is None:
            return None
        data = await asyncio.to_thread(
            _run_tool_sync,
            tool,
            {
                "query": entities.get("query", ""),
                "profile": entities.get("profile", "gyan"),
                "new_tab": bool(entities.get("new_tab", False)),
            },
        )
        if not data.get("ok"):
            try:
                from openjarvis.learning.sop_engine import get_sop_engine

                get_sop_engine().record_outcome(sop_name, success=False)
            except Exception:
                pass
            return None
        verified = bool(data.get("verified"))
        reply_text = _format_youtube_play_reply(data)
    elif reply_text is None and intent == "youtube_control":
        sop_name = "control_youtube_playback"
        tool = _find_tool(agent, "brave_youtube_control")
        if tool is None:
            return None
        data = await asyncio.to_thread(
            _run_tool_sync,
            tool,
            {"control": entities.get("control", "status")},
        )
        if not data.get("ok"):
            return None
        verified = bool(data.get("verified"))
        reply_text = _format_youtube_control_reply(data)
    elif reply_text is None and intent == "brave_open_url":
        sop_name = "open_website_in_gyan_personal"
        dest_url = str(entities.get("url", ""))
        try:
            from openjarvis.server.browser_permissions import get_browser_permission_manager

            allowed, deny_reason = get_browser_permission_manager().check_action_allowed(dest_url, "interact")
            if not allowed:
                reply_text = f"Blocked by Browser Permission Centre: {deny_reason}"
                verified = False
        except Exception:
            pass
        if reply_text is None:
            tool = _find_tool(agent, "brave_open_url")
            if tool is None:
                return None
            data = await asyncio.to_thread(
                _run_tool_sync,
                tool,
                {
                    "url": dest_url,
                    "profile": entities.get("profile", "gyan"),
                    "new_tab": bool(entities.get("new_tab", False)),
                },
            )
            if not data.get("ok"):
                return None
            verified = bool(data.get("verified", True))
            reply_text = _format_open_url_reply(data)
    elif reply_text is None and intent == "brave_list_tabs":
        tool = _find_tool(agent, "brave_list_tabs")
        if tool is None:
            return None
        data = await asyncio.to_thread(_run_tool_sync, tool, {})
        if not data.get("ok"):
            return None
        reply_text = _format_list_tabs_reply(data)
    elif reply_text is None:
        return None

    tool_ms = round((time.perf_counter() - t_tool_start) * 1000, 2)
    try:
        from openjarvis.memory.personal_memory import get_personal_memory_store

        if sop_name:
            from openjarvis.learning.sop_engine import get_sop_engine

            get_sop_engine().record_outcome(sop_name, success=verified)
        get_personal_memory_store().record_metric(
            key=f"fast_path:{intent}",
            kind="tool",
            success=verified,
            latency_ms=tool_ms,
            input_tokens=0,
        )
    except Exception:
        pass
    total_ms = round(prediction.latency_ms + tool_ms, 2)
    telemetry = {
        "intent": intent,
        "confidence": prediction.confidence,
        "route_mode": prediction.route_mode,
        "selected_model": "deterministic",
        "verified": verified,
        "intent_ms": prediction.latency_ms,
        "tool_ms": tool_ms,
        "total_ms": total_ms,
    }

    # Best-effort persistence to session_store + trace_store
    if request is not None:
        try:
            from openjarvis.server.routes import _record_completed_exchange

            _record_completed_exchange(
                getattr(request.app.state, "memory_service", None),
                user_text,
                reply_text,
                bus=getattr(request.app.state, "bus", None),
                source="server.fast_path",
            )
        except Exception:
            pass
        try:
            from openjarvis.traces.collector import record_response_trace

            trace_store = getattr(request.app.state, "trace_store", None)
            if trace_store is not None:
                record_response_trace(
                    trace_store,
                    agent_name=f"fast_path:{intent}",
                    model="deterministic",
                    query=user_text,
                    response_text=reply_text,
                    latency_seconds=total_ms / 1000.0,
                    tokens_prompt=0,
                    tokens_generated=max(1, len(reply_text.split())),
                )
        except Exception:
            pass

    completion_id = f"chatcmpl-{uuid.uuid4().hex[:12]}"
    created = int(time.time())
    model_label = requested_model or f"deterministic:{intent}"

    if not stream:
        return JSONResponse(
            content={
                "id": completion_id,
                "object": "chat.completion",
                "created": created,
                "model": model_label,
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": reply_text},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {
                    "prompt_tokens": 0,
                    "completion_tokens": max(1, len(reply_text.split())),
                    "total_tokens": max(1, len(reply_text.split())),
                },
                "stewpid_telemetry": telemetry,
            }
        )

    async def _sse() -> AsyncIterator[str]:
        chunk1 = {
            "id": completion_id,
            "object": "chat.completion.chunk",
            "created": created,
            "model": model_label,
            "choices": [{"index": 0, "delta": {"role": "assistant", "content": reply_text}, "finish_reason": None}],
        }
        yield f"data: {json.dumps(chunk1)}\n\n"
        chunk2 = {
            "id": completion_id,
            "object": "chat.completion.chunk",
            "created": created,
            "model": model_label,
            "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
            "usage": {
                "prompt_tokens": 0,
                "completion_tokens": max(1, len(reply_text.split())),
                "total_tokens": max(1, len(reply_text.split())),
            },
            "stewpid_telemetry": telemetry,
        }
        yield f"data: {json.dumps(chunk2)}\n\n"
        yield "data: [DONE]\n\n"

    return StreamingResponse(_sse(), media_type="text/event-stream")


__all__ = ["try_execute_fast_path"]
