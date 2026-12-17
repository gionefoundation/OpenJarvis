"""Per-request token accounting & context-budget breakdown for Stewpid.

Instruments every request and LLM call with explicit token attribution:
- request_id / trace_id, model, route_mode
- model_calls & whether usage is cumulative across agent turns vs per-call
- breakdown by category: system_prompt, conversation_history, memory,
  tool_schemas, tool_outputs, retries_fallback, provider usage & latency
Also provides tight budget enforcement (rolling history trim + stale tool compaction).
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence


def estimate_tokens(text: Any) -> int:
    """Fast deterministic token estimator (~3.8 chars/token on mixed code/prose)."""
    if not text:
        return 0
    if isinstance(text, list):
        # Multimodal parts list: count text parts cleanly + image placeholder tokens (~256)
        total = 0
        for part in text:
            if isinstance(part, dict):
                if part.get("type") == "text":
                    total += estimate_tokens(part.get("text", ""))
                elif part.get("type") in {"image_url", "image"}:
                    total += 256
                else:
                    total += estimate_tokens(json.dumps(part))
            else:
                total += estimate_tokens(str(part))
        return total
    s = str(text)
    if not s:
        return 0
    return max(1, math.ceil(len(s) / 3.8))


@dataclass
class TokenAuditRecord:
    """Granular token & latency breakdown for one user request."""

    request_id: str
    trace_id: str = ""
    model: str = ""
    route_mode: str = ""
    model_calls: int = 0
    cumulative_across_turns: bool = False
    input_tokens_reported: int = 0
    output_tokens_reported: int = 0
    last_call_input_tokens: int = 0
    system_prompt_tokens: int = 0
    history_tokens: int = 0
    memory_tokens: int = 0
    tool_schema_tokens: int = 0
    tool_output_tokens: int = 0
    retries_fallback_tokens: int = 0
    latency_ms: float = 0.0
    provider_usage: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "request_id": self.request_id,
            "trace_id": self.trace_id,
            "model": self.model,
            "route_mode": self.route_mode,
            "model_calls": self.model_calls,
            "usage_semantics": "cumulative_across_turns" if self.cumulative_across_turns else "per_call",
            "input_tokens": self.input_tokens_reported,
            "output_tokens": self.output_tokens_reported,
            "last_call_input_tokens": self.last_call_input_tokens,
            "breakdown_est": {
                "system_prompt_tokens": self.system_prompt_tokens,
                "history_tokens": self.history_tokens,
                "memory_tokens": self.memory_tokens,
                "tool_schema_tokens": self.tool_schema_tokens,
                "tool_output_tokens": self.tool_output_tokens,
                "retries_fallback_tokens": self.retries_fallback_tokens,
            },
            "latency_ms": round(self.latency_ms, 2),
            "provider_usage": self.provider_usage,
        }


def analyze_message_tokens(
    messages: Sequence[Any],
    *,
    tools: Optional[Sequence[Dict[str, Any]]] = None,
) -> Dict[str, int]:
    """Compute per-bucket token estimates across messages + tool schemas."""
    sys_tok = 0
    mem_tok = 0
    hist_tok = 0
    tool_out_tok = 0

    for msg in messages or []:
        role = getattr(getattr(msg, "role", None), "value", None) or getattr(msg, "role", "")
        content = getattr(msg, "content", "")
        est = estimate_tokens(content)
        role_str = str(role).lower()
        if role_str == "system":
            text_s = str(content)
            # Separate memory/context snippet inside system prompt when tagged
            if "Relevant Memory" in text_s or "USER_PREFERENCES" in text_s or "[Memory Context]" in text_s:
                mem_tok += min(est, max(0, est // 3))
                sys_tok += est - min(est, max(0, est // 3))
            else:
                sys_tok += est
        elif role_str == "tool":
            tool_out_tok += est
        else:
            hist_tok += est

    schema_tok = estimate_tokens(json.dumps(list(tools))) if tools else 0
    return {
        "system_prompt_tokens": sys_tok,
        "memory_tokens": mem_tok,
        "history_tokens": hist_tok,
        "tool_output_tokens": tool_out_tok,
        "tool_schema_tokens": schema_tok,
    }


def compact_history_budget(
    messages: List[Any],
    *,
    max_recent_messages: int = 8,
    max_history_chars: int = 12_000,
) -> List[Any]:
    """Keep leading system messages + bounded recent history with a compact summary."""
    if not messages or len(messages) <= max_recent_messages + 1:
        return messages

    leading_system = [m for m in messages if str(getattr(getattr(m, "role", None), "value", getattr(m, "role", ""))).lower() == "system"]
    non_system = [m for m in messages if m not in leading_system]
    if len(non_system) <= max_recent_messages:
        return messages

    older = non_system[:-max_recent_messages]
    recent = non_system[-max_recent_messages:]

    # Build a crisp single-line digest of older turns rather than resending kilobytes
    snippets: List[str] = []
    for m in older[-6:]:
        role = getattr(getattr(m, "role", None), "value", getattr(m, "role", "user"))
        raw = getattr(m, "content", "")
        text = str(raw if isinstance(raw, str) else "multimodal message").strip().replace("\n", " ")
        if text:
            snippets.append(f"{role}: {text[:120]}")
    if snippets:
        summary_msg = type(non_system[0])(
            role="system",
            content="[Earlier conversation summary]\n" + "\n".join(snippets),
        )
        # Enforce max_history_chars across recent messages by trimming stale tool outputs
        total_chars = 0
        trimmed_recent = []
        for m in reversed(recent):
            c = getattr(m, "content", "")
            c_len = len(c) if isinstance(c, str) else 400
            if total_chars + c_len > max_history_chars and isinstance(c, str) and len(c) > 600:
                m = m.model_copy(update={"content": c[:500] + "\n...[compacted for context budget]"}) if hasattr(m, "model_copy") else m
            total_chars += min(c_len, max_history_chars)
            trimmed_recent.append(m)
        trimmed_recent.reverse()
        return [*leading_system, summary_msg, *trimmed_recent]
    return [*leading_system, *recent]


def filter_tool_names_for_intent(intent: str, route_mode: str, all_tools: Sequence[Any]) -> Optional[set[str]]:
    """Return minimal relevant tool names for intent/route, avoiding 23-tool schema bloat.

    Returns ``None`` when all tools should remain available (unknown/complex tasks).
    """
    if route_mode in {"fast_llm", "coding_llm", "reasoning_llm"}:
        # Pure conversational / Q&A / coding synthesis needs zero MCP tool schemas
        return set()

    intent_l = (intent or "").lower()
    available = {
        getattr(getattr(t, "spec", None), "name", "")
        for t in all_tools
        if getattr(getattr(t, "spec", None), "name", "")
    }
    if not available:
        return None

    if intent_l in {"greeting", "chat", "chitchat"}:
        return set()
    if intent_l.startswith("youtube") or intent_l.startswith("brave"):
        selected = {n for n in available if n.startswith("brave_") or n in {"Snapshot", "Click", "Type", "Scroll", "Shortcut", "WaitFor"}}
        return selected or None
    if intent_l in {"photo_curate", "photo", "photo_curation"}:
        selected = {n for n in available if n in {"photo_curate", "list_directory", "fs_manage"}}
        return selected or None
    if intent_l in {"shell_exec", "shell", "command", "terminal", "system_op"}:
        selected = {n for n in available if n in {"shell_exec", "request_admin_powershell", "file_read", "list_directory"}}
        return selected or None
    if intent_l in {"scheduler", "schedule", "reminder", "cron"} or intent_l.startswith("schedule"):
        selected = {
            n
            for n in available
            if n in {
                "schedule_task",
                "list_scheduled_tasks",
                "pause_scheduled_task",
                "resume_scheduled_task",
                "cancel_scheduled_task",
            }
        }
        return selected or None
    if intent_l in {"subagent", "sub_agent", "agent_manage", "delegate"} or intent_l.startswith("agent_"):
        selected = {n for n in available if n in {"agent_spawn", "agent_send", "agent_list", "agent_kill"}}
        return selected or None
    if intent_l == "file_op":
        selected = {n for n in available if n in {"file_read", "file_write", "apply_patch", "list_directory", "search_files", "read_text_file", "fs_manage", "request_admin_powershell"}}
        return selected or None
    if intent_l in {"app_launch", "gui_op", "vision"}:
        selected = {n for n in available if n in {"App", "Click", "Move", "Scroll", "Shortcut", "Snapshot", "Type", "WaitFor", "brave_open_url"}}
        return selected or None
    if intent_l == "memory_op":
        selected = {n for n in available if n.startswith("memory_")}
        return selected or None
    return None


__all__ = [
    "TokenAuditRecord",
    "analyze_message_tokens",
    "compact_history_budget",
    "estimate_tokens",
    "filter_tool_names_for_intent",
]
