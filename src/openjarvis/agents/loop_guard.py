"""Agent loop guard — detect and prevent degenerate tool-calling loops."""

from __future__ import annotations

import hashlib
import threading
from collections import deque
from dataclasses import dataclass, field
from typing import Optional

from openjarvis.core.events import EventBus, EventType


@dataclass(slots=True)
class LoopGuardConfig:
    """Configuration for the loop guard."""

    enabled: bool = True
    max_identical_calls: int = 3  # SHA-256 of (tool_name, arguments)
    ping_pong_window: int = 6  # detect A-B-A-B cycling
    poll_tool_budget: int = 20  # max calls to same UI/browser/polling tool per run
    max_context_messages: int = 100  # context overflow threshold
    warn_before_block: bool = True  # warn on first cycle, block on second


@dataclass(slots=True)
class LoopVerdict:
    """Result of a loop guard check."""

    blocked: bool = False
    reason: str = ""
    warned: bool = False
    _warn_key: str = field(default="", repr=False, compare=False)


class LoopGuard:
    """Detect and prevent degenerate agent loops.

    Features:
    1. Hash tracking: SHA-256 of (tool_name, args) blocks after max_identical_calls
    2. Ping-pong detection: Sliding window detects A-B-A-B or A-B-C-A-B-C patterns
    3. Poll-tool awareness: Tools with spec.metadata["polling"] = True
       get relaxed budget
    4. Context overflow recovery: 4-stage compression of message history
    """

    def __init__(self, config: LoopGuardConfig, *, bus: Optional[EventBus] = None):
        self._config = config
        self._bus = bus
        self._lock = threading.RLock()
        # Track call hashes and their counts
        self._call_counts: dict[str, int] = {}
        # Track tool name sequence for pattern detection
        self._tool_sequence: deque[str] = deque(maxlen=config.ping_pong_window * 2)
        # Track per-tool call counts (for polling budget)
        self._per_tool_counts: dict[str, int] = {}
        # Track cycle keys that have already been warned (for warn-before-block)
        self._warned_cycles: set[str] = set()

        try:
            from openjarvis._rust_bridge import get_rust_module

            _rust = get_rust_module()
            self._rust_impl = _rust.LoopGuard(
                max_identical=config.max_identical_calls,
                max_ping_pong=(
                    config.ping_pong_window // 2 if config.ping_pong_window > 1 else 2
                ),
                poll_budget=config.poll_tool_budget,
            )
        except Exception:
            self._rust_impl = None

    def check_call(self, tool_name: str, arguments: str) -> LoopVerdict:
        """Check whether a tool call should proceed or be blocked."""
        with self._lock:
            if self._rust_impl is not None:
                rust_result = self._rust_impl.check(tool_name, arguments)
                # Support both raw Rust return (str | None) and LoopVerdict
                if isinstance(rust_result, LoopVerdict):
                    verdict = rust_result
                elif rust_result is not None:
                    self._emit_triggered("rust_guard", tool_name)
                    verdict = LoopVerdict(blocked=True, reason=rust_result)
                    verdict._warn_key = f"tool:{tool_name}"
                else:
                    verdict = LoopVerdict()
            else:
                verdict = self._python_check(tool_name, arguments)

            # Wrap with warn-before-block logic
            if verdict.blocked and self._config.warn_before_block:
                cycle_key = verdict._warn_key or verdict.reason
                if cycle_key not in self._warned_cycles:
                    self._warned_cycles.add(cycle_key)
                    return LoopVerdict(blocked=False, warned=True, reason=verdict.reason)
            return verdict

    def _python_check(self, tool_name: str, arguments: str) -> LoopVerdict:
        """Pure-Python fallback when Rust backend is not available."""
        # 1. Hash tracking — identical calls
        call_hash = hashlib.sha256(f"{tool_name}:{arguments}".encode()).hexdigest()[:16]
        self._call_counts[call_hash] = self._call_counts.get(call_hash, 0) + 1
        if self._call_counts[call_hash] > self._config.max_identical_calls:
            self._emit_triggered("identical_call", tool_name)
            verdict = LoopVerdict(
                blocked=True,
                reason=(
                    f"Identical call to '{tool_name}' repeated "
                    f"{self._call_counts[call_hash]} times "
                    f"(max {self._config.max_identical_calls})."
                ),
            )
            verdict._warn_key = f"identical:{call_hash}"
            return verdict

        # 2. Per-tool budget (polling tools)
        self._per_tool_counts[tool_name] = self._per_tool_counts.get(tool_name, 0) + 1
        if self._per_tool_counts[tool_name] > self._config.poll_tool_budget:
            self._emit_triggered("poll_budget", tool_name)
            verdict = LoopVerdict(
                blocked=True,
                reason=(
                    f"Tool '{tool_name}' exceeded poll budget "
                    f"({self._config.poll_tool_budget})."
                ),
            )
            verdict._warn_key = f"poll:{tool_name}"
            return verdict

        # 3. Ping-pong detection
        self._tool_sequence.append(tool_name)
        if len(self._tool_sequence) >= self._config.ping_pong_window:
            if self._detect_ping_pong():
                self._emit_triggered("ping_pong", tool_name)
                verdict = LoopVerdict(
                    blocked=True,
                    reason="Repetitive tool-calling pattern detected (ping-pong).",
                )
                verdict._warn_key = "ping_pong"
                return verdict

        return LoopVerdict()

    def check_response(self, content: str) -> LoopVerdict:
        """Check whether an agent response indicates a loop. Reserved for future use."""
        return LoopVerdict()

    @staticmethod
    def _is_system(msg: object) -> bool:
        """Check if a message has role == system."""
        return getattr(msg, "role", None) == "system"

    @staticmethod
    def _is_tool(msg: object) -> bool:
        """Check if a message has role == tool."""
        return getattr(msg, "role", None) == "tool"

    def compress_context(self, messages: list) -> list:
        """Apply stale large-output compaction + 4-stage overflow recovery.

        Stages:
        0. Compact oversized stale tool outputs (>3000 chars outside the last 4 messages)
        1. Summarize old tool results (replace content with "[Tool result truncated]")
        2. Sliding window — keep only recent messages
        3. Drop tool call/result pairs from the middle
        4. Truncate to system + last 2 exchanges
        """
        stale_cutoff = max(0, len(messages) - 4)
        working = messages
        compacted_any = False
        for i, msg in enumerate(messages):
            if i < stale_cutoff and self._is_tool(msg):
                content = getattr(msg, "content", "") or ""
                if isinstance(content, str) and len(content) > 3000:
                    if not compacted_any:
                        working = list(messages)
                        compacted_any = True
                    from openjarvis.core.types import Message, Role

                    head = content[:250].rstrip()
                    working[i] = Message(
                        role=Role.TOOL,
                        content=f"{head}\n[...compacted earlier {len(content)}-char tool output...]",
                        tool_call_id=getattr(msg, "tool_call_id", None),
                        name=getattr(msg, "name", None),
                    )
        messages = working

        if len(messages) <= self._config.max_context_messages:
            return messages

        # Stage 1: Truncate old tool result messages
        threshold = len(messages) // 2
        compressed = []
        for i, msg in enumerate(messages):
            if i < threshold and self._is_tool(msg):
                from openjarvis.core.types import Message, Role

                compressed.append(
                    Message(
                        role=Role.TOOL,
                        content="[Tool result truncated]",
                        tool_call_id=getattr(
                            msg,
                            "tool_call_id",
                            None,
                        ),
                        name=getattr(msg, "name", None),
                    )
                )
            else:
                compressed.append(msg)

        if len(compressed) <= self._config.max_context_messages:
            return compressed

        # Stage 2: Sliding window — keep system + recent
        system_msgs = [m for m in compressed if self._is_system(m)]
        non_system = [m for m in compressed if not self._is_system(m)]
        window_size = max(0, self._config.max_context_messages - len(system_msgs))
        non_system = non_system[-window_size:] if window_size > 0 else []
        # Strip orphaned leading TOOL messages only if non-tool messages remain.
        if any(not self._is_tool(m) for m in non_system):
            while non_system and self._is_tool(non_system[0]):
                non_system.pop(0)
        compressed = system_msgs + non_system

        if len(compressed) <= self._config.max_context_messages:
            return compressed

        # Stage 3: Drop tool call/result pairs from middle
        keep_start = max(
            len(system_msgs),
            len(compressed) // 10,
        )
        keep_end = max(0, min(len(compressed) // 2, self._config.max_context_messages - keep_start))
        tail_slice = compressed[-keep_end:] if keep_end > 0 else []
        if any(not self._is_tool(m) for m in tail_slice):
            while tail_slice and self._is_tool(tail_slice[0]):
                tail_slice.pop(0)
        compressed = compressed[:keep_start] + tail_slice

        if len(compressed) <= self._config.max_context_messages:
            return compressed

        # Stage 4: Extreme — system + last exchanges
        sys_final = [m for m in compressed if self._is_system(m)]
        tail_budget = max(0, min(4, self._config.max_context_messages - len(sys_final)))
        non_sys_tail = [m for m in compressed if not self._is_system(m)]
        tail = non_sys_tail[-tail_budget:] if tail_budget > 0 else []
        if any(not self._is_tool(m) for m in tail):
            while tail and self._is_tool(tail[0]):
                tail.pop(0)
        return (sys_final + tail)[: self._config.max_context_messages]

    def reset(self) -> None:
        """Reset all tracking state — always via Rust backend."""
        with self._lock:
            self._call_counts.clear()
            self._tool_sequence.clear()
            self._per_tool_counts.clear()
            self._warned_cycles.clear()
            if self._rust_impl is not None:
                self._rust_impl.reset()

    def _detect_ping_pong(self) -> bool:
        """Detect repeating patterns in tool call sequence."""
        seq = list(self._tool_sequence)
        n = len(seq)
        # Check for period-2 pattern (A-B-A-B)
        for period in (2, 3):
            if n >= period * 2:
                tail = seq[-period * 2 :]
                pattern = tail[:period]
                if all(tail[i] == pattern[i % period] for i in range(len(tail))):
                    return True
        return False

    def _emit_triggered(self, reason_type: str, tool_name: str) -> None:
        """Publish a LOOP_GUARD_TRIGGERED event."""
        if self._bus:
            self._bus.publish(
                EventType.LOOP_GUARD_TRIGGERED,
                {"reason_type": reason_type, "tool": tool_name},
            )


__all__ = ["LoopGuard", "LoopGuardConfig", "LoopVerdict"]
