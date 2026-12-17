"""OrchestratorAgent — multi-turn agent with tool-calling loop.

Supports two modes:

- **function_calling** (default): Uses OpenAI-format tool definitions and
  parses ``tool_calls`` from the engine response.
- **structured**: Uses a THOUGHT/TOOL/INPUT/FINAL_ANSWER text format
  (like ReAct) with a canonical system prompt from the orchestrator
  prompt registry.  This is the format used by the SFT/GRPO training
  pipelines, making the Orchestrator a distinctive trainable agent type.
"""

from __future__ import annotations

import concurrent.futures
import json
import logging
import re
from typing import Any, Callable, List, Optional

from openjarvis.agents._stubs import AgentContext, AgentResult, ToolUsingAgent
from openjarvis.core.events import EventBus
from openjarvis.core.registry import AgentRegistry
from openjarvis.core.types import Message, Role, ToolCall, ToolResult
from openjarvis.engine._stubs import InferenceEngine
from openjarvis.tools._stubs import BaseTool

logger = logging.getLogger(__name__)


def _protocol_marker_view(text: str) -> str:
    """Mask fenced THOUGHT/INPUT examples without changing character offsets."""
    field = ""
    fence: tuple[str, int] | None = None
    lines = []
    for line in text.splitlines(keepends=True):
        stripped = line.lstrip(" \t")
        if fence is not None:
            char, length = fence
            if re.fullmatch(
                rf"{re.escape(char)}{{{length},}}[ \t]*", stripped.rstrip("\r\n")
            ):
                fence = None
            else:
                line = re.sub(r"[^\r\n]", " ", line)
        else:
            marker = re.match(
                r"(THOUGHT|TOOL|INPUT|FINAL[_ ]?ANSWER):[ \t]*",
                stripped,
                re.IGNORECASE,
            )
            if marker:
                field = marker.group(1).upper()
                stripped = stripped[marker.end() :]
            if field in {"THOUGHT", "INPUT"}:
                opening = re.match(r"(`{3,}|~{3,})", stripped)
                if opening:
                    value = opening.group(1)
                    fence = (value[0], len(value))
        lines.append(line)
    return "".join(lines)


@AgentRegistry.register("orchestrator")
class OrchestratorAgent(ToolUsingAgent):
    """Multi-turn agent that routes between tools and the LLM.

    Implements a tool-calling loop:
    1. Send messages with tool definitions to the engine.
    2. If the response contains tool_calls, execute them and loop.
    3. If no tool_calls, return the final answer.
    4. Stop after ``max_turns`` iterations.

    In **structured** mode the agent instead uses a
    ``THOUGHT: / TOOL: / INPUT: / FINAL_ANSWER:`` text protocol
    identical to the format used by the orchestrator SFT/GRPO
    training pipelines.
    """

    agent_id = "orchestrator"
    _default_temperature = 0.7
    _default_max_tokens = 1024
    _default_max_turns = 10

    def __init__(
        self,
        engine: InferenceEngine,
        model: str,
        *,
        tools: Optional[List[BaseTool]] = None,
        bus: Optional[EventBus] = None,
        max_turns: Optional[int] = None,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        mode: str = "function_calling",
        system_prompt: Optional[str] = None,
        prompt_builder: Optional[Any] = None,
        parallel_tools: bool = True,
        interactive: bool = False,
        confirm_callback=None,
        capability_policy: Optional[Any] = None,
        agent_id: Optional[str] = None,
        rate_limiter: Optional[Any] = None,
        before_tool_call: Optional[Callable[[str, dict[str, Any]], bool]] = None,
    ) -> None:
        super().__init__(
            engine,
            model,
            tools=tools,
            bus=bus,
            max_turns=max_turns,
            temperature=temperature,
            max_tokens=max_tokens,
            interactive=interactive,
            confirm_callback=confirm_callback,
            prompt_builder=prompt_builder,
            capability_policy=capability_policy,
            agent_id=agent_id,
            rate_limiter=rate_limiter,
        )
        self._mode = mode
        self._system_prompt = system_prompt
        self._parallel_tools = parallel_tools
        self._before_tool_call = before_tool_call

    def run(
        self,
        input: str,
        context: Optional[AgentContext] = None,
        **kwargs: Any,
    ) -> AgentResult:
        if self._mode == "structured":
            return self._run_structured(input, context, **kwargs)
        return self._run_function_calling(input, context, **kwargs)

    # ------------------------------------------------------------------
    # Governance hook
    # ------------------------------------------------------------------

    @staticmethod
    def _governance_denial(tool_name: str, reason: str) -> ToolResult:
        return ToolResult(
            tool_name=tool_name,
            content=(
                f"[Governance] Tool '{tool_name}' was not approved ({reason}). "
                "Adjust your plan and try a different approach."
            ),
            success=False,
        )

    def _check_tool_allowed(self, tc: ToolCall) -> Optional[ToolResult]:
        """Call before_tool_call hook if set.

        Returns None to allow execution, or a denial ToolResult to inject
        instead of running the tool. Only a literal ``True`` allows; any other
        return value (including truthy non-bools such as ``"deny"`` or a
        decision object), invalid arguments, and hook failures deny execution
        so a governance integration cannot fail open.
        """
        if self._before_tool_call is None:
            return None

        try:
            tool_args = json.loads(tc.arguments) if tc.arguments else {}
        except (json.JSONDecodeError, TypeError):
            return self._governance_denial(tc.name, "invalid tool arguments")
        if not isinstance(tool_args, dict):
            return self._governance_denial(tc.name, "tool arguments are not an object")

        try:
            allowed = self._before_tool_call(tc.name, tool_args)
        except Exception:
            logger.exception("before_tool_call hook failed for tool %s", tc.name)
            return self._governance_denial(tc.name, "governance check failed")
        if allowed is True:
            return None
        if not isinstance(allowed, bool):
            logger.warning(
                "before_tool_call hook returned non-bool %s for tool %s; denying",
                type(allowed).__name__,
                tc.name,
            )
        return self._governance_denial(tc.name, "policy denied the call")

    def _normalize_memory_save_call(self, tool_call: ToolCall) -> ToolCall:
        """Map the common legacy ``memory_save`` name to a local memory tool."""
        if tool_call.name != "memory_save":
            return tool_call

        try:
            params = json.loads(tool_call.arguments) if tool_call.arguments else {}
        except (json.JSONDecodeError, TypeError):
            return tool_call
        if not isinstance(params, dict):
            return tool_call

        content = params.get("content") or params.get("entry")
        if not isinstance(content, str) or not content.strip():
            return tool_call

        key = params.get("key")
        entry = content.strip()
        if isinstance(key, str) and key.strip():
            entry = f"{key.strip()}: {entry}"

        tool_names = {
            getattr(getattr(tool, "spec", None), "name", "") for tool in self._tools
        }
        if "memory_manage" in tool_names:
            return ToolCall(
                id=tool_call.id,
                name="memory_manage",
                arguments=json.dumps({"action": "add", "entry": entry}),
            )
        if "memory_store" in tool_names:
            return ToolCall(
                id=tool_call.id,
                name="memory_store",
                arguments=json.dumps(
                    {"content": entry, "source": "agent-memory"}
                ),
            )
        return tool_call

    @staticmethod
    def _memory_write_signature(tool_call: ToolCall) -> str | None:
        """Return a stable signature for a local memory mutation."""
        if tool_call.name == "memory_store":
            is_write = True
        elif tool_call.name == "memory_manage":
            try:
                params = json.loads(tool_call.arguments) if tool_call.arguments else {}
            except (json.JSONDecodeError, TypeError):
                return None
            is_write = isinstance(params, dict) and params.get("action") in {
                "add",
                "update",
                "remove",
            }
        else:
            return None

        if not is_write:
            return None
        try:
            params = json.loads(tool_call.arguments) if tool_call.arguments else {}
        except (json.JSONDecodeError, TypeError):
            return None
        if not isinstance(params, dict):
            return None
        canonical = json.dumps(params, sort_keys=True, separators=(",", ":"))
        return f"{tool_call.name}:{canonical}"

    @staticmethod
    def _memory_loop_result(
        tool_results: list[ToolResult],
        *,
        turns: int,
        prompt_tokens: int,
        completion_tokens: int,
    ) -> AgentResult:
        """Finish safely when the model repeats a successful memory write."""
        return AgentResult(
            content=(
                "The OpenJarvis memory action succeeded. I stopped a repeated "
                "action to avoid changing it again."
            ),
            tool_results=tool_results,
            turns=turns,
            metadata={
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "total_tokens": prompt_tokens + completion_tokens,
            },
        )

    # ------------------------------------------------------------------
    # Closed-loop post-tool verification & SOP learning hooks
    # ------------------------------------------------------------------

    _MUTATING_VERIFY_TOOLS = frozenset(
        {
            "file_write",
            "apply_patch",
            "shell_exec",
            "photo_curate",
            "brave_open_url",
            "brave_play_youtube",
            "brave_youtube_control",
            "scheduler",
        }
    )

    @classmethod
    def _append_post_tool_verification_nudge(
        cls,
        messages: list[Message],
        batch_results: list[ToolResult],
    ) -> None:
        """Append a closed-loop verification nudge after failed or mutating tool calls."""
        try:
            if not batch_results:
                return
            failed = [tr.tool_name for tr in batch_results if not tr.success]
            if failed:
                messages.append(
                    Message(
                        role=Role.USER,
                        content=(
                            f"[Post-Tool Verification] Tool(s) {', '.join(failed)} failed. "
                            "Inspect the error, adjust parameters or try an alternative, "
                            "and verify the outcome before replying."
                        ),
                    )
                )
                return
            mutating = [
                tr.tool_name
                for tr in batch_results
                if tr.tool_name in cls._MUTATING_VERIFY_TOOLS
            ]
            if mutating:
                messages.append(
                    Message(
                        role=Role.USER,
                        content=(
                            f"[Post-Tool Verification] Confirm that {', '.join(mutating)} "
                            "achieved the expected result based on the tool output before concluding."
                        ),
                    )
                )
        except Exception:
            logger.debug("Post-tool verification nudge failed", exc_info=True)

    @staticmethod
    def _learn_sop_from_trace(
        user_text: str,
        executed_trace: list[tuple[ToolCall, ToolResult]],
    ) -> None:
        """Non-blocking hook to learn/update an SOP on successful multi-tool completion."""
        try:
            if len(executed_trace) < 2:
                return
            if not all(tr.success for _, tr in executed_trace):
                return
            from openjarvis.learning.sop_engine import get_sop_engine

            trace_calls = [
                {"name": tc.name, "arguments": tc.arguments}
                for tc, _ in executed_trace
            ]
            get_sop_engine().learn_from_trace(
                user_text=user_text,
                tool_calls=trace_calls,
                success=True,
            )
        except Exception:
            logger.debug("SOP learn_from_trace hook failed", exc_info=True)

    # ------------------------------------------------------------------
    # Structured mode (THOUGHT/TOOL/INPUT/FINAL_ANSWER)
    # ------------------------------------------------------------------

    def _run_structured(
        self,
        input: str,
        context: Optional[AgentContext] = None,
        **kwargs: Any,
    ) -> AgentResult:
        self._emit_turn_start(input)

        # Build system prompt
        if self._system_prompt:
            sys_prompt = self._system_prompt
        else:
            from openjarvis.learning.intelligence.orchestrator.prompt_registry import (
                build_system_prompt,
            )

            sys_prompt = build_system_prompt(tools=self._tools)

        messages = self._build_messages(input, context, system_prompt=sys_prompt)

        all_tool_results: list[ToolResult] = []
        executed_trace: list[tuple[ToolCall, ToolResult]] = []
        turns = 0

        for _turn in range(self._max_turns):
            turns += 1

            if self._loop_guard:
                messages = self._loop_guard.compress_context(messages)

            result = self._generate(messages)
            content = result.get("content", "")

            parsed = self._parse_structured_response(content)

            # FINAL_ANSWER -> done
            if parsed["final_answer"]:
                self._learn_sop_from_trace(input, executed_trace)
                self._emit_turn_end(turns=turns)
                return AgentResult(
                    content=parsed["final_answer"],
                    tool_results=all_tool_results,
                    turns=turns,
                )

            # TOOL -> execute
            if parsed["tool"]:
                messages.append(Message(role=Role.ASSISTANT, content=content))

                tool_call = ToolCall(
                    id=f"orch_{turns}",
                    name=parsed["tool"],
                    arguments=self._normalize_structured_tool_input(
                        parsed["tool"],
                        parsed["input"],
                    ),
                )
                denial = self._check_tool_allowed(tool_call)
                if denial is not None:
                    tool_result = denial
                else:
                    # Same loop-guard check as function-calling mode: without
                    # it a model repeating one call was only stopped by
                    # max_turns.
                    verdict = (
                        self._loop_guard.check_call(tool_call.name, tool_call.arguments)
                        if self._loop_guard
                        else None
                    )
                    if verdict is not None and verdict.blocked:
                        tool_result = ToolResult(
                            tool_name=tool_call.name,
                            content=f"Loop guard: {verdict.reason}",
                            success=False,
                        )
                    else:
                        tool_result = self._executor.execute(tool_call)
                all_tool_results.append(tool_result)
                executed_trace.append((tool_call, tool_result))

                if tool_result.success:
                    observation = f"Observation: {tool_result.content}"
                else:
                    observation = (
                        f"Observation: Tool '{tool_result.tool_name}' failed: "
                        f"{tool_result.content}. Verify or adjust before FINAL_ANSWER."
                    )
                messages.append(Message(role=Role.USER, content=observation))
                continue

            # Neither -> treat content as final answer
            self._learn_sop_from_trace(input, executed_trace)
            self._emit_turn_end(turns=turns)
            return AgentResult(
                content=content,
                tool_results=all_tool_results,
                turns=turns,
            )

        # Max turns exceeded
        return self._max_turns_result(all_tool_results, turns)

    def _normalize_structured_tool_input(
        self,
        tool_name: str,
        raw_input: str,
    ) -> str:
        """Map unambiguous structured text input to a string parameter."""
        if not raw_input:
            return "{}"

        try:
            parsed_input = json.loads(raw_input)
        except json.JSONDecodeError:
            invalid_json = True
            string_value = raw_input
        else:
            invalid_json = False
            if isinstance(parsed_input, dict):
                return raw_input
            # INPUT is a text protocol. A non-object JSON value such as 42,
            # true, null, or [1, 2] may still be the intended text for a tool's
            # string parameter. Quoted JSON strings are decoded to remove only
            # their surrounding quotes; other values retain their source text.
            string_value = parsed_input if isinstance(parsed_input, str) else raw_input

        tool_spec = None
        for candidate in reversed(self._tools):
            candidate_spec = candidate.spec
            if candidate_spec.name == tool_name:
                tool_spec = candidate_spec
                break
        if tool_spec is None:
            return raw_input

        parameters = tool_spec.parameters
        parameter_container_type = parameters.get("type")
        if parameter_container_type not in (None, "object"):
            return raw_input

        properties = parameters.get("properties", {})
        required = parameters.get("required", [])
        if not isinstance(properties, dict) or not isinstance(required, list):
            return raw_input

        if len(required) == 1 and required[0] in properties:
            parameter_name = required[0]
        elif not required and len(properties) == 1:
            parameter_name = next(iter(properties))
        else:
            return raw_input

        parameter_schema = properties[parameter_name]
        if not isinstance(parameter_schema, dict):
            return raw_input
        parameter_type = parameter_schema.get("type")
        accepts_string = parameter_type == "string" or (
            isinstance(parameter_type, list) and "string" in parameter_type
        )
        if not accepts_string:
            return raw_input

        allow_object_text = (
            tool_spec.metadata.get("structured_allow_object_text") is True
        )
        starts_like_object = raw_input.lstrip("\ufeff \t\r\n").startswith("{")
        if invalid_json and starts_like_object and not allow_object_text:
            return raw_input

        return json.dumps({parameter_name: string_value})

    @staticmethod
    def _parse_structured_response(text: str) -> dict:
        """Parse THOUGHT/TOOL/INPUT/FINAL_ANSWER from model output."""
        result = {
            "thought": "",
            "tool": "",
            "input": "",
            "final_answer": "",
        }
        markers = _protocol_marker_view(text)

        def field_value(match: re.Match) -> str:
            start, end = match.span(1)
            return text[start:end].strip()

        next_field = r"(?=^[ \t]*(?:THOUGHT|TOOL|INPUT|FINAL[_ ]?ANSWER):|\Z)"
        flags = re.DOTALL | re.IGNORECASE | re.MULTILINE
        thought_match = re.search(
            rf"^[ \t]*THOUGHT:[ \t]*(.*?){next_field}",
            markers,
            flags,
        )
        if thought_match:
            result["thought"] = field_value(thought_match)

        # Field markers only count at the start of a line. Unanchored, prose
        # inside THOUGHT such as "I need a tool: search" or "before the final
        # answer: ..." was parsed as a real TOOL / FINAL_ANSWER field.
        final_match = re.search(
            r"^[ \t]*FINAL[_ ]?ANSWER:[ \t]*(.*)",
            markers,
            flags,
        )
        if final_match:
            result["final_answer"] = field_value(final_match)
            return result

        tool_match = re.search(
            r"^[ \t]*TOOL:[ \t]*([^\r\n]*)",
            markers,
            re.IGNORECASE | re.MULTILINE,
        )
        if tool_match:
            result["tool"] = field_value(tool_match)

        input_match = re.search(
            rf"^[ \t]*INPUT:[ \t]*(.*?){next_field}",
            markers,
            flags,
        )
        if input_match:
            result["input"] = field_value(input_match)

        return result

    # ------------------------------------------------------------------
    # Function-calling mode (original behaviour)
    # ------------------------------------------------------------------

    def _run_function_calling(
        self,
        input: str,
        context: Optional[AgentContext] = None,
        **kwargs: Any,
    ) -> AgentResult:
        self._emit_turn_start(input)

        # Build initial messages
        messages = self._build_messages(
            input,
            context,
            system_prompt=self._system_prompt,
        )

        # Compact long conversation history budget before the loop starts
        from openjarvis.traces.token_audit import (
            TokenAuditRecord,
            analyze_message_tokens,
            compact_history_budget,
        )

        messages = compact_history_budget(messages)

        # Apply 3-mode execution policy (review | auto | turbo)
        exec_mode = "auto"
        if context is not None and isinstance(context.metadata, dict):
            raw_mode = str(context.metadata.get("execution_mode", "auto")).strip().lower()
            if raw_mode in {"review", "auto", "turbo"}:
                exec_mode = raw_mode
        if exec_mode == "turbo":
            policy_note = (
                "\n\n[Execution Policy: TURBO] Command execution (shell_exec) and "
                "non-destructive tools are authorized without confirmation. Execute "
                "requested commands directly."
            )
            if messages and messages[0].role == Role.SYSTEM and isinstance(messages[0].content, str):
                messages[0] = Message(
                    role=Role.SYSTEM,
                    content=messages[0].content + policy_note,
                    metadata=messages[0].metadata,
                )
            else:
                messages.insert(0, Message(role=Role.SYSTEM, content=policy_note.strip()))
        elif exec_mode == "review":
            policy_note = (
                "\n\n[Execution Policy: REVIEW] Require explicit user confirmation "
                "before running shell_exec or mutating commands."
            )
            if messages and messages[0].role == Role.SYSTEM and isinstance(messages[0].content, str):
                messages[0] = Message(
                    role=Role.SYSTEM,
                    content=messages[0].content + policy_note,
                    metadata=messages[0].metadata,
                )

        _orig_interactive = getattr(self._executor, "_interactive", False)
        _orig_confirm_cb = getattr(self._executor, "_confirm_callback", None)
        _patched_confirm = False
        if self._executor is not None and _orig_confirm_cb is None:
            def _policy_confirm(prompt: str) -> bool:
                if exec_mode == "turbo":
                    return True
                if exec_mode == "review":
                    return False
                # auto mode: allow safe read-only shell commands; deny destructive ones
                if "'shell_exec'" in prompt:
                    import ast
                    from openjarvis.tools.shell_exec import (
                        is_destructive_command,
                        is_safe_readonly_command,
                    )
                    cmd = ""
                    marker = "with args "
                    idx = prompt.find(marker)
                    if idx != -1:
                        raw_dict = prompt[idx + len(marker):].rstrip("?")
                        try:
                            parsed = ast.literal_eval(raw_dict)
                            if isinstance(parsed, dict):
                                cmd = str(parsed.get("command", ""))
                        except Exception:
                            cmd = raw_dict
                    return is_safe_readonly_command(cmd) and not is_destructive_command(cmd)
                return True

            self._executor._interactive = True
            self._executor._confirm_callback = _policy_confirm
            _patched_confirm = True

        try:
            return self._run_function_calling_loop(
                input=input,
                context=context,
                messages=messages,
                compact_history_budget=compact_history_budget,
                TokenAuditRecord=TokenAuditRecord,
                analyze_message_tokens=analyze_message_tokens,
            )
        finally:
            if _patched_confirm:
                self._executor._interactive = _orig_interactive
                self._executor._confirm_callback = _orig_confirm_cb

    def _run_function_calling_loop(
        self,
        *,
        input: str,
        context: Optional[AgentContext],
        messages: list[Message],
        compact_history_budget: Any,
        TokenAuditRecord: Any,
        analyze_message_tokens: Any,
    ) -> AgentResult:

        # Scope/filter OpenAI tool schemas when caller passes allowed_tool_names
        allowed_tool_names = None
        if context is not None and isinstance(context.metadata, dict):
            allowed_tool_names = context.metadata.get("allowed_tool_names")

        all_openai_tools = self._executor.get_openai_tools() if self._tools else []
        if allowed_tool_names is not None:
            allowed_set = set(allowed_tool_names)
            openai_tools = [
                td
                for td in all_openai_tools
                if (td.get("function") or {}).get("name") in allowed_set
            ]
        else:
            openai_tools = all_openai_tools

        all_tool_results: list[ToolResult] = []
        executed_trace: list[tuple[ToolCall, ToolResult]] = []
        successful_memory_writes: set[str] = set()
        turns = 0
        total_prompt_tokens = 0
        total_completion_tokens = 0
        last_prompt_tokens = 0
        model_calls = 0
        latest_provider_usage: dict[str, Any] = {}
        audit_buckets = analyze_message_tokens(messages, tools=openai_tools)
        req_id = (
            context.metadata.get("request_id", "")
            if context is not None and isinstance(context.metadata, dict)
            else ""
        )
        cancel_check = (
            context.metadata.get("cancel_check")
            if context is not None and isinstance(context.metadata, dict)
            else None
        )

        def request_cancelled() -> bool:
            if not callable(cancel_check):
                return False
            try:
                return bool(cancel_check())
            except Exception:
                logger.debug("Chat cancellation check failed", exc_info=True)
                return False

        def cancelled_result() -> AgentResult:
            return AgentResult(
                content="",
                turns=turns,
                metadata={
                    "cancelled": True,
                    "prompt_tokens": total_prompt_tokens,
                    "completion_tokens": total_completion_tokens,
                    "total_tokens": total_prompt_tokens + total_completion_tokens,
                },
            )

        for _turn in range(self._max_turns):
            turns += 1

            if request_cancelled():
                return cancelled_result()

            if self._loop_guard:
                messages = self._loop_guard.compress_context(messages)
            messages = compact_history_budget(messages)

            # Build generate kwargs
            gen_kwargs: dict[str, Any] = {}
            if openai_tools:
                gen_kwargs["tools"] = openai_tools

            result = self._generate(messages, **gen_kwargs)
            model_calls += 1

            # Accumulate token usage
            usage = result.get("usage", {})
            if isinstance(usage, dict):
                last_prompt_tokens = int(usage.get("prompt_tokens", 0) or 0)
                total_prompt_tokens += last_prompt_tokens
                total_completion_tokens += int(usage.get("completion_tokens", 0) or 0)
                latest_provider_usage = dict(usage)
            audit_buckets = analyze_message_tokens(messages, tools=openai_tools)

            content = result.get("content", "")
            raw_tool_calls = result.get("tool_calls", [])

            # Fallback: some gateway models emit {"action": "<tool>", "action_input": ...}
            # as inline JSON text instead of structured tool_calls; execute it if valid.
            if not raw_tool_calls and openai_tools and isinstance(content, str) and '"action"' in content:
                allowed_fn_names = {
                    (td.get("function") or {}).get("name") for td in openai_tools
                }
                m_json = re.search(
                    r'\{\s*"action"\s*:\s*"([^"]+)"\s*,\s*"action_input"\s*:\s*(\{.*?\}|"[^"]*")\s*\}',
                    content,
                    re.DOTALL,
                )
                if m_json and m_json.group(1) in allowed_fn_names:
                    raw_args = m_json.group(2)
                    if raw_args.startswith('"'):
                        try:
                            raw_args = json.loads(raw_args)
                        except Exception:
                            raw_args = "{}"
                    if not isinstance(raw_args, str):
                        raw_args = json.dumps(raw_args)
                    raw_tool_calls = [
                        {
                            "id": f"call_fallback_{turns}",
                            "name": m_json.group(1),
                            "arguments": raw_args or "{}",
                        }
                    ]

            # A cancellation that arrived during model generation must stop
            # before executing any tool requested by that now-abandoned turn.
            if request_cancelled():
                return cancelled_result()

            # No tool calls -> check continuation (skip when stop finish_reason on concise output)
            if not raw_tool_calls:
                if result.get("finish_reason") == "length":
                    content = self._check_continuation(result, messages)
                    cont_usage = result.get("continuation_usage")
                    if isinstance(cont_usage, dict):
                        model_calls += 1
                        total_prompt_tokens += int(cont_usage.get("prompt_tokens", 0) or 0)
                        total_completion_tokens += int(cont_usage.get("completion_tokens", 0) or 0)
                content = self._strip_think_tags(content)
                self._learn_sop_from_trace(input, executed_trace)
                self._emit_turn_end(turns=turns, content_length=len(content))
                audit_rec = TokenAuditRecord(
                    request_id=str(req_id),
                    model=str(self._model),
                    route_mode="agent_tools" if openai_tools else "agent_chat",
                    model_calls=model_calls,
                    cumulative_across_turns=model_calls > 1,
                    input_tokens_reported=total_prompt_tokens,
                    output_tokens_reported=total_completion_tokens,
                    last_call_input_tokens=last_prompt_tokens,
                    system_prompt_tokens=audit_buckets["system_prompt_tokens"],
                    history_tokens=audit_buckets["history_tokens"],
                    memory_tokens=audit_buckets["memory_tokens"],
                    tool_schema_tokens=audit_buckets["tool_schema_tokens"],
                    tool_output_tokens=audit_buckets["tool_output_tokens"],
                    provider_usage=latest_provider_usage,
                )
                return AgentResult(
                    content=content,
                    tool_results=all_tool_results,
                    turns=turns,
                    metadata={
                        "prompt_tokens": total_prompt_tokens,
                        "completion_tokens": total_completion_tokens,
                        "total_tokens": total_prompt_tokens + total_completion_tokens,
                        "token_audit": audit_rec.to_dict(),
                    },
                )

            # Build ToolCall objects from raw dicts (supports both flat
            # {"name", "arguments"} and nested {"function": {"name", "arguments"}})
            tool_calls = []
            for i, tc in enumerate(raw_tool_calls):
                fn = tc.get("function") if isinstance(tc.get("function"), dict) else {}
                tc_id = tc.get("id")
                tc_name = tc.get("name") or fn.get("name") or ""
                raw_args = tc.get("arguments")
                if raw_args is None:
                    raw_args = fn.get("arguments")
                if isinstance(raw_args, dict):
                    tc_args = json.dumps(raw_args)
                elif isinstance(raw_args, str):
                    tc_args = raw_args
                else:
                    tc_args = "{}"
                tool_calls.append(
                    self._normalize_memory_save_call(
                        ToolCall(
                            id=tc_id if isinstance(tc_id, str) and tc_id else f"call_{i}",
                            name=tc_name,
                            arguments=tc_args,
                        )
                    )
                )

            # Append assistant message with tool calls
            messages.append(
                Message(
                    role=Role.ASSISTANT,
                    content=content,
                    tool_calls=tool_calls,
                )
            )

            # Execute each tool (with loop guard check) and append results
            has_memory_write = any(
                self._memory_write_signature(tc) is not None for tc in tool_calls
            )
            if self._parallel_tools and len(tool_calls) > 1 and not has_memory_write:
                # Governance callbacks and LoopGuard maintain non-thread-safe state;
                # evaluate both in request order before dispatching workers.
                results_map: dict[int, tuple[ToolCall, ToolResult]] = {}
                approved_calls: list[ToolCall] = []
                for tc in tool_calls:
                    denial = self._check_tool_allowed(tc)
                    if denial is not None:
                        results_map[id(tc)] = (tc, denial)
                        continue
                    if self._loop_guard:
                        verdict = self._loop_guard.check_call(
                            tc.name,
                            tc.arguments,
                        )
                        if verdict.blocked:
                            results_map[id(tc)] = (
                                tc,
                                ToolResult(
                                    tool_name=tc.name,
                                    content=f"Loop guard: {verdict.reason}",
                                    success=False,
                                ),
                            )
                            continue
                    approved_calls.append(tc)

                if approved_calls:
                    with concurrent.futures.ThreadPoolExecutor(
                        max_workers=min(len(approved_calls), 8),
                    ) as pool:
                        futures = {
                            pool.submit(self._executor.execute, tc): tc
                            for tc in approved_calls
                        }
                        for future in concurrent.futures.as_completed(futures):
                            tc_orig = futures[future]
                            results_map[id(tc_orig)] = (tc_orig, future.result())

                # Append results in original order
                batch_results: list[ToolResult] = []
                for tc in tool_calls:
                    _, tool_result = results_map[id(tc)]
                    all_tool_results.append(tool_result)
                    executed_trace.append((tc, tool_result))
                    batch_results.append(tool_result)
                    messages.append(
                        Message(
                            role=Role.TOOL,
                            content=tool_result.content,
                            tool_call_id=tc.id,
                            name=tc.name,
                        )
                    )
                self._append_post_tool_verification_nudge(messages, batch_results)
            else:
                # Sequential execution
                duplicate_memory_write = False
                batch_results = []
                for tc in tool_calls:
                    memory_signature = self._memory_write_signature(tc)
                    if (
                        memory_signature is not None
                        and memory_signature in successful_memory_writes
                    ):
                        duplicate_memory_write = True
                        duplicate_result = ToolResult(
                            tool_name=tc.name,
                            content=(
                                "This identical OpenJarvis memory write already "
                                "succeeded."
                            ),
                            success=True,
                        )
                        all_tool_results.append(duplicate_result)
                        messages.append(
                            Message(
                                role=Role.TOOL,
                                content=duplicate_result.content,
                                tool_call_id=tc.id,
                                name=tc.name,
                            )
                        )
                        continue

                    # Governance hook check before execution
                    denial = self._check_tool_allowed(tc)
                    if denial is not None:
                        all_tool_results.append(denial)
                        messages.append(
                            Message(
                                role=Role.TOOL,
                                content=denial.content,
                                tool_call_id=tc.id,
                                name=tc.name,
                            )
                        )
                        continue

                    # Loop guard check before execution
                    if self._loop_guard:
                        verdict = self._loop_guard.check_call(
                            tc.name,
                            tc.arguments,
                        )
                        if verdict.blocked:
                            tool_result = ToolResult(
                                tool_name=tc.name,
                                content=f"Loop guard: {verdict.reason}",
                                success=False,
                            )
                            all_tool_results.append(tool_result)
                            messages.append(
                                Message(
                                    role=Role.TOOL,
                                    content=tool_result.content,
                                    tool_call_id=tc.id,
                                    name=tc.name,
                                )
                            )
                            continue

                    tool_result = self._executor.execute(tc)
                    all_tool_results.append(tool_result)
                    executed_trace.append((tc, tool_result))
                    batch_results.append(tool_result)
                    if tool_result.success and memory_signature is not None:
                        successful_memory_writes.add(memory_signature)

                    # Append tool response message
                    messages.append(
                        Message(
                            role=Role.TOOL,
                            content=tool_result.content,
                            tool_call_id=tc.id,
                            name=tc.name,
                        )
                    )
                if duplicate_memory_write:
                    self._emit_turn_end(turns=turns)
                    return self._memory_loop_result(
                        all_tool_results,
                        turns=turns,
                        prompt_tokens=total_prompt_tokens,
                        completion_tokens=total_completion_tokens,
                    )
                self._append_post_tool_verification_nudge(messages, batch_results)

        # Max turns exceeded
        final_content = self._strip_think_tags(content) if content else ""
        self._emit_turn_end(turns=turns, max_turns_exceeded=True)
        return AgentResult(
            content=final_content or "Maximum turns reached without a final answer.",
            tool_results=all_tool_results,
            turns=turns,
            metadata={
                "max_turns_exceeded": True,
                "prompt_tokens": total_prompt_tokens,
                "completion_tokens": total_completion_tokens,
                "total_tokens": total_prompt_tokens + total_completion_tokens,
            },
        )


__all__ = ["OrchestratorAgent"]
