"""Multi-engine wrapper — routes requests to the right backend by model name."""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import AsyncIterator, Sequence
from typing import Any, Dict, List

from openjarvis.core.types import Message
from openjarvis.engine._base import InferenceEngine
from openjarvis.engine._stubs import StreamChunk

logger = logging.getLogger(__name__)


class MultiEngine(InferenceEngine):
    """Wraps multiple engines and routes by model name.

    Models from each engine are discovered via ``list_models()``.
    When ``generate()`` or ``stream()`` is called, the model name
    is looked up to find which engine owns it.
    """

    engine_id = "multi"
    _REFRESH_COOLDOWN_SECONDS = 5.0

    def __init__(self, engines: list[tuple[str, InferenceEngine]]) -> None:
        self._engines = engines
        self._lock = threading.RLock()
        self._model_map: Dict[str, InferenceEngine] = {}
        self._model_key_map: Dict[str, str] = {}
        self._last_refresh_at: float = 0.0
        self._refresh_map()

    def _refresh_map(self) -> None:
        with self._lock:
            model_map: Dict[str, InferenceEngine] = {}
            key_map: Dict[str, str] = {}
            for key, engine in self._engines:
                try:
                    model_ids = engine.list_models()
                except Exception as exc:
                    logger.debug("Failed to list models for %s: %s", key, exc)
                    model_ids = []
                if not model_ids:
                    # A transient discovery outage (including engines that return [] on timeout)
                    # must not erase known ownership and let requests 404 or switch to cloud.
                    model_ids = [
                        model
                        for model, owner in self._model_map.items()
                        if owner is engine and self._model_key_map.get(model) == key
                    ]
                for model_id in model_ids:
                    model_map[model_id] = engine
                    key_map[model_id] = key
            self._model_map = model_map
            self._model_key_map = key_map
            self._last_refresh_at = time.monotonic()

    _CLOUD_PREFIXES = (
        "gpt-",
        "o1-",
        "o3-",
        "o4-",
        "chatgpt-",
        "claude-",
        "gemini-",
        "openrouter/",
        "atlascloud/",
        "minimax",
        "deepseek",
        "codex/",
    )

    def _cloud_engine_if_configured(self, model: str) -> InferenceEngine | None:
        if any(model.startswith(p) for p in self._CLOUD_PREFIXES):
            for key, eng in self._engines:
                if key == "cloud":
                    return eng
        return None

    def _engine_for(self, model: str) -> InferenceEngine:
        """Find the engine that owns a model, refreshing the map once if needed."""
        with self._lock:
            engine = self._model_map.get(model)
        if engine is not None:
            return engine
        # Fast-path known cloud prefixes before polling local backends on every turn.
        cloud_eng = self._cloud_engine_if_configured(model)
        if cloud_eng is not None:
            logger.info("Routing cloud model %r to cloud engine", model)
            return cloud_eng
        # Refresh and retry (a new model may have been pulled), subject to cooldown.
        if (time.monotonic() - self._last_refresh_at) >= self._REFRESH_COOLDOWN_SECONDS:
            self._refresh_map()
            with self._lock:
                engine = self._model_map.get(model)
            if engine is not None:
                return engine
        # Non-cloud models: do NOT silently fall back to cloud. A transient
        # vLLM outage during a long agentic run would otherwise route every
        # call to cloud, producing confusing "invalid model ID" errors
        # across all tasks.
        with self._lock:
            known = ", ".join(sorted(self._model_map.keys())) or "<none>"
        raise ValueError(
            f"Model {model!r} not found in any engine "
            f"(known: {known}). "
            f"Check that the expected backend (e.g. vLLM server) is reachable."
        )

    def generate(
        self,
        messages: Sequence[Message],
        *,
        model: str,
        temperature: float = 0.7,
        max_tokens: int = 1024,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        return self._engine_for(model).generate(
            messages,
            model=model,
            temperature=temperature,
            max_tokens=max_tokens,
            **kwargs,
        )

    async def stream(
        self,
        messages: Sequence[Message],
        *,
        model: str,
        temperature: float = 0.7,
        max_tokens: int = 1024,
        **kwargs: Any,
    ) -> AsyncIterator[str]:
        async for token in self._engine_for(model).stream(
            messages,
            model=model,
            temperature=temperature,
            max_tokens=max_tokens,
            **kwargs,
        ):
            yield token

    async def stream_full(
        self,
        messages: Sequence[Message],
        *,
        model: str,
        **kwargs: Any,
    ) -> AsyncIterator["StreamChunk"]:
        """Delegate stream_full() to the engine that owns the model."""
        engine = self._engine_for(model)
        async for chunk in engine.stream_full(messages, model=model, **kwargs):
            yield chunk

    def list_models(self) -> List[str]:
        with self._lock:
            if self._model_map and (time.monotonic() - self._last_refresh_at) < 30.0:
                return list(self._model_map.keys())
        self._refresh_map()
        with self._lock:
            return list(self._model_map.keys())

    def engine_key_for(self, model: str) -> str | None:
        """Return the registry key of the engine advertising *model*."""
        with self._lock:
            key = self._model_key_map.get(model)
        if key is not None:
            return key
        if any(model.startswith(p) for p in self._CLOUD_PREFIXES):
            for eng_key, _ in self._engines:
                if eng_key == "cloud":
                    return "cloud"
        if (time.monotonic() - self._last_refresh_at) >= self._REFRESH_COOLDOWN_SECONDS:
            self._refresh_map()
        with self._lock:
            return self._model_key_map.get(model)

    def publishes_events_for(self, model: str) -> bool:
        """Whether the routed engine for *model* already emits inference events."""
        try:
            return bool(getattr(self._engine_for(model), "_publishes_events", False))
        except Exception:
            return False

    def health(self) -> bool:
        if not self._engines:
            return False
        from concurrent.futures import ThreadPoolExecutor, as_completed

        def _check(eng: InferenceEngine) -> bool:
            try:
                return bool(eng.health())
            except Exception:
                return False

        with ThreadPoolExecutor(max_workers=len(self._engines)) as pool:
            futures = [pool.submit(_check, engine) for _key, engine in self._engines]
            for fut in as_completed(futures):
                if fut.result():
                    return True
        return False

    def close(self) -> None:
        for _key, engine in self._engines:
            engine.close()


__all__ = ["MultiEngine"]
