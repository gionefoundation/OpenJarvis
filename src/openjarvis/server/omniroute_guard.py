"""OmniRoute resilience, concurrency, circuit breaker, and cancellation guard.

Protects Stewpid and shared upstream OmniRoute gateways from:
- unlimited concurrent bursts across multiple devices (bounded semaphore + fair queue)
- repeatedly hitting tripped/failing primary models (circuit breaker + fallback chain)
- hung 600s upstream sockets (bounded timeouts + active request cancellation)
"""

from __future__ import annotations

import threading
import time
import uuid
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Deque, Dict, List, Optional

# Ordered healthy fallback chains grounded in OmniRoute live provider audit:
# github/* is 429-blocked, kiro has token refresh failures, agy/claude-sonnet-4-6 fails slow.
CURATED_ROUTING_MODES: Dict[str, List[str]] = {
    "auto": ["fast-completion", "codex/gpt-5.6-terra-high", "agy/gemini-3.7-flash-low"],
    "fast": ["fast-completion", "ddgw/mistral-small-2603", "agy/gemini-3.7-flash-low"],
    "coding": ["codex/gpt-5.6-terra-high", "fast-completion", "agy/gemini-3.7-flash-low"],
    "reasoning": ["codex/gpt-5.6-terra-high", "complex-reasoning", "fast-completion"],
    "vision": ["vision-free", "gemini/gemini-3-flash-preview", "agy/gemini-3.7-flash-medium"],
}

DEFAULT_MAX_CONCURRENT = 4
DEFAULT_MAX_QUEUE = 24
CIRCUIT_FAIL_THRESHOLD = 2
CIRCUIT_OPEN_SECONDS = 60.0


@dataclass
class _CircuitState:
    failures: int = 0
    open_until: float = 0.0
    last_error: str = ""
    successes: int = 0
    avg_latency_ms: float = 0.0


class OmniRouteGuard:
    """Thread-safe coordinator for bounded OmniRoute concurrency, circuit breaking, and cancel."""

    def __init__(
        self,
        *,
        max_concurrent: int = DEFAULT_MAX_CONCURRENT,
        max_queue: int = DEFAULT_MAX_QUEUE,
    ) -> None:
        self._max_concurrent = max(1, max_concurrent)
        self._max_queue = max(1, max_queue)
        self._sem = threading.BoundedSemaphore(self._max_concurrent)
        self._lock = threading.Lock()
        self._waiting_devices: Deque[str] = deque()
        self._active_requests: Dict[str, Dict[str, Any]] = {}
        self._cancelled_ids: set[str] = set()
        self._circuits: Dict[str, _CircuitState] = {}
        self._devices: Dict[str, Dict[str, Any]] = {
            "local": {
                "id": "local",
                "name": "Local Host",
                "ip": "127.0.0.1",
                "last_seen": time.time(),
                "requests": 0,
                "active": 0,
                "last_model": "",
            }
        }

    def register_device(
        self,
        device_id: str,
        *,
        name: Optional[str] = None,
        ip: Optional[str] = None,
    ) -> Dict[str, Any]:
        did = (device_id or "local").strip() or "local"
        now = time.time()
        with self._lock:
            dev = self._devices.setdefault(
                did,
                {
                    "id": did,
                    "name": name or did,
                    "ip": ip or "",
                    "last_seen": now,
                    "requests": 0,
                    "active": 0,
                    "last_model": "",
                },
            )
            if name:
                dev["name"] = name
            if ip:
                dev["ip"] = ip
            dev["last_seen"] = now
            return dict(dev)

    def register_request(self, request_id: Optional[str] = None, *, device_id: str = "local", model: str = "") -> str:
        rid = request_id or f"req-{uuid.uuid4().hex[:10]}"
        did = (device_id or "local").strip() or "local"
        now = time.time()
        with self._lock:
            self._active_requests[rid] = {
                "device_id": did,
                "model": model,
                "started_at": now,
            }
            dev = self._devices.setdefault(
                did,
                {
                    "id": did,
                    "name": did,
                    "ip": "",
                    "last_seen": now,
                    "requests": 0,
                    "active": 0,
                    "last_model": "",
                },
            )
            dev["last_seen"] = now
            dev["requests"] = int(dev.get("requests", 0)) + 1
            dev["active"] = int(dev.get("active", 0)) + 1
            if model:
                dev["last_model"] = model
        return rid

    def cancel_request(self, request_id: str) -> bool:
        with self._lock:
            self._cancelled_ids.add(request_id)
            return request_id in self._active_requests

    def is_cancelled(self, request_id: str) -> bool:
        with self._lock:
            return request_id in self._cancelled_ids

    def finish_request(self, request_id: str) -> None:
        with self._lock:
            info = self._active_requests.pop(request_id, None)
            self._cancelled_ids.discard(request_id)
            if info:
                did = info.get("device_id", "local")
                dev = self._devices.get(did)
                if dev is not None:
                    dev["active"] = max(0, int(dev.get("active", 0)) - 1)
                    dev["last_seen"] = time.time()

    def acquire_slot(self, *, device_id: str = "local", timeout: float = 15.0) -> bool:
        with self._lock:
            if len(self._waiting_devices) >= self._max_queue:
                return False
            self._waiting_devices.append(device_id)
        acquired = False
        try:
            acquired = self._sem.acquire(timeout=timeout)
            return acquired
        finally:
            with self._lock:
                try:
                    self._waiting_devices.remove(device_id)
                except ValueError:
                    pass

    def release_slot(self) -> None:
        try:
            self._sem.release()
        except ValueError:
            pass

    def is_circuit_open(self, model: str) -> bool:
        now = time.monotonic()
        with self._lock:
            st = self._circuits.get(model)
            if st is None:
                return False
            if st.open_until > now:
                return True
            if st.open_until > 0:
                # Half-open recovery
                st.open_until = 0.0
                st.failures = max(0, st.failures - 1)
            return False

    def record_success(self, model: str, latency_ms: float) -> None:
        with self._lock:
            st = self._circuits.setdefault(model, _CircuitState())
            st.failures = 0
            st.open_until = 0.0
            st.successes += 1
            st.avg_latency_ms = (
                latency_ms if st.avg_latency_ms == 0.0 else (0.7 * st.avg_latency_ms + 0.3 * latency_ms)
            )

    def record_failure(self, model: str, error: str) -> None:
        now = time.monotonic()
        with self._lock:
            st = self._circuits.setdefault(model, _CircuitState())
            st.failures += 1
            st.last_error = error[:200]
            if st.failures >= CIRCUIT_FAIL_THRESHOLD:
                st.open_until = now + CIRCUIT_OPEN_SECONDS

    def select_candidate_chain(self, mode_or_model: str, *, has_images: bool = False) -> List[str]:
        """Return ordered non-tripped candidate models for a routing mode or explicit model."""
        if has_images:
            base_chain = list(CURATED_ROUTING_MODES["vision"])
        else:
            key = (mode_or_model or "auto").strip().lower()
            if key in CURATED_ROUTING_MODES:
                base_chain = list(CURATED_ROUTING_MODES[key])
            elif key.startswith("auto/"):
                base_chain = list(CURATED_ROUTING_MODES["auto"])
            elif key == "coding combo":
                # Prefer fast-completion for trivial tasks; coding combo kept as final fallback
                base_chain = ["fast-completion", "codex/gpt-5.6-terra-high", "coding combo"]
            else:
                base_chain = [mode_or_model, "fast-completion"]

        healthy = [m for m in base_chain if not self.is_circuit_open(m)]
        return healthy or base_chain

    def devices_snapshot(self, online_ttl_s: float = 300.0) -> List[Dict[str, Any]]:
        now = time.time()
        with self._lock:
            out: List[Dict[str, Any]] = []
            for dev in self._devices.values():
                active = int(dev.get("active", 0))
                last_seen = float(dev.get("last_seen", now))
                is_online = dev["id"] == "local" or active > 0 or (now - last_seen) < online_ttl_s
                out.append(
                    {
                        "id": dev["id"],
                        "name": dev.get("name") or dev["id"],
                        "ip": dev.get("ip", ""),
                        "status": "online" if is_online else "idle",
                        "last_seen": last_seen,
                        "requests": int(dev.get("requests", 0)),
                        "active": active,
                        "last_model": dev.get("last_model", ""),
                    }
                )
            out.sort(key=lambda d: (0 if d["id"] == "local" else 1, -d["last_seen"]))
            return out

    def status_snapshot(self) -> Dict[str, Any]:
        now = time.monotonic()
        with self._lock:
            return {
                "max_concurrent": self._max_concurrent,
                "max_queue": self._max_queue,
                "active_requests": len(self._active_requests),
                "queued_waiters": len(self._waiting_devices),
                "circuits": {
                    k: {
                        "failures": v.failures,
                        "successes": v.successes,
                        "open": v.open_until > now,
                        "avg_latency_ms": round(v.avg_latency_ms, 1),
                        "last_error": v.last_error,
                    }
                    for k, v in self._circuits.items()
                },
            }


_GLOBAL_GUARD = OmniRouteGuard()


def get_omniroute_guard() -> OmniRouteGuard:
    return _GLOBAL_GUARD


__all__ = [
    "CURATED_ROUTING_MODES",
    "OmniRouteGuard",
    "get_omniroute_guard",
]
