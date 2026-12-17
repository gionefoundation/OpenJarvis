"""Stewpid REST APIs: Browser connections, Filesystem permissions, SOPs, Personal Memory, Setup & Capture."""

from __future__ import annotations

import asyncio
import base64
import io
import json
import sys
import threading
import urllib.request
from typing import Any, Dict, Optional

from fastapi import APIRouter, HTTPException, Request

from openjarvis.core.config import DEFAULT_CONFIG_DIR

from openjarvis.learning.sop_engine import get_sop_engine
from openjarvis.memory.personal_memory import get_personal_memory_store
from openjarvis.security.fs_permissions import get_fs_permission_manager
from openjarvis.server.browser_permissions import get_browser_permission_manager

stewpid_router = APIRouter(tags=["stewpid"])


def _call_brave_list_tabs(request: Request) -> list[dict[str, Any]]:
    agent = getattr(request.app.state, "agent", None)
    for t in getattr(agent, "_tools", []) or []:
        if getattr(getattr(t, "spec", None), "name", None) == "brave_list_tabs":
            res = t.execute()
            try:
                parsed = json.loads(getattr(res, "content", "{}") or "{}")
                return parsed.get("tabs", []) or []
            except Exception:
                return []
    # Fallback direct import if called before MCP attach
    try:
        sys.path.insert(0, r"C:\Users\gione\.openjarvis\mcp")
        import brave_control_server as bcs  # type: ignore

        parsed = json.loads(bcs.brave_list_tabs())
        return parsed.get("tabs", []) or []
    except Exception:
        return []


# ---- Browser Connection & Permissions ----

@stewpid_router.get("/v1/browser/status")
async def browser_status(request: Request):
    tabs = await asyncio.to_thread(_call_brave_list_tabs, request)
    st = get_browser_permission_manager().status()
    st["open_tabs"] = tabs
    return st


@stewpid_router.get("/v1/browser/tabs")
async def browser_tabs(request: Request):
    tabs = await asyncio.to_thread(_call_brave_list_tabs, request)
    return {"profile": "Gyan- Personal (Profile 1)", "tabs": tabs}


@stewpid_router.post("/v1/browser/connect")
async def browser_connect(request: Request):
    body = await request.json()
    title = str(body.get("title", "")).strip()
    url = str(body.get("url", "")).strip()
    if not title and not url:
        raise HTTPException(status_code=400, detail="Provide 'title' or 'url'")
    conn = get_browser_permission_manager().connect_tab(
        title=title or url,
        url=url,
        grant_interact=bool(body.get("can_interact", True)),
        grant_form_fill=bool(body.get("can_form_fill", False)),
    )
    return {"connected": True, "tab": conn}


@stewpid_router.post("/v1/browser/disconnect")
async def browser_disconnect():
    return get_browser_permission_manager().disconnect_tab()


@stewpid_router.post("/v1/browser/permissions")
async def browser_set_permission(request: Request):
    body = await request.json()
    domain = str(body.get("domain", "")).strip()
    if not domain:
        raise HTTPException(status_code=400, detail="Missing 'domain'")
    perm = get_browser_permission_manager().set_domain_permission(
        domain,
        can_read=bool(body.get("can_read", True)),
        can_interact=bool(body.get("can_interact", True)),
        can_form_fill=bool(body.get("can_form_fill", False)),
        revoked=bool(body.get("revoked", False)),
    )
    return {"permission": perm}


@stewpid_router.post("/v1/browser/revoke")
async def browser_revoke(request: Request):
    body = await request.json()
    domain = str(body.get("domain", "")).strip()
    if not domain:
        raise HTTPException(status_code=400, detail="Missing 'domain'")
    return {"permission": get_browser_permission_manager().revoke_domain(domain)}


# ---- Filesystem 5-way Permissions ----

@stewpid_router.get("/v1/permissions/fs")
async def get_fs_permissions():
    return get_fs_permission_manager().get_state().to_dict()


@stewpid_router.post("/v1/permissions/fs")
async def update_fs_permissions(request: Request):
    body = await request.json()
    if not isinstance(body, dict):
        raise HTTPException(status_code=400, detail="Expected JSON object")
    updated = get_fs_permission_manager().update_state(body)
    return updated.to_dict()


# ---- Personal Memory & Learning ----

@stewpid_router.get("/v1/stewpid/memory")
async def get_stewpid_memory(q: str = "", category: Optional[str] = None, limit: int = 10):
    store = get_personal_memory_store()
    cats = [category] if category else None
    items = store.retrieve(q, categories=cats, limit=max(1, min(limit, 50)))
    return {"items": items, "stats": store.stats()}


@stewpid_router.post("/v1/stewpid/memory")
async def add_stewpid_memory(request: Request):
    body = await request.json()
    content = str(body.get("content", "")).strip()
    if not content:
        raise HTTPException(status_code=400, detail="Missing 'content'")
    res = get_personal_memory_store().remember(
        content,
        category=str(body.get("category", "facts")),
        user_scope=str(body.get("user_scope", "gyan")),
        project_scope=str(body.get("project_scope", "global")),
        source=str(body.get("source", "ui")),
        confidence=float(body.get("confidence", 0.95)),
    )
    return res


# ---- SOP Workflows ----

@stewpid_router.get("/v1/sops")
async def list_sops():
    sops = get_sop_engine().list_sops()
    return {"sops": sops, "workflows": sops, "count": len(sops)}


@stewpid_router.delete("/v1/sops/{name}")
async def delete_sop(name: str):
    deleted = get_sop_engine().delete_sop(name)
    if not deleted:
        raise HTTPException(status_code=404, detail=f"SOP '{name}' not found")
    return {"deleted": True, "name": name}


@stewpid_router.get("/v1/stewpid/sops")
async def list_stewpid_sops():
    wfs = get_sop_engine().list_workflows()
    return {
        "workflows": [
            {
                "id": w.id,
                "name": w.name,
                "intent": w.intent,
                "parameters": w.parameters,
                "success_count": w.success_count,
                "failure_count": w.failure_count,
                "confidence": round(w.success_rate, 3),
            }
            for w in wfs
        ]
    }


@stewpid_router.post("/v1/stewpid/sops/learn")
async def learn_stewpid_sop(request: Request):
    body = await request.json()
    name = str(body.get("name", "")).strip()
    intent = str(body.get("intent", "")).strip()
    if not name or not intent:
        raise HTTPException(status_code=400, detail="Require 'name' and 'intent'")
    wf_id = get_sop_engine().learn_workflow(
        name=name,
        intent=intent,
        trigger_regex=str(body.get("trigger_regex", intent)),
        parameters=list(body.get("parameters", [])),
        actions=list(body.get("actions", [])),
        preconditions=list(body.get("preconditions", [])),
        postconditions=list(body.get("postconditions", [])),
    )
    return {"id": wf_id, "name": name}


# ---- First-run OmniRoute Connectivity & Capability Discovery ----

@stewpid_router.post("/v1/setup/test-connectivity")
async def test_omniroute_connectivity(request: Request):
    body = await request.json()
    host = str(body.get("omniroute_url", "")).strip().rstrip("/")
    api_key = str(body.get("api_key", "")).strip()
    if not host:
        raise HTTPException(status_code=400, detail="Missing 'omniroute_url'")

    def _probe() -> Dict[str, Any]:
        hdrs = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        req = urllib.request.Request(host + "/v1/models", headers=hdrs)
        with urllib.request.urlopen(req, timeout=8) as r:
            data = json.loads(r.read().decode("utf-8", errors="replace"))
        models = [m.get("id") for m in data.get("data", []) if isinstance(m, dict)]
        return {"connected": True, "model_count": len(models), "auto_routing_ready": True}

    try:
        return await asyncio.to_thread(_probe)
    except Exception as exc:
        return {"connected": False, "error": str(exc)}


# ---- Screen Capture Attachment ----

@stewpid_router.get("/v1/capture/screen")
async def capture_screen():
    """Capture a compressed PNG data URL of the current desktop for vision attachment."""

    def _grab() -> Dict[str, Any]:
        try:
            from PIL import ImageGrab  # type: ignore

            img = ImageGrab.grab()
            img.thumbnail((1280, 720))
            buf = io.BytesIO()
            img.save(buf, format="JPEG", quality=78)
            b64 = base64.b64encode(buf.getvalue()).decode("ascii")
            return {"ok": True, "data_url": f"data:image/jpeg;base64,{b64}", "width": img.width, "height": img.height}
        except Exception as exc:
            return {"ok": False, "error": f"Screen capture unavailable: {exc}"}

    return await asyncio.to_thread(_grab)


# ---- Execution Policy Mode (review | auto | turbo) ----

VALID_EXECUTION_MODES = ("review", "auto", "turbo")
_EXEC_MODE_LOCK = threading.Lock()
_EXEC_MODE_FILE = DEFAULT_CONFIG_DIR / "execution_mode.json"


def get_execution_mode() -> str:
    """Return persisted Stewpid execution mode (default: 'auto')."""
    with _EXEC_MODE_LOCK:
        try:
            if _EXEC_MODE_FILE.exists():
                data = json.loads(_EXEC_MODE_FILE.read_text(encoding="utf-8"))
                mode = str(data.get("mode", "auto")).strip().lower()
                if mode in VALID_EXECUTION_MODES:
                    return mode
        except Exception:
            pass
        return "auto"


def set_execution_mode(mode: str) -> str:
    """Validate and persist Stewpid execution mode."""
    normalized = str(mode or "").strip().lower()
    if normalized not in VALID_EXECUTION_MODES:
        raise ValueError(f"Invalid execution mode {mode!r}; expected one of {VALID_EXECUTION_MODES}")
    with _EXEC_MODE_LOCK:
        _EXEC_MODE_FILE.parent.mkdir(parents=True, exist_ok=True)
        _EXEC_MODE_FILE.write_text(json.dumps({"mode": normalized}), encoding="utf-8")
    return normalized


@stewpid_router.get("/v1/execution-mode")
async def api_get_execution_mode():
    return {"mode": get_execution_mode(), "valid_modes": list(VALID_EXECUTION_MODES)}


@stewpid_router.post("/v1/execution-mode")
async def api_set_execution_mode(request: Request):
    body = await request.json()
    raw_mode = str(body.get("mode", "")).strip().lower()
    try:
        saved = set_execution_mode(raw_mode)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {"mode": saved}


# ---- Connected Devices & AI Performance Leaderboard ----

@stewpid_router.post("/v1/devices/register")
async def register_device(request: Request):
    from openjarvis.server.omniroute_guard import get_omniroute_guard

    body = await request.json()
    device_id = str(body.get("id") or body.get("device_id") or "").strip()
    if not device_id:
        raise HTTPException(status_code=400, detail="Missing 'id' or 'device_id'")
    name = str(body.get("name") or device_id).strip()
    ip = str(body.get("ip") or (request.client.host if request.client else "")).strip()
    dev = get_omniroute_guard().register_device(device_id, name=name, ip=ip)
    return {"ok": True, "device": dev}


@stewpid_router.get("/v1/devices/leaderboard")
async def devices_and_ai_leaderboard():
    from openjarvis.server.omniroute_guard import get_omniroute_guard

    guard = get_omniroute_guard()
    snap = guard.status_snapshot()
    circuits = snap.get("circuits", {})

    merged: Dict[str, Dict[str, Any]] = {}
    for model_name, st in circuits.items():
        succ = int(st.get("successes", 0))
        fail = int(st.get("failures", 0))
        total = succ + fail
        rate = round((succ / total) * 100.0, 1) if total > 0 else 0.0
        merged[model_name] = {
            "model": model_name,
            "successes": succ,
            "failures": fail,
            "success_rate": rate,
            "avg_latency_ms": float(st.get("avg_latency_ms", 0.0)),
            "status": "open" if st.get("open") else ("healthy" if succ > 0 or fail == 0 else "degraded"),
        }

    try:
        mem_stats = get_personal_memory_store().stats()
        for row in mem_stats.get("top_routes", []) or []:
            key = str(row.get("key", ""))
            if not key.startswith("model:"):
                continue
            mname = key.removeprefix("model:")
            if mname not in merged:
                succ = int(row.get("success_count", 0))
                fail = int(row.get("failure_count", 0))
                total = succ + fail
                rate = round((succ / total) * 100.0, 1) if total > 0 else 0.0
                merged[mname] = {
                    "model": mname,
                    "successes": succ,
                    "failures": fail,
                    "success_rate": rate,
                    "avg_latency_ms": round(float(row.get("avg_latency_ms", 0.0)), 1),
                    "status": "healthy" if succ >= fail else "degraded",
                }
    except Exception:
        pass

    ai_leaderboard = sorted(
        merged.values(),
        key=lambda x: (-x["success_rate"], -x["successes"], x["avg_latency_ms"] or 999999.0),
    )
    return {
        "devices": guard.devices_snapshot(),
        "ai_leaderboard": ai_leaderboard,
    }


__all__ = ["stewpid_router", "get_execution_mode", "set_execution_mode", "VALID_EXECUTION_MODES"]
