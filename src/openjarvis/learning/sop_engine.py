"""Reusable parameterized SOP (Standard Operating Procedure) workflow engine.

Stores learned and seeded workflows with:
- intent, trigger pattern, and parameterized slots
- preconditions, ordered actions, postconditions
- verification & recovery steps
- Bayesian/Beta success history & confidence gating

Reuses high-confidence workflows locally with zero LLM calls, asks clarifying
questions when required parameters are missing, and escalates to an LLM when
a workflow is unknown, ambiguous, or fails.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import sqlite3
import threading
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from openjarvis.core.paths import get_config_dir


def _default_learning_db() -> Path:
    return get_config_dir() / "stewpid_learning.db"


@dataclass(slots=True)
class SOPWorkflow:
    id: str
    name: str
    intent: str
    trigger_regex: str
    parameters: List[str]
    preconditions: List[str]
    actions: List[Dict[str, Any]]
    postconditions: List[str]
    verification: Dict[str, Any]
    recovery: Dict[str, Any]
    success_count: int = 1
    failure_count: int = 0
    confidence: float = 0.85

    @property
    def success_rate(self) -> float:
        # Laplace-smoothed posterior success probability
        return (self.success_count + 1.0) / (self.success_count + self.failure_count + 2.0)


@dataclass(slots=True)
class SOPMatchResult:
    matched: bool
    workflow: Optional[SOPWorkflow] = None
    extracted_params: Dict[str, Any] = field(default_factory=dict)
    missing_params: List[str] = field(default_factory=list)
    needs_clarification: bool = False
    clarification_prompt: str = ""
    confidence: float = 0.0


class SOPEngine:
    """Thread-safe SQLite-backed workflow/SOP store, matcher, and learner."""

    def __init__(self, db_path: Optional[Path | str] = None) -> None:
        self._db_path = Path(db_path) if db_path else _default_learning_db()
        self._db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._init_schema()
        self._seed_defaults()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self._db_path), timeout=10.0)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_schema(self) -> None:
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS sop_workflows (
                    id TEXT PRIMARY KEY,
                    name TEXT NOT NULL UNIQUE,
                    intent TEXT NOT NULL,
                    trigger_regex TEXT NOT NULL,
                    parameters_json TEXT NOT NULL,
                    preconditions_json TEXT NOT NULL,
                    actions_json TEXT NOT NULL,
                    postconditions_json TEXT NOT NULL,
                    verification_json TEXT NOT NULL,
                    recovery_json TEXT NOT NULL,
                    success_count INTEGER NOT NULL DEFAULT 1,
                    failure_count INTEGER NOT NULL DEFAULT 0,
                    confidence REAL NOT NULL DEFAULT 0.85,
                    last_used_at REAL NOT NULL DEFAULT 0,
                    created_at REAL NOT NULL
                )
                """
            )
            conn.commit()

    def _seed_defaults(self) -> None:
        defaults = [
            SOPWorkflow(
                id="sop-yt-play",
                name="play_youtube_in_gyan_personal",
                intent="youtube_play",
                trigger_regex=r"(?:play|chala|baja|sunao).*(?:youtube|song|music|video|gaana|bhajan)",
                parameters=["query", "profile"],
                preconditions=["brave_installed", "profile_gyan_personal_exists"],
                actions=[{"tool": "brave_play_youtube", "args": {"query": "{query}", "profile": "gyan"}}],
                postconditions=["tab_url_is_youtube_watch", "player_playing_true", "player_muted_false"],
                verification={"tool": "brave_youtube_control", "expect": {"playing": True, "muted": False}},
                recovery={"on_fail": "open_new_tab_in_gyan_personal_or_escalate_llm"},
                success_count=6,
                failure_count=0,
                confidence=0.95,
            ),
            SOPWorkflow(
                id="sop-yt-control",
                name="control_youtube_playback",
                intent="youtube_control",
                trigger_regex=r"\b(?:pause|stop|resume|mute|unmute|next|status)\b.*\b(?:youtube|music|song|video)\b",
                parameters=["control"],
                preconditions=["youtube_tab_open"],
                actions=[{"tool": "brave_youtube_control", "args": {"control": "{control}"}}],
                postconditions=["control_state_verified"],
                verification={"expect_key": "verified", "expect_val": True},
                recovery={"on_fail": "escalate_llm_with_tab_list"},
                success_count=6,
                failure_count=0,
                confidence=0.95,
            ),
            SOPWorkflow(
                id="sop-brave-open",
                name="open_website_in_gyan_personal",
                intent="brave_open_url",
                trigger_regex=r"(?:open|kholo|visit)\s+(?:https?://|[a-z0-9-]+\.[a-z]{2,}|youtube|github|instagram|gmail)",
                parameters=["url", "profile"],
                preconditions=["profile_gyan_personal_exists", "domain_permitted"],
                actions=[{"tool": "brave_open_url", "args": {"url": "{url}", "profile": "gyan"}}],
                postconditions=["window_focused_visible", "tab_loaded"],
                verification={"expect_key": "verified", "expect_val": True},
                recovery={"on_fail": "retry_new_tab_or_escalate"},
                success_count=5,
                failure_count=0,
                confidence=0.92,
            ),
        ]
        now = time.time()
        with self._lock, self._connect() as conn:
            for wf in defaults:
                conn.execute(
                    """
                    INSERT OR IGNORE INTO sop_workflows (
                        id, name, intent, trigger_regex, parameters_json, preconditions_json,
                        actions_json, postconditions_json, verification_json, recovery_json,
                        success_count, failure_count, confidence, last_used_at, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        wf.id,
                        wf.name,
                        wf.intent,
                        wf.trigger_regex,
                        json.dumps(wf.parameters),
                        json.dumps(wf.preconditions),
                        json.dumps(wf.actions),
                        json.dumps(wf.postconditions),
                        json.dumps(wf.verification),
                        json.dumps(wf.recovery),
                        wf.success_count,
                        wf.failure_count,
                        wf.confidence,
                        now,
                        now,
                    ),
                )
            conn.commit()

    def list_workflows(self) -> List[SOPWorkflow]:
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM sop_workflows ORDER BY confidence DESC, success_count DESC"
            ).fetchall()
        out: List[SOPWorkflow] = []
        for r in rows:
            out.append(
                SOPWorkflow(
                    id=r["id"],
                    name=r["name"],
                    intent=r["intent"],
                    trigger_regex=r["trigger_regex"],
                    parameters=json.loads(r["parameters_json"]),
                    preconditions=json.loads(r["preconditions_json"]),
                    actions=json.loads(r["actions_json"]),
                    postconditions=json.loads(r["postconditions_json"]),
                    verification=json.loads(r["verification_json"]),
                    recovery=json.loads(r["recovery_json"]),
                    success_count=r["success_count"],
                    failure_count=r["failure_count"],
                    confidence=r["confidence"],
                )
            )
        return out

    def match(
        self,
        *,
        intent: str,
        user_text: str,
        entities: Optional[Dict[str, Any]] = None,
        min_confidence: float = 0.80,
    ) -> SOPMatchResult:
        """Find best local SOP workflow and check for missing required slots."""
        params = dict(entities or {})
        params.setdefault("profile", "gyan")
        best: Optional[SOPWorkflow] = None
        best_score = 0.0

        for wf in self.list_workflows():
            score = 0.0
            if wf.intent == intent:
                score += 0.70
            try:
                if wf.trigger_regex and re.search(wf.trigger_regex, user_text, re.IGNORECASE):
                    score += 0.30
            except re.error:
                pass
            combined = score * wf.success_rate
            if combined > best_score:
                best_score = combined
                best = wf

        if best is None or best_score < min_confidence * 0.7:
            return SOPMatchResult(matched=False, confidence=round(best_score, 4))

        missing = [
            p for p in best.parameters if p in {"query", "url", "control", "path"} and not str(params.get(p, "")).strip()
        ]
        if missing:
            prompts = {
                "query": "Kaunsa song ya video YouTube pe chalana hai?",
                "url": "Kaunsi website/URL open karni hai?",
                "control": "Kya action karna hai (play, pause, mute, unmute, status)?",
                "path": "Kis file ya folder path par action karna hai?",
            }
            return SOPMatchResult(
                matched=True,
                workflow=best,
                extracted_params=params,
                missing_params=missing,
                needs_clarification=True,
                clarification_prompt=prompts.get(missing[0], f"Please specify {missing[0]}."),
                confidence=round(best_score, 4),
            )

        return SOPMatchResult(
            matched=best_score >= min_confidence,
            workflow=best,
            extracted_params=params,
            confidence=round(best_score, 4),
        )

    def learn_workflow(
        self,
        *,
        name: str,
        intent: str,
        trigger_regex: str,
        parameters: List[str],
        actions: List[Dict[str, Any]],
        preconditions: Optional[List[str]] = None,
        postconditions: Optional[List[str]] = None,
        verification: Optional[Dict[str, Any]] = None,
        recovery: Optional[Dict[str, Any]] = None,
    ) -> str:
        """Upsert a parameterized workflow learned from repeated successful tasks."""
        now = time.time()
        with self._lock, self._connect() as conn:
            row = conn.execute("SELECT id, success_count, failure_count FROM sop_workflows WHERE name=?", (name,)).fetchone()
            if row is not None:
                sc = int(row["success_count"]) + 1
                fc = int(row["failure_count"])
                conf = round(min(0.99, (sc + 1.0) / (sc + fc + 2.0)), 4)
                conn.execute(
                    """
                    UPDATE sop_workflows
                    SET intent=?, trigger_regex=?, parameters_json=?, actions_json=?,
                        success_count=?, confidence=?, last_used_at=?
                    WHERE id=?
                    """,
                    (
                        intent,
                        trigger_regex,
                        json.dumps(parameters),
                        json.dumps(actions),
                        sc,
                        conf,
                        now,
                        row["id"],
                    ),
                )
                conn.commit()
                return str(row["id"])

            wf_id = f"sop-{uuid.uuid4().hex[:10]}"
            conn.execute(
                """
                INSERT INTO sop_workflows (
                    id, name, intent, trigger_regex, parameters_json, preconditions_json,
                    actions_json, postconditions_json, verification_json, recovery_json,
                    success_count, failure_count, confidence, last_used_at, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 1, 0, 0.82, ?, ?)
                """,
                (
                    wf_id,
                    name,
                    intent,
                    trigger_regex,
                    json.dumps(parameters),
                    json.dumps(preconditions or []),
                    json.dumps(actions),
                    json.dumps(postconditions or []),
                    json.dumps(verification or {}),
                    json.dumps(recovery or {}),
                    now,
                    now,
                ),
            )
            conn.commit()
            return wf_id

    def record_outcome(self, workflow_name: str, *, success: bool) -> None:
        now = time.time()
        with self._lock, self._connect() as conn:
            row = conn.execute(
                "SELECT id, success_count, failure_count FROM sop_workflows WHERE name=?",
                (workflow_name,),
            ).fetchone()
            if row is None:
                return
            sc = int(row["success_count"]) + (1 if success else 0)
            fc = int(row["failure_count"]) + (0 if success else 1)
            conf = round(max(0.1, min(0.99, (sc + 1.0) / (sc + fc + 2.0))), 4)
            conn.execute(
                "UPDATE sop_workflows SET success_count=?, failure_count=?, confidence=?, last_used_at=? WHERE id=?",
                (sc, fc, conf, now, row["id"]),
            )
            conn.commit()

    def list_sops(self) -> List[Dict[str, Any]]:
        """Return all stored SOP workflows as JSON-serializable dicts."""
        return [
            {
                "id": w.id,
                "name": w.name,
                "intent": w.intent,
                "trigger_regex": w.trigger_regex,
                "parameters": w.parameters,
                "actions": w.actions,
                "preconditions": w.preconditions,
                "postconditions": w.postconditions,
                "success_count": w.success_count,
                "failure_count": w.failure_count,
                "confidence": round(w.success_rate, 4),
            }
            for w in self.list_workflows()
        ]

    def delete_sop(self, name_or_id: str) -> bool:
        """Delete a stored SOP workflow by name or id. Returns True if deleted."""
        key = str(name_or_id or "").strip()
        if not key:
            return False
        with self._lock, self._connect() as conn:
            cur = conn.execute(
                "DELETE FROM sop_workflows WHERE name=? OR id=?",
                (key, key),
            )
            conn.commit()
            return cur.rowcount > 0

    def learn_from_trace(
        self,
        user_text: str,
        tool_calls: Sequence[Any],
        success: bool = True,
    ) -> Optional[str]:
        """Learn or reinforce a parameterized SOP from a successful multi-step tool trace."""
        if not success or not tool_calls:
            return None

        normalized_steps: List[tuple[str, Dict[str, Any]]] = []
        for item in tool_calls:
            if isinstance(item, dict):
                t_name = str(item.get("name") or item.get("tool") or item.get("tool_name") or "").strip()
                raw_args = item.get("arguments")
                if raw_args is None:
                    raw_args = item.get("args", {})
            else:
                t_name = str(
                    getattr(item, "name", None) or getattr(item, "tool_name", None) or ""
                ).strip()
                raw_args = getattr(item, "arguments", None)
                if raw_args is None:
                    raw_args = getattr(item, "args", {})

            if not t_name:
                continue

            if isinstance(raw_args, str):
                try:
                    parsed_args = json.loads(raw_args) if raw_args.strip() else {}
                except Exception:
                    parsed_args = {}
            elif isinstance(raw_args, dict):
                parsed_args = dict(raw_args)
            else:
                parsed_args = {}

            normalized_steps.append((t_name, parsed_args))

        if len(normalized_steps) < 2:
            return None

        parameters: List[str] = []
        seen_param_vals: Dict[str, str] = {}
        actions: List[Dict[str, Any]] = []
        tool_names: List[str] = []

        for idx, (t_name, args_dict) in enumerate(normalized_steps):
            tool_names.append(t_name)
            param_args: Dict[str, Any] = {}
            for k, v in args_dict.items():
                if isinstance(v, (str, int, float)) and not isinstance(v, bool) and str(v).strip():
                    val_str = str(v)
                    slot = k if (k not in seen_param_vals or seen_param_vals[k] == val_str) else f"{k}_{idx}"
                    seen_param_vals[slot] = val_str
                    if slot not in parameters:
                        parameters.append(slot)
                    param_args[k] = f"{{{slot}}}"
                else:
                    param_args[k] = v
            actions.append({"tool": t_name, "args": param_args})

        slug_parts = [re.sub(r"[^a-z0-9]+", "_", t.lower()).strip("_") for t in tool_names[:4]]
        base_intent = "learned_" + "_".join(p for p in slug_parts if p)
        if len(tool_names) > 4 or len(base_intent) > 64:
            digest = hashlib.sha1("->".join(tool_names).encode("utf-8")).hexdigest()[:6]
            base_intent = f"{base_intent[:57]}_{digest}"

        stopwords = {
            "the", "and", "for", "with", "this", "that", "from", "into",
            "please", "can", "you", "all", "are", "was", "have", "has",
            "had", "will", "would", "could", "should", "what", "when",
            "where", "how", "karo", "kar", "hai", "mein", "pe", "ko",
        }
        tokens = re.findall(r"[a-z0-9_]{3,}", (user_text or "").lower())
        keywords: List[str] = []
        for tok in tokens:
            if tok not in stopwords and tok not in keywords:
                keywords.append(tok)
            if len(keywords) >= 6:
                break

        if keywords:
            trigger_regex = r"\b(?:" + "|".join(re.escape(w) for w in keywords) + r")\b"
        elif (user_text or "").strip():
            trigger_regex = re.escape(user_text.strip()[:40])
        else:
            trigger_regex = re.escape(base_intent)

        return self.learn_workflow(
            name=base_intent,
            intent=base_intent,
            trigger_regex=trigger_regex,
            parameters=parameters,
            actions=actions,
            preconditions=[],
            postconditions=["all_steps_succeeded"],
        )


_GLOBAL_SOP_ENGINE: Optional[SOPEngine] = None
_SOP_LOCK = threading.Lock()


def get_sop_engine() -> SOPEngine:
    global _GLOBAL_SOP_ENGINE
    with _SOP_LOCK:
        if _GLOBAL_SOP_ENGINE is None:
            _GLOBAL_SOP_ENGINE = SOPEngine()
        return _GLOBAL_SOP_ENGINE


__all__ = ["SOPEngine", "SOPMatchResult", "SOPWorkflow", "get_sop_engine"]
