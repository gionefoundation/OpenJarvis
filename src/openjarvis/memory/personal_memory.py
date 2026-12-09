"""Stewpid Personal Memory & Learning Store (SQLite + FTS5 + Secret Scrubbing).

Stores structured, deduplicated, scoped memory categories:
- preferences
- project_context
- facts
- successful_workflows / failed_workflows (via workflow outcomes)
- task_history
- model_tool_metrics

Enforces strict context injection budgets (<= 400 tokens) and rejects raw secrets.
"""

from __future__ import annotations

import hashlib
import math
import re
import sqlite3
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional

from openjarvis.core.paths import get_config_dir

VALID_CATEGORIES = frozenset(
    {
        "preferences",
        "project_context",
        "facts",
        "successful_workflows",
        "failed_workflows",
        "task_history",
    }
)

_SECRET_PATTERNS = re.compile(
    r"(?:"
    r"sk-[A-Za-z0-9_-]{20,}"
    r"|ghp_[A-Za-z0-9]{20,}"
    r"|AIza[0-9A-Za-z_-]{20,}"
    r"|Bearer\s+[A-Za-z0-9._-]{16,}"
    r"|(?:api[_-]?key|password|passwd|secret|cookie|session[_-]?token)\s*[:=]\s*[^\s,;]{8,}"
    r")",
    re.IGNORECASE,
)


def scrub_secrets(text: str) -> tuple[str, bool]:
    """Redact raw secrets before persisting memory; returns (clean_text, had_secret)."""
    had_secret = bool(_SECRET_PATTERNS.search(text or ""))
    clean = _SECRET_PATTERNS.sub("[REDACTED_SECRET]", text or "").strip()
    return clean, had_secret


def _normalize_hash(category: str, user_scope: str, project_scope: str, content: str) -> str:
    norm = re.sub(r"\s+", " ", (content or "").strip().lower())
    raw = f"{category}|{user_scope}|{project_scope}|{norm}".encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


class PersonalMemoryStore:
    """Thread-safe SQLite + FTS5 personal memory and tool/model performance store."""

    def __init__(self, db_path: Optional[Path | str] = None) -> None:
        self._db_path = Path(db_path) if db_path else (get_config_dir() / "stewpid_learning.db")
        self._db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self._db_path), timeout=10.0)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_schema(self) -> None:
        with self._lock, self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS personal_memories (
                    id TEXT PRIMARY KEY,
                    category TEXT NOT NULL,
                    user_scope TEXT NOT NULL DEFAULT 'gyan',
                    project_scope TEXT NOT NULL DEFAULT 'global',
                    content TEXT NOT NULL,
                    content_hash TEXT NOT NULL UNIQUE,
                    source TEXT NOT NULL DEFAULT 'user',
                    confidence REAL NOT NULL DEFAULT 0.9,
                    created_at REAL NOT NULL,
                    updated_at REAL NOT NULL
                );
                CREATE VIRTUAL TABLE IF NOT EXISTS personal_memories_fts USING fts5(
                    id UNINDEXED,
                    content,
                    category UNINDEXED,
                    tokenize='unicode61'
                );
                CREATE TABLE IF NOT EXISTS model_tool_metrics (
                    key TEXT PRIMARY KEY,
                    kind TEXT NOT NULL,
                    success_count INTEGER NOT NULL DEFAULT 0,
                    failure_count INTEGER NOT NULL DEFAULT 0,
                    avg_latency_ms REAL NOT NULL DEFAULT 0.0,
                    avg_input_tokens REAL NOT NULL DEFAULT 0.0,
                    last_used_at REAL NOT NULL
                );
                """
            )
            conn.commit()

    def remember(
        self,
        content: str,
        *,
        category: str = "facts",
        user_scope: str = "gyan",
        project_scope: str = "global",
        source: str = "user",
        confidence: float = 0.9,
    ) -> Dict[str, Any]:
        """Deduplicate, scrub secrets, and upsert a personal memory record."""
        cat = category if category in VALID_CATEGORIES else "facts"
        clean, had_secret = scrub_secrets(content)
        if not clean or clean == "[REDACTED_SECRET]":
            return {"stored": False, "reason": "empty_or_secret_only", "redacted": had_secret}

        c_hash = _normalize_hash(cat, user_scope, project_scope, clean)
        now = time.time()
        with self._lock, self._connect() as conn:
            existing = conn.execute(
                "SELECT id, confidence FROM personal_memories WHERE content_hash=?",
                (c_hash,),
            ).fetchone()
            if existing is not None:
                new_conf = min(0.99, max(float(existing["confidence"]), float(confidence)))
                conn.execute(
                    "UPDATE personal_memories SET confidence=?, updated_at=?, source=? WHERE id=?",
                    (new_conf, now, source, existing["id"]),
                )
                conn.commit()
                return {
                    "stored": True,
                    "deduplicated": True,
                    "id": existing["id"],
                    "redacted": had_secret,
                }

            mem_id = f"mem-{uuid.uuid4().hex[:10]}"
            conn.execute(
                """
                INSERT INTO personal_memories (
                    id, category, user_scope, project_scope, content,
                    content_hash, source, confidence, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (mem_id, cat, user_scope, project_scope, clean, c_hash, source, float(confidence), now, now),
            )
            conn.execute(
                "INSERT INTO personal_memories_fts (id, content, category) VALUES (?, ?, ?)",
                (mem_id, clean, cat),
            )
            conn.commit()
            return {"stored": True, "deduplicated": False, "id": mem_id, "redacted": had_secret}

    def retrieve(
        self,
        query: str,
        *,
        user_scope: str = "gyan",
        project_scope: Optional[str] = None,
        categories: Optional[List[str]] = None,
        limit: int = 5,
        max_tokens: int = 350,
    ) -> List[Dict[str, Any]]:
        """Hybrid FTS5 + confidence-ranked retrieval bounded strictly by max_tokens."""
        tokens = [t for t in re.findall(r"[a-zA-Z0-9_]{2,}", query or "")[:8]]
        rows: List[sqlite3.Row] = []
        with self._lock, self._connect() as conn:
            if tokens:
                fts_q = " OR ".join(f'"{t}"' for t in tokens)
                try:
                    sql = """
                        SELECT pm.* FROM personal_memories pm
                        JOIN personal_memories_fts fts ON pm.id = fts.id
                        WHERE fts MATCH ? AND pm.user_scope = ?
                    """
                    args: List[Any] = [fts_q, user_scope]
                    if project_scope:
                        sql += " AND (pm.project_scope = ? OR pm.project_scope = 'global')"
                        args.append(project_scope)
                    sql += " ORDER BY pm.confidence DESC, pm.updated_at DESC LIMIT ?"
                    args.append(limit * 2)
                    rows = conn.execute(sql, args).fetchall()
                except sqlite3.OperationalError:
                    rows = []
            if not rows:
                sql = "SELECT * FROM personal_memories WHERE user_scope=?"
                args = [user_scope]
                if project_scope:
                    sql += " AND (project_scope=? OR project_scope='global')"
                    args.append(project_scope)
                sql += " ORDER BY confidence DESC, updated_at DESC LIMIT ?"
                args.append(limit)
                rows = conn.execute(sql, args).fetchall()

        cat_set = set(categories) if categories else None
        results: List[Dict[str, Any]] = []
        used_tokens = 0
        for r in rows:
            if cat_set and r["category"] not in cat_set:
                continue
            est = max(1, math.ceil(len(r["content"]) / 3.8))
            if used_tokens + est > max_tokens and results:
                break
            used_tokens += est
            results.append(
                {
                    "id": r["id"],
                    "category": r["category"],
                    "user_scope": r["user_scope"],
                    "project_scope": r["project_scope"],
                    "content": r["content"],
                    "source": r["source"],
                    "confidence": r["confidence"],
                }
            )
            if len(results) >= limit:
                break
        return results

    def record_metric(
        self,
        *,
        key: str,
        kind: str,
        success: bool,
        latency_ms: float,
        input_tokens: int = 0,
    ) -> None:
        now = time.time()
        with self._lock, self._connect() as conn:
            row = conn.execute("SELECT * FROM model_tool_metrics WHERE key=?", (key,)).fetchone()
            if row is None:
                conn.execute(
                    """
                    INSERT INTO model_tool_metrics (
                        key, kind, success_count, failure_count, avg_latency_ms, avg_input_tokens, last_used_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (key, kind, 1 if success else 0, 0 if success else 1, latency_ms, float(input_tokens), now),
                )
            else:
                sc = int(row["success_count"]) + (1 if success else 0)
                fc = int(row["failure_count"]) + (0 if success else 1)
                n = sc + fc
                avg_lat = ((float(row["avg_latency_ms"]) * (n - 1)) + latency_ms) / max(1, n)
                avg_tok = ((float(row["avg_input_tokens"]) * (n - 1)) + input_tokens) / max(1, n)
                conn.execute(
                    """
                    UPDATE model_tool_metrics
                    SET success_count=?, failure_count=?, avg_latency_ms=?, avg_input_tokens=?, last_used_at=?
                    WHERE key=?
                    """,
                    (sc, fc, avg_lat, avg_tok, now, key),
                )
            conn.commit()

    def stats(self) -> Dict[str, Any]:
        with self._lock, self._connect() as conn:
            counts = {
                r["category"]: r["cnt"]
                for r in conn.execute(
                    "SELECT category, count(*) as cnt FROM personal_memories GROUP BY category"
                ).fetchall()
            }
            metrics = [
                dict(r)
                for r in conn.execute(
                    "SELECT * FROM model_tool_metrics ORDER BY (success_count + failure_count) DESC LIMIT 20"
                ).fetchall()
            ]
        return {"memory_counts": counts, "total_memories": sum(counts.values()), "metrics": metrics}


_GLOBAL_PERSONAL_MEMORY: Optional[PersonalMemoryStore] = None
_MEM_LOCK = threading.Lock()


def get_personal_memory_store() -> PersonalMemoryStore:
    global _GLOBAL_PERSONAL_MEMORY
    with _MEM_LOCK:
        if _GLOBAL_PERSONAL_MEMORY is None:
            _GLOBAL_PERSONAL_MEMORY = PersonalMemoryStore()
            # Seed baseline Gyan Brave Personal preference so it is always explicit & deduplicated
            _GLOBAL_PERSONAL_MEMORY.remember(
                "Always use Brave profile 'Gyan- Personal' (Profile 1); never create new Brave profiles.",
                category="preferences",
                user_scope="gyan",
                project_scope="global",
                source="system_audit",
                confidence=0.99,
            )
        return _GLOBAL_PERSONAL_MEMORY


__all__ = [
    "PersonalMemoryStore",
    "VALID_CATEGORIES",
    "get_personal_memory_store",
    "scrub_secrets",
]
