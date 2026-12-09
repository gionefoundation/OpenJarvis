"""Browser connection manager & per-domain permission store for Stewpid.

Inspired by modern connected-browser agents:
- detects open tabs in Brave (always Gyan- Personal / Profile 1)
- binds an explicit connected tab/site shown in the UI
- enforces per-domain permissions (read, interact, form_fill, deny)
- supports instant connect, disconnect, and domain revocation
- redacts cookies, session tokens, and auth headers before LLM visibility
"""

from __future__ import annotations

import json
import re
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional
from urllib.parse import urlparse

from openjarvis.core.paths import get_config_dir

_COOKIE_OR_TOKEN_RE = re.compile(
    r"(?:cookie|set-cookie|authorization|sessionid|csrf[_-]?token|access[_-]?token|refresh[_-]?token)\s*[:=]\s*[^\s;]+",
    re.IGNORECASE,
)


def extract_domain(url_or_domain: str) -> str:
    raw = (url_or_domain or "").strip().lower()
    if not raw:
        return ""
    if "://" in raw:
        host = urlparse(raw).hostname or ""
    elif "/" in raw and not raw.startswith("/"):
        host = urlparse("https://" + raw).hostname or ""
    else:
        host = raw
    if host.startswith("www."):
        host = host[4:]
    return host


def scrub_browser_secrets(text: str) -> str:
    """Never expose browser cookies or raw session tokens to an LLM."""
    return _COOKIE_OR_TOKEN_RE.sub("[REDACTED_BROWSER_CREDENTIAL]", text or "")


class BrowserPermissionManager:
    """SQLite-backed per-domain browser permissions and active connected tab state."""

    def __init__(self, db_path: Optional[Path | str] = None) -> None:
        self._db_path = Path(db_path) if db_path else (get_config_dir() / "stewpid_permissions.db")
        self._db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._connected_tab: Optional[Dict[str, Any]] = None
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
                CREATE TABLE IF NOT EXISTS browser_domain_permissions (
                    domain TEXT PRIMARY KEY,
                    can_read INTEGER NOT NULL DEFAULT 1,
                    can_interact INTEGER NOT NULL DEFAULT 1,
                    can_form_fill INTEGER NOT NULL DEFAULT 0,
                    revoked INTEGER NOT NULL DEFAULT 0,
                    updated_at REAL NOT NULL
                )
                """
            )
            conn.commit()

    def _seed_defaults(self) -> None:
        now = time.time()
        with self._lock, self._connect() as conn:
            # Safe user-approved defaults for core workflows; high-risk domains remain prompt-gated
            for dom, r, i, f in (
                ("youtube.com", 1, 1, 0),
                ("github.com", 1, 1, 0),
            ):
                conn.execute(
                    """
                    INSERT OR IGNORE INTO browser_domain_permissions (
                        domain, can_read, can_interact, can_form_fill, revoked, updated_at
                    ) VALUES (?, ?, ?, ?, 0, ?)
                    """,
                    (dom, r, i, f, now),
                )
            conn.commit()

    def set_domain_permission(
        self,
        domain_or_url: str,
        *,
        can_read: bool = True,
        can_interact: bool = True,
        can_form_fill: bool = False,
        revoked: bool = False,
    ) -> Dict[str, Any]:
        dom = extract_domain(domain_or_url)
        if not dom:
            raise ValueError("Invalid domain")
        now = time.time()
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT INTO browser_domain_permissions (
                    domain, can_read, can_interact, can_form_fill, revoked, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(domain) DO UPDATE SET
                    can_read=excluded.can_read,
                    can_interact=excluded.can_interact,
                    can_form_fill=excluded.can_form_fill,
                    revoked=excluded.revoked,
                    updated_at=excluded.updated_at
                """,
                (dom, int(can_read), int(can_interact), int(can_form_fill), int(revoked), now),
            )
            conn.commit()
        return self.get_domain_permission(dom)

    def revoke_domain(self, domain_or_url: str) -> Dict[str, Any]:
        dom = extract_domain(domain_or_url)
        if self._connected_tab and extract_domain(self._connected_tab.get("url", "") or self._connected_tab.get("domain", "")) == dom:
            self._connected_tab = None
        return self.set_domain_permission(dom, can_read=False, can_interact=False, can_form_fill=False, revoked=True)

    def get_domain_permission(self, domain_or_url: str) -> Dict[str, Any]:
        dom = extract_domain(domain_or_url)
        with self._lock, self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM browser_domain_permissions WHERE domain=?",
                (dom,),
            ).fetchone()
        if row is None:
            return {
                "domain": dom,
                "configured": False,
                "can_read": True,
                "can_interact": False,
                "can_form_fill": False,
                "revoked": False,
            }
        return {
            "domain": row["domain"],
            "configured": True,
            "can_read": bool(row["can_read"]) and not bool(row["revoked"]),
            "can_interact": bool(row["can_interact"]) and not bool(row["revoked"]),
            "can_form_fill": bool(row["can_form_fill"]) and not bool(row["revoked"]),
            "revoked": bool(row["revoked"]),
            "updated_at": row["updated_at"],
        }

    def list_permissions(self) -> List[Dict[str, Any]]:
        with self._lock, self._connect() as conn:
            rows = conn.execute("SELECT * FROM browser_domain_permissions ORDER BY domain").fetchall()
        return [
            {
                "domain": r["domain"],
                "can_read": bool(r["can_read"]) and not bool(r["revoked"]),
                "can_interact": bool(r["can_interact"]) and not bool(r["revoked"]),
                "can_form_fill": bool(r["can_form_fill"]) and not bool(r["revoked"]),
                "revoked": bool(r["revoked"]),
                "updated_at": r["updated_at"],
            }
            for r in rows
        ]

    def check_action_allowed(self, domain_or_url: str, action_kind: str) -> tuple[bool, str]:
        """Check whether `read`, `interact`, or `form_fill` is permitted for a domain."""
        perm = self.get_domain_permission(domain_or_url)
        dom = perm["domain"]
        if perm["revoked"]:
            return False, f"Browser access revoked for domain '{dom}'."
        if action_kind == "form_fill" and not perm["can_form_fill"]:
            return False, f"Form input permission required for '{dom}' in Browser Permissions."
        if action_kind == "interact" and not perm["can_interact"]:
            if not perm["configured"]:
                return True, ""  # Allow first explicit user-directed visit; require explicit grant for form_fill
            return False, f"Browser interaction denied for '{dom}'."
        if action_kind == "read" and not perm["can_read"]:
            return False, f"Browser read denied for '{dom}'."
        return True, ""

    def connect_tab(self, *, title: str, url: str = "", grant_interact: bool = True, grant_form_fill: bool = False) -> Dict[str, Any]:
        dom = extract_domain(url or title)
        if dom:
            self.set_domain_permission(
                dom,
                can_read=True,
                can_interact=grant_interact,
                can_form_fill=grant_form_fill,
                revoked=False,
            )
        self._connected_tab = {
            "title": title,
            "url": url,
            "domain": dom,
            "profile": "Gyan- Personal (Profile 1)",
            "connected_at": time.time(),
        }
        return dict(self._connected_tab)

    def disconnect_tab(self) -> Dict[str, Any]:
        self._connected_tab = None
        return {"connected": False}

    def status(self) -> Dict[str, Any]:
        return {
            "profile": "Gyan- Personal (Profile 1)",
            "connected_tab": self._connected_tab,
            "permissions": self.list_permissions(),
        }


_GLOBAL_BROWSER_PERMS: Optional[BrowserPermissionManager] = None
_BP_LOCK = threading.Lock()


def get_browser_permission_manager() -> BrowserPermissionManager:
    global _GLOBAL_BROWSER_PERMS
    with _BP_LOCK:
        if _GLOBAL_BROWSER_PERMS is None:
            _GLOBAL_BROWSER_PERMS = BrowserPermissionManager()
        return _GLOBAL_BROWSER_PERMS


__all__ = [
    "BrowserPermissionManager",
    "extract_domain",
    "get_browser_permission_manager",
    "scrub_browser_secrets",
]
