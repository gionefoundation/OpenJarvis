"""Granular Filesystem Permission Manager with Windows System Protection.

Supports broad user-authorized roots with separate toggles for:
- read
- create_write
- rename_move
- execute
- delete

Always protects Windows OS/boot/EFI/registry/credential paths and enforces
explicit confirmation for destructive or protected actions and sensitive outbound data.
"""

from __future__ import annotations

import os
import re
import sqlite3
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

from openjarvis.core.paths import get_config_dir
from openjarvis.security.file_policy import is_sensitive_file

# Protected OS/System/Boot/Registry/Credential prefixes (case-insensitive on Windows)
PROTECTED_SYSTEM_PREFIXES = (
    r"c:\windows",
    r"c:\program files",
    r"c:\program files (x86)",
    r"c:\programdata\microsoft",
    r"c:\recovery",
    r"c:\$recycle.bin",
    r"c:\system volume information",
    r"\efi",
    r"\boot",
)
PROTECTED_FILENAMES = frozenset(
    {
        "bcd",
        "bootmgr",
        "ntuser.dat",
        "sam",
        "security",
        "software",
        "system",
        "pagefile.sys",
        "hiberfil.sys",
        "swapfile.sys",
    }
)
SENSITIVE_CONTENT_RE = re.compile(
    r"(?:BEGIN\s+(?:RSA|OPENSSH|EC|PGP)\s+PRIVATE\s+KEY|"
    r"sk-[A-Za-z0-9_-]{20,}|"
    r"ghp_[A-Za-z0-9]{20,}|"
    r"AKIA[0-9A-Z]{16}|"
    r"(?:password|secret|api_key)\s*[:=]\s*['\"]?[^\s'\"]{8,})",
    re.IGNORECASE,
)


@dataclass
class FSPermissionState:
    read: bool = True
    create_write: bool = True
    rename_move: bool = False
    execute: bool = False
    delete: bool = False
    authorized_roots: List[str] = None  # type: ignore[assignment]
    ask_before_external_sensitive: bool = True

    def __post_init__(self) -> None:
        if self.authorized_roots is None:
            home = Path.home()
            self.authorized_roots = [
                str(home / "Documents"),
                str(home / "Downloads"),
                str(home / "Desktop"),
            ]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "read": self.read,
            "create_write": self.create_write,
            "rename_move": self.rename_move,
            "execute": self.execute,
            "delete": self.delete,
            "authorized_roots": list(self.authorized_roots),
            "ask_before_external_sensitive": self.ask_before_external_sensitive,
        }


def is_protected_system_path(path: Path | str) -> bool:
    """Return True if path touches Windows OS, EFI, Boot, registry hives, or sensitive creds."""
    p = Path(path)
    try:
        resolved = str(p.expanduser().resolve(strict=False)).lower()
    except Exception:
        resolved = str(p).lower()

    norm = resolved.replace("/", "\\")
    if p.name.lower() in PROTECTED_FILENAMES:
        return True
    for pref in PROTECTED_SYSTEM_PREFIXES:
        if norm == pref or norm.startswith(pref + "\\") or pref in norm and pref.startswith("\\"):
            return True
    if "\\system32\\config" in norm or "\\windows\\system32" in norm:
        return True
    if is_sensitive_file(p):
        return True
    return False


def contains_sensitive_content(text: str) -> bool:
    return bool(SENSITIVE_CONTENT_RE.search(text or ""))


class FSPermissionManager:
    """SQLite-persisted 5-way filesystem permission manager."""

    def __init__(self, db_path: Optional[Path | str] = None) -> None:
        self._db_path = Path(db_path) if db_path else (get_config_dir() / "stewpid_permissions.db")
        self._db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self._db_path), timeout=10.0)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_schema(self) -> None:
        import json

        with self._lock, self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS fs_permissions (
                    id INTEGER PRIMARY KEY CHECK (id = 1),
                    read_ok INTEGER NOT NULL,
                    create_write_ok INTEGER NOT NULL,
                    rename_move_ok INTEGER NOT NULL,
                    execute_ok INTEGER NOT NULL,
                    delete_ok INTEGER NOT NULL,
                    authorized_roots_json TEXT NOT NULL,
                    ask_external_sensitive INTEGER NOT NULL DEFAULT 1,
                    updated_at REAL NOT NULL
                )
                """
            )
            row = conn.execute("SELECT id FROM fs_permissions WHERE id=1").fetchone()
            if row is None:
                defaults = FSPermissionState()
                conn.execute(
                    """
                    INSERT INTO fs_permissions (
                        id, read_ok, create_write_ok, rename_move_ok, execute_ok, delete_ok,
                        authorized_roots_json, ask_external_sensitive, updated_at
                    ) VALUES (1, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        int(defaults.read),
                        int(defaults.create_write),
                        int(defaults.rename_move),
                        int(defaults.execute),
                        int(defaults.delete),
                        json.dumps(defaults.authorized_roots),
                        int(defaults.ask_before_external_sensitive),
                        time.time(),
                    ),
                )
            conn.commit()

    def get_state(self) -> FSPermissionState:
        import json

        with self._lock, self._connect() as conn:
            r = conn.execute("SELECT * FROM fs_permissions WHERE id=1").fetchone()
        if r is None:
            return FSPermissionState()
        return FSPermissionState(
            read=bool(r["read_ok"]),
            create_write=bool(r["create_write_ok"]),
            rename_move=bool(r["rename_move_ok"]),
            execute=bool(r["execute_ok"]),
            delete=bool(r["delete_ok"]),
            authorized_roots=json.loads(r["authorized_roots_json"]),
            ask_before_external_sensitive=bool(r["ask_external_sensitive"]),
        )

    def update_state(self, patch: Dict[str, Any]) -> FSPermissionState:
        import json

        cur = self.get_state()
        if "read" in patch:
            cur.read = bool(patch["read"])
        if "create_write" in patch:
            cur.create_write = bool(patch["create_write"])
        if "rename_move" in patch:
            cur.rename_move = bool(patch["rename_move"])
        if "execute" in patch:
            cur.execute = bool(patch["execute"])
        if "delete" in patch:
            cur.delete = bool(patch["delete"])
        if "ask_before_external_sensitive" in patch:
            cur.ask_before_external_sensitive = bool(patch["ask_before_external_sensitive"])
        if "authorized_roots" in patch and isinstance(patch["authorized_roots"], list):
            cleaned = [str(Path(str(p)).expanduser()) for p in patch["authorized_roots"] if str(p).strip()]
            if cleaned:
                cur.authorized_roots = cleaned

        with self._lock, self._connect() as conn:
            conn.execute(
                """
                UPDATE fs_permissions
                SET read_ok=?, create_write_ok=?, rename_move_ok=?, execute_ok=?, delete_ok=?,
                    authorized_roots_json=?, ask_external_sensitive=?, updated_at=?
                WHERE id=1
                """,
                (
                    int(cur.read),
                    int(cur.create_write),
                    int(cur.rename_move),
                    int(cur.execute),
                    int(cur.delete),
                    json.dumps(cur.authorized_roots),
                    int(cur.ask_before_external_sensitive),
                    time.time(),
                ),
            )
            conn.commit()
        return cur

    def check_access(
        self,
        path: Path | str,
        operation: str,
        *,
        confirmed: bool = False,
    ) -> Dict[str, Any]:
        """Validate 5-way permission, authorized roots, OS protection & destructive confirmation."""
        if is_protected_system_path(path):
            return {
                "allowed": False,
                "requires_confirmation": True,
                "requires_uac": True,
                "reason": f"Protected Windows/system/credential path blocked: {path}",
            }

        st = self.get_state()
        op_map = {
            "read": st.read,
            "create_write": st.create_write,
            "rename_move": st.rename_move,
            "execute": st.execute,
            "delete": st.delete,
        }
        if operation not in op_map or not op_map[operation]:
            return {
                "allowed": False,
                "requires_confirmation": False,
                "requires_uac": False,
                "reason": f"Filesystem '{operation}' permission is disabled in Stewpid Permission Centre.",
            }

        try:
            target = Path(path).expanduser().resolve(strict=False)
        except Exception:
            target = Path(path)

        in_roots = False
        for root_str in st.authorized_roots:
            root = Path(root_str).expanduser().resolve(strict=False)
            if target == root or target.is_relative_to(root):
                in_roots = True
                break
        if not in_roots:
            return {
                "allowed": False,
                "requires_confirmation": True,
                "requires_uac": False,
                "reason": f"Path '{path}' is outside authorized folders ({', '.join(st.authorized_roots)}).",
            }

        if operation in {"delete", "execute"} and not confirmed:
            return {
                "allowed": False,
                "requires_confirmation": True,
                "requires_uac": False,
                "reason": f"Explicit confirmation required before '{operation}' on '{path}'.",
            }

        return {"allowed": True, "requires_confirmation": False, "requires_uac": False, "reason": ""}


_GLOBAL_FS_PERMS: Optional[FSPermissionManager] = None
_FS_LOCK = threading.Lock()


def get_fs_permission_manager() -> FSPermissionManager:
    global _GLOBAL_FS_PERMS
    with _FS_LOCK:
        if _GLOBAL_FS_PERMS is None:
            _GLOBAL_FS_PERMS = FSPermissionManager()
        return _GLOBAL_FS_PERMS


__all__ = [
    "FSPermissionManager",
    "FSPermissionState",
    "contains_sensitive_content",
    "get_fs_permission_manager",
    "is_protected_system_path",
]
