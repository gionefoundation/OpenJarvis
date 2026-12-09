"""Full permission-gated filesystem management tool for Stewpid."""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path
from typing import Any

from openjarvis.core.registry import ToolRegistry
from openjarvis.core.types import ToolResult
from openjarvis.security.fs_permissions import (
    contains_sensitive_content,
    get_fs_permission_manager,
)
from openjarvis.tools._stubs import BaseTool, ToolSpec


@ToolRegistry.register("fs_manage")
class FSManageTool(BaseTool):
    """Read, create/write, rename/move, list, execute, or delete user-authorized files."""

    tool_id = "fs_manage"

    @property
    def spec(self) -> ToolSpec:
        return ToolSpec(
            name="fs_manage",
            description=(
                "Manage user-authorized files with granular permissions "
                "(read, list, create_write, rename_move, delete, execute). "
                "Protected OS/EFI/boot/registry/credential paths are blocked."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "operation": {
                        "type": "string",
                        "enum": ["read", "list", "create_write", "rename_move", "delete", "execute"],
                    },
                    "path": {"type": "string", "description": "Target file or directory path."},
                    "destination": {"type": "string", "description": "Destination path for rename_move."},
                    "content": {"type": "string", "description": "Text content for create_write."},
                    "confirmed": {"type": "boolean", "description": "User confirmation for delete/execute.", "default": False},
                },
                "required": ["operation", "path"],
            },
            category="filesystem",
        )

    def execute(self, **params: Any) -> ToolResult:
        op = str(params.get("operation", "")).strip().lower()
        raw_path = str(params.get("path", "")).strip()
        if not raw_path:
            return ToolResult(tool_name="fs_manage", content="Missing path.", success=False)

        mgr = get_fs_permission_manager()
        perm_key = "read" if op == "list" else op
        check = mgr.check_access(raw_path, perm_key, confirmed=bool(params.get("confirmed", False)))
        if not check["allowed"]:
            return ToolResult(tool_name="fs_manage", content=check["reason"], success=False)

        p = Path(raw_path).expanduser()
        if op == "list":
            if not p.exists() or not p.is_dir():
                return ToolResult(tool_name="fs_manage", content=f"Directory not found: {p}", success=False)
            entries = []
            for item in sorted(p.iterdir(), key=lambda x: (not x.is_dir(), x.name.lower()))[:200]:
                entries.append(f"{'[DIR] ' if item.is_dir() else ''}{item.name}")
            return ToolResult(tool_name="fs_manage", content="\n".join(entries) or "(empty directory)", success=True)

        if op == "read":
            if not p.exists() or not p.is_file():
                return ToolResult(tool_name="fs_manage", content=f"File not found: {p}", success=False)
            text = p.read_text(encoding="utf-8", errors="replace")[:32_000]
            if mgr.get_state().ask_before_external_sensitive and contains_sensitive_content(text):
                return ToolResult(
                    tool_name="fs_manage",
                    content=(
                        f"SENSITIVE CONTENT DETECTED in {p}. Stopped before returning raw secret/PII "
                        "to an external model. Ask the user for explicit confirmation to inspect locally."
                    ),
                    success=False,
                )
            return ToolResult(tool_name="fs_manage", content=text, success=True)

        if op == "create_write":
            content = str(params.get("content", ""))
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(content, encoding="utf-8")
            return ToolResult(tool_name="fs_manage", content=f"Wrote {len(content)} chars to {p}", success=True)

        if op == "rename_move":
            dest_raw = str(params.get("destination", "")).strip()
            if not dest_raw:
                return ToolResult(tool_name="fs_manage", content="Missing destination path.", success=False)
            dest_check = mgr.check_access(dest_raw, "rename_move", confirmed=True)
            if not dest_check["allowed"]:
                return ToolResult(tool_name="fs_manage", content=dest_check["reason"], success=False)
            dest = Path(dest_raw).expanduser()
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(p), str(dest))
            return ToolResult(tool_name="fs_manage", content=f"Moved {p} -> {dest}", success=True)

        if op == "delete":
            if not p.exists():
                return ToolResult(tool_name="fs_manage", content=f"Not found: {p}", success=False)
            if p.is_dir():
                shutil.rmtree(p)
            else:
                p.unlink()
            return ToolResult(tool_name="fs_manage", content=f"Deleted {p}", success=True)

        if op == "execute":
            if not p.exists() or not p.is_file():
                return ToolResult(tool_name="fs_manage", content=f"Executable not found: {p}", success=False)
            res = subprocess.run(
                [str(p)],
                cwd=str(p.parent),
                capture_output=True,
                text=True,
                timeout=30,
                shell=False,
            )
            out = (res.stdout or "") + (f"\nSTDERR:\n{res.stderr}" if res.stderr else "")
            return ToolResult(
                tool_name="fs_manage",
                content=f"Exit {res.returncode}\n{out[:4000]}",
                success=(res.returncode == 0),
            )

        return ToolResult(tool_name="fs_manage", content=f"Unsupported operation: {op}", success=False)


__all__ = ["FSManageTool"]
