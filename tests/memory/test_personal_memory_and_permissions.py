"""Tests for PersonalMemoryStore, BrowserPermissionManager, FSPermissionManager, and FSManageTool."""

from __future__ import annotations

from openjarvis.memory.personal_memory import PersonalMemoryStore
from openjarvis.security.fs_permissions import FSPermissionManager, is_protected_system_path
from openjarvis.server.browser_permissions import BrowserPermissionManager, scrub_browser_secrets
from openjarvis.tools.fs_manage import FSManageTool


def test_personal_memory_dedup_fts_budget_and_secret_scrubbing(tmp_path) -> None:
    store = PersonalMemoryStore(db_path=tmp_path / "mem.db")
    r1 = store.remember("Always use Brave Gyan- Personal profile", category="preferences", user_scope="gyan")
    r2 = store.remember("  always use   Brave Gyan- Personal profile  ", category="preferences", user_scope="gyan")
    assert r1["stored"] is True and r1["deduplicated"] is False
    assert r2["stored"] is True and r2["deduplicated"] is True

    sec = store.remember("My token is sk-1234567890abcdefghijklmnop", category="facts")
    assert sec["redacted"] is True
    items = store.retrieve("Brave Gyan", user_scope="gyan", max_tokens=200)
    assert any("Gyan- Personal" in it["content"] for it in items)
    assert not any("sk-1234567890" in it["content"] for it in items)


def test_browser_permission_manager_connect_revoke_and_scrub(tmp_path) -> None:
    mgr = BrowserPermissionManager(db_path=tmp_path / "perms.db")
    conn = mgr.connect_tab(title="GitHub Dashboard", url="https://github.com/open-jarvis", grant_interact=True, grant_form_fill=False)
    assert conn["domain"] == "github.com"

    ok_read, _ = mgr.check_action_allowed("https://github.com/open-jarvis", "read")
    ok_form, reason = mgr.check_action_allowed("https://github.com/open-jarvis", "form_fill")
    assert ok_read is True
    assert ok_form is False and "Form input permission" in reason

    mgr.revoke_domain("github.com")
    ok_after, _ = mgr.check_action_allowed("github.com", "interact")
    assert ok_after is False
    assert "[REDACTED_BROWSER_CREDENTIAL]" in scrub_browser_secrets("Cookie: sessionid=secret123456")


def test_fs_permissions_protection_and_5way_controls(tmp_path, monkeypatch) -> None:
    assert is_protected_system_path(r"C:\Windows\System32\drivers\etc\hosts") is True
    assert is_protected_system_path(r"C:\Boot\BCD") is True
    assert is_protected_system_path(tmp_path / ".env") is True

    mgr = FSPermissionManager(db_path=tmp_path / "fs.db")
    work = tmp_path / "work"
    work.mkdir()
    mgr.update_state(
        {
            "authorized_roots": [str(work)],
            "read": True,
            "create_write": True,
            "rename_move": True,
            "execute": False,
            "delete": True,
        }
    )
    monkeypatch.setattr("openjarvis.tools.fs_manage.get_fs_permission_manager", lambda: mgr)

    tool = FSManageTool()
    # Protected / outside root denied
    bad = tool.execute(operation="read", path=r"C:\Windows\System32\cmd.exe")
    assert bad.success is False

    # Create + Read + Rename + Confirm Delete lifecycle
    f1 = work / "hello.txt"
    w = tool.execute(operation="create_write", path=str(f1), content="hello stewpid")
    assert w.success is True
    rd = tool.execute(operation="read", path=str(f1))
    assert rd.success is True and rd.content == "hello stewpid"

    f2 = work / "moved.txt"
    mv = tool.execute(operation="rename_move", path=str(f1), destination=str(f2))
    assert mv.success is True and f2.exists()

    # Delete requires confirmed=True
    d_unconf = tool.execute(operation="delete", path=str(f2), confirmed=False)
    assert d_unconf.success is False
    d_conf = tool.execute(operation="delete", path=str(f2), confirmed=True)
    assert d_conf.success is True and not f2.exists()
