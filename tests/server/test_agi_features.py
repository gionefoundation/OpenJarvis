"""Tests for AGI features: photo_curate, SOP learn_from_trace, /v1/sops, shell_exec, and intent routing."""

from __future__ import annotations

import json
import struct
import sys
import zlib
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from fastapi.testclient import TestClient

from openjarvis.core.events import EventBus
from openjarvis.learning.routing.intent import (
    PredictiveIntentClassifier,
    select_omniroute_model,
)
from openjarvis.learning.sop_engine import SOPEngine
from openjarvis.server import stewpid_routes
from openjarvis.server.app import create_app
from openjarvis.tools.photo_curate import photo_curate
from openjarvis.tools.shell_exec import ShellExecTool
from openjarvis.traces.token_audit import filter_tool_names_for_intent


def _write_rgb_png(path: Path, img: np.ndarray) -> None:
    """Write an 8-bit RGB numpy array (H, W, 3) as a valid PNG without external deps."""
    height, width, _ = img.shape
    raw_rows = b"".join(b"\x00" + img[y].tobytes() for y in range(height))
    compressed = zlib.compress(raw_rows)

    def _chunk(tag: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(tag + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", crc)

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    png_bytes = (
        b"\x89PNG\r\n\x1a\n"
        + _chunk(b"IHDR", ihdr)
        + _chunk(b"IDAT", compressed)
        + _chunk(b"IEND", b"")
    )
    path.write_bytes(png_bytes)


def _make_scene_images(folder: Path) -> None:
    """Create 2 distinct scenes (opposite horizontal gradients) with 1 sharp and 1 flat/blurry image each."""
    h, w = 36, 36
    x = np.linspace(0.0, 1.0, w, dtype=np.float32)[None, :]
    y = np.arange(h, dtype=np.float32)[:, None]

    # Scene 1: left-to-right bright ramp; sharp has high-frequency checkerboard detail
    ramp_lr = np.repeat(x * 200.0 + 20.0, h, axis=0)
    hf = (((y // 2) + (np.arange(w)[None, :] // 2)) % 2) * 50.0
    s1_sharp = np.clip(ramp_lr + hf - 25.0, 0, 255).astype(np.uint8)
    s1_blur = np.clip(ramp_lr, 0, 255).astype(np.uint8)
    _write_rgb_png(folder / "scene1_sharp.png", np.stack([s1_sharp] * 3, axis=-1))
    _write_rgb_png(folder / "scene1_blur.png", np.stack([s1_blur] * 3, axis=-1))

    # Scene 2: right-to-left bright ramp (opposite horizontal gradient -> ~64-bit dHash distance)
    ramp_rl = np.repeat((1.0 - x) * 200.0 + 20.0, h, axis=0)
    s2_sharp = np.clip(ramp_rl + hf - 25.0, 0, 255).astype(np.uint8)
    s2_blur = np.clip(ramp_rl, 0, 255).astype(np.uint8)
    _write_rgb_png(folder / "scene2_sharp.png", np.stack([s2_sharp] * 3, axis=-1))
    _write_rgb_png(folder / "scene2_blur.png", np.stack([s2_blur] * 3, axis=-1))


def test_photo_curate_dry_run_and_clustering(tmp_path: Path) -> None:
    _make_scene_images(tmp_path)

    dry_res = photo_curate(str(tmp_path), dry_run=True, compress=False, max_per_scene=1)
    assert dry_res["success"] is True
    assert dry_res["dry_run"] is True
    assert dry_res["total_photos"] == 4
    assert dry_res["scenes_count"] == 2
    assert dry_res["kept_count"] == 2
    assert dry_res["review_count"] == 2
    assert set(dry_res["kept"]) == {"scene1_sharp.png", "scene2_sharp.png"}
    assert set(dry_res["review_deletable"]) == {"scene1_blur.png", "scene2_blur.png"}
    assert dry_res["moved"] == []
    assert not (tmp_path / "03_Deletable_Review").exists()

    # Non-dry-run moves weaker shots to 03_Deletable_Review/
    apply_res = photo_curate(str(tmp_path), dry_run=False, compress=False, max_per_scene=1)
    assert apply_res["success"] is True
    assert apply_res["dry_run"] is False
    assert len(apply_res["moved"]) == 2
    assert (tmp_path / "scene1_sharp.png").exists()
    assert (tmp_path / "scene2_sharp.png").exists()
    assert (tmp_path / "03_Deletable_Review" / "scene1_blur.png").exists()
    assert (tmp_path / "03_Deletable_Review" / "scene2_blur.png").exists()


def test_sop_engine_learn_from_trace_and_endpoints(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    engine = SOPEngine(db_path=tmp_path / "sop_test.db")
    initial_count = len(engine.list_sops())

    # Failure or single-step trace should not create an SOP
    assert (
        engine.learn_from_trace(
            "run one tool",
            [{"name": "list_directory", "arguments": {"path": "D:/Pics"}}],
            success=True,
        )
        is None
    )
    assert (
        engine.learn_from_trace(
            "failed multi step",
            [
                {"name": "list_directory", "arguments": {"path": "D:/Pics"}},
                {"name": "photo_curate", "arguments": {"folder_path": "D:/Pics"}},
            ],
            success=False,
        )
        is None
    )

    # Multi-step successful trace learns parameterized SOP
    trace = [
        {"name": "list_directory", "arguments": {"path": "D:/Pics"}},
        {"name": "photo_curate", "arguments": json.dumps({"folder_path": "D:/Pics", "dry_run": True})},
    ]
    sop_id = engine.learn_from_trace("curate blurry photos in D:/Pics", trace, success=True)
    assert sop_id is not None

    # Reinforce same trace
    sop_id_2 = engine.learn_from_trace("curate blurry photos in D:/Pics", trace, success=True)
    assert sop_id_2 == sop_id

    sops = engine.list_sops()
    assert len(sops) == initial_count + 1
    learned = next(s for s in sops if s["id"] == sop_id or s["name"] == sop_id)
    assert learned["success_count"] == 2
    assert "path" in learned["parameters"]
    assert "folder_path" in learned["parameters"]

    # Wire isolated SOPEngine into /v1/sops routes
    monkeypatch.setattr(stewpid_routes, "get_sop_engine", lambda: engine)

    class _DummyEngine:
        engine_id = "vllm"
        is_cloud = False

        def health(self):
            return True

        def list_models(self):
            return ["fast-completion"]

        def generate(self, messages, *, model="", **kwargs):
            return {"content": "ok", "usage": {"prompt_tokens": 1, "completion_tokens": 1}}

    app = create_app(_DummyEngine(), "fast-completion", bus=EventBus())
    client = TestClient(app)

    resp_list = client.get("/v1/sops")
    assert resp_list.status_code == 200
    body = resp_list.json()
    assert body["count"] == initial_count + 1
    assert any(s["id"] == sop_id or s["name"] == sop_id for s in body["sops"])

    resp_del = client.delete(f"/v1/sops/{learned['name']}")
    assert resp_del.status_code == 200
    assert resp_del.json()["deleted"] is True

    resp_del_missing = client.delete(f"/v1/sops/{learned['name']}")
    assert resp_del_missing.status_code == 404
    assert all(s["id"] != sop_id for s in engine.list_sops())


def test_shell_exec_safety_and_execution(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    tool = ShellExecTool()

    # Empty command rejected
    empty_res = tool.execute(command="")
    assert empty_res.success is False

    # Non-existent working_dir rejected
    bad_wd = tool.execute(command="echo hi", working_dir=str(tmp_path / "missing_dir"))
    assert bad_wd.success is False
    assert "does not exist" in bad_wd.content

    # Normal execution works
    ok_res = tool.execute(command="echo hello_agi", working_dir=str(tmp_path))
    assert ok_res.success is True
    assert "hello_agi" in ok_res.content
    assert ok_res.metadata["returncode"] == 0

    # Sanitized environment strips arbitrary host env vars unless passed through
    monkeypatch.setenv("OPENJARVIS_TEST_SECRET", "s3cr3t_val")
    cmd = f'"{sys.executable}" -c "import os; print(os.environ.get(\'OPENJARVIS_TEST_SECRET\', \'MISSING\'))"'
    sanitized_res = tool.execute(command=cmd, working_dir=str(tmp_path))
    assert sanitized_res.success is True
    assert "MISSING" in sanitized_res.content
    assert "s3cr3t_val" not in sanitized_res.content


def test_intent_routing_and_tool_filtering_for_new_tools() -> None:
    clf = PredictiveIntentClassifier()
    tools = [
        SimpleNamespace(spec=SimpleNamespace(name=name))
        for name in (
            "photo_curate",
            "shell_exec",
            "schedule_task",
            "list_scheduled_tasks",
            "agent_spawn",
            "agent_list",
            "file_read",
            "list_directory",
        )
    ]

    cases = [
        ("curate blurry photos in D:/Pics", "photo_curate", {"photo_curate", "list_directory"}),
        ("run powershell command dir", "shell_exec", {"shell_exec", "file_read", "list_directory"}),
        ("schedule a recurring task every morning", "scheduler", {"schedule_task", "list_scheduled_tasks"}),
        ("spawn a subagent for research", "subagent", {"agent_spawn", "agent_list"}),
    ]

    for prompt, expected_intent, expected_subset in cases:
        pred = clf.classify(prompt)
        assert pred.intent == expected_intent
        assert pred.route_mode == "agent_tools"
        assert select_omniroute_model(pred, "auto") == "fast-completion"

        filtered = filter_tool_names_for_intent(pred.intent, pred.route_mode, tools)
        assert filtered == expected_subset

    # Greeting / pure chat gets zero tools
    greeting_pred = clf.classify("hello")
    assert filter_tool_names_for_intent(greeting_pred.intent, greeting_pred.route_mode, tools) == set()
