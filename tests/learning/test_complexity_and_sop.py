"""Tests for Nadir-compatible Complexity Classifiers + Benchmark + SOP Engine."""

from __future__ import annotations

from openjarvis.learning.routing.complexity import (
    NadirCompatibleClassifier,
    ProbabilisticComplexityClassifier,
    benchmark_complexity_classifiers,
)
from openjarvis.learning.sop_engine import SOPEngine


def test_probabilistic_and_nadir_classifiers_probabilities_and_speed() -> None:
    prob = ProbabilisticComplexityClassifier()
    nadir = NadirCompatibleClassifier()

    for clf in (prob, nadir):
        simple = clf.predict("hi")
        assert simple.tier == "simple"
        assert abs(sum(simple.probabilities.values()) - 1.0) < 0.02
        assert simple.latency_ms < 25.0

        comp = clf.predict(
            "1. Design the distributed architecture.\n"
            "2. Analyze trade-offs between Raft and Paxos.\n"
            "3. Write def consensus_step(): pass and prove safety."
        )
        assert comp.tier == "complex"
        assert comp.probabilities["complex"] > comp.probabilities["simple"]

        vis = clf.predict("What is wrong in this UI?", has_images=True)
        assert vis.tier in {"medium", "complex"}


def test_complexity_classifier_benchmark_runs_cleanly() -> None:
    dataset = [
        ("hi", "simple"),
        ("pause youtube", "simple"),
        ("explain how HTTP keepalive works briefly", "medium"),
        ("create a summary of this markdown file", "medium"),
        (
            "1. Debug this python asyncio deadlock.\n"
            "2. Analyze trade-offs of semaphore vs queue.\n"
            "3. Refactor def serve(): pass and compute p95 latency.",
            "complex",
        ),
    ]
    report = benchmark_complexity_classifiers(dataset)
    assert set(report.keys()) == {"deterministic_rules", "probabilistic_classifier", "nadir_compatible"}
    for method_stats in report.values():
        assert method_stats["avg_ms"] < 25.0
        assert method_stats["accuracy"] >= 0.6


def test_sop_engine_match_clarification_learning_and_outcomes(tmp_path) -> None:
    engine = SOPEngine(db_path=tmp_path / "learn.db")
    # Missing query triggers slot clarification rather than guessing or burning LLM tokens
    clar = engine.match(intent="youtube_play", user_text="play on youtube", entities={"query": ""})
    assert clar.needs_clarification is True
    assert "song" in clar.clarification_prompt.lower()

    ok = engine.match(
        intent="youtube_play",
        user_text="play Kesariya on youtube",
        entities={"query": "Kesariya", "profile": "gyan"},
    )
    assert ok.matched is True
    assert not ok.needs_clarification
    assert ok.workflow is not None

    wf_id = engine.learn_workflow(
        name="custom_git_status",
        intent="terminal_op",
        trigger_regex=r"git\s+status",
        parameters=["repo"],
        actions=[{"tool": "shell_exec", "args": {"command": "git status"}}],
    )
    assert wf_id.startswith("sop-")
    engine.record_outcome("custom_git_status", success=True)
    wfs = {w.name: w for w in engine.list_workflows()}
    assert wfs["custom_git_status"].success_count == 2
