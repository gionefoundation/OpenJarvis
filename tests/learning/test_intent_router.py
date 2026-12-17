"""Tests for PredictiveIntentClassifier and OmniRoute smart model selection."""

from __future__ import annotations

from openjarvis.learning.routing.intent import (
    DETERMINISTIC_THRESHOLD,
    PredictiveIntentClassifier,
    select_omniroute_model,
)


def test_greetings_route_to_fast_llm() -> None:
    clf = PredictiveIntentClassifier()
    for text in ("hi", "hello", "Hey Stewpid", "namaste", "kaise ho bhai"):
        pred = clf.classify(text, requested_model="coding combo")
        assert pred.intent == "greeting"
        assert pred.confidence >= DETERMINISTIC_THRESHOLD
        assert pred.route_mode == "fast_llm"
        assert select_omniroute_model(pred, "coding combo") == "fast-completion"
        assert pred.latency_ms < 50.0


def test_youtube_play_intent_and_entity_extraction() -> None:
    clf = PredictiveIntentClassifier()
    pred = clf.classify("play Tum Hi Ho song on youtube in stewpid profile", requested_model="coding combo")
    assert pred.intent == "youtube_play"
    assert pred.confidence >= DETERMINISTIC_THRESHOLD
    assert pred.route_mode == "deterministic_fast_path"
    assert pred.entities["profile"] == "stewpid"
    assert "tum hi ho" in pred.entities["query"].lower()

    pred_hi = clf.classify("youtube pe hanuman chalisa chala do", requested_model="coding combo")
    assert pred_hi.intent == "youtube_play"
    assert pred_hi.route_mode == "deterministic_fast_path"
    assert "hanuman chalisa" in pred_hi.entities["query"].lower()

    pred_compound = clf.classify(
        "iopen youtube.com on gyan-personal profile on brave and playkalyug me siddh ho dev tumhe",
        requested_model="auto",
    )
    assert pred_compound.intent == "youtube_play"
    assert pred_compound.route_mode == "deterministic_fast_path"
    assert pred_compound.entities["profile"] == "gyan"
    assert pred_compound.entities["query"] == "kalyug me siddh ho dev tumhe"


def test_youtube_control_intents() -> None:
    clf = PredictiveIntentClassifier()
    cases = [
        ("pause youtube", "pause"),
        ("stop youtube please", "pause"),
        ("unmute youtube", "unmute"),
        ("mute song", "mute"),
        ("youtube status", "status"),
        ("next song on youtube", "next"),
    ]
    for prompt, expected_ctrl in cases:
        pred = clf.classify(prompt)
        assert pred.intent == "youtube_control", prompt
        assert pred.entities["control"] == expected_ctrl, prompt
        assert pred.route_mode == "deterministic_fast_path", prompt


def test_brave_open_url_and_list_tabs() -> None:
    clf = PredictiveIntentClassifier()
    p_url = clf.classify("open github.com in brave")
    assert p_url.intent == "brave_open_url"
    assert p_url.entities["url"] == "https://github.com"
    assert p_url.route_mode == "deterministic_fast_path"

    p_tabs = clf.classify("list brave tabs")
    assert p_tabs.intent == "brave_list_tabs"
    assert p_tabs.route_mode == "deterministic_fast_path"


def test_negative_and_howto_prompts_do_not_trigger_fast_path() -> None:
    clf = PredictiveIntentClassifier()
    for prompt in (
        "how do I play youtube video using python?",
        "don't pause youtube",
        "pause youtube and then explain how UIAutomation works in C#",
    ):
        pred = clf.classify(prompt, requested_model="coding combo")
        assert pred.route_mode != "deterministic_fast_path", prompt


def test_omniroute_model_routing_downgrades_default_coding_combo_for_simple_qa() -> None:
    clf = PredictiveIntentClassifier()
    qa = clf.classify("What is the capital of Japan?", requested_model="coding combo")
    assert qa.route_mode == "fast_llm"
    assert select_omniroute_model(qa, "coding combo") == "fast-completion"

    code = clf.classify("Fix this Python traceback and refactor routes.py", requested_model="coding combo")
    assert code.intent == "coding"
    assert select_omniroute_model(code, "coding combo") == "codex/gpt-5.6-terra-high"

    explicit = clf.classify("What is 2+2?", requested_model="codex/gpt-5.6-terra-high")
    assert select_omniroute_model(explicit, "codex/gpt-5.6-terra-high") == "codex/gpt-5.6-terra-high"


def test_hinglish_youtube_verbs_and_empty_query_clarification() -> None:
    clf = PredictiveIntentClassifier()

    specific = clf.classify("youtube pe hanuman chalisa chalao", requested_model="auto")
    assert specific.intent == "youtube_play"
    assert specific.route_mode == "deterministic_fast_path"
    assert specific.entities.get("query") == "hanuman chalisa"

    for generic in ("browser pe youtube pe gana bajao", "play a song on youtube"):
        pred = clf.classify(generic, requested_model="auto")
        assert pred.intent == "youtube_play"
        assert pred.entities.get("query") == ""
        assert "empty_query" in pred.uncertainty_reasons
        assert pred.route_mode != "deterministic_fast_path"
