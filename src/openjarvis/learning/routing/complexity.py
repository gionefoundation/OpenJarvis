"""Query complexity analyzer — scores queries and suggests token budgets.

Produces a numeric complexity score (0.0–1.0) and a suggested
``max_tokens`` budget based on query characteristics such as length,
domain signals (code, math, multi-step reasoning), and whether the
target model is a thinking model that needs extra headroom.
"""

from __future__ import annotations

import math
import re
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from openjarvis.core.types import RoutingContext
from openjarvis.learning._stubs import QueryAnalyzer

# ---------------------------------------------------------------------------
# Signal patterns
# ---------------------------------------------------------------------------

_CODE_PATTERNS = re.compile(
    r"```|`[^`]+`|\bdef\s|\bclass\s|\bimport\s|\bfunction\s|\bconst\s|\bvar\s|\blet\s|"
    r"\bif\s*\(|->|=>|\{\s*\}|\bfor\s+\w+\s+in\s|#include|System\.out",
    re.IGNORECASE,
)
_MATH_PATTERNS = re.compile(
    r"\bsolve\b|\bintegral\b|\bequation\b|\bproof\b|\bderivative\b|\bmatrix\b|"
    r"\btheorem\b|\bcalculate\b|\bcompute\b|\bsigma\b|\bsum\b|\blimit\b|\bprobability\b",
    re.IGNORECASE,
)
_REASONING_PATTERNS = re.compile(
    r"\bexplain\b|\banalyze\b|\bcompare\b|\bwhy\b"
    r"|\bstep[- ]by[- ]step\b|\breason\b|\bthink\b"
    r"|\bpros\s+and\s+cons\b|\btrade-?\s*offs?\b|\bevaluate\b",
    re.IGNORECASE,
)
_MULTI_STEP_PATTERNS = re.compile(
    r"\bstep\s*\d"
    r"|\b(?:and\s+also|additionally|furthermore)\b"
    r"|\b\d+\.\s",
    re.IGNORECASE | re.DOTALL,
)
_CREATIVE_PATTERNS = re.compile(
    r"\bcreate\b|\bdesign\b|\bdraft\b|\bcompose\b",
    re.IGNORECASE,
)
_MULTI_STEP_PAIRS = (
    (re.compile(r"\bthen\b", re.IGNORECASE), re.compile(r"\bthen\b", re.IGNORECASE)),
    (re.compile(r"\bfirst\b", re.IGNORECASE), re.compile(r"\bnext\b", re.IGNORECASE)),
)
_CREATIVE_PAIRS = (
    (
        re.compile(r"\bwrite\b", re.IGNORECASE),
        re.compile(r"\b(?:essay|story|article|report|poem)\b", re.IGNORECASE),
    ),
    (
        re.compile(r"\bgenerate\b", re.IGNORECASE),
        re.compile(r"\b(?:code|script|program)\b", re.IGNORECASE),
    ),
)

# Models known to use internal chain-of-thought that consumes output tokens.
_THINKING_MODEL_PATTERNS = re.compile(
    r"qwen3\.5|qwq|deepseek-r1|o1-|o3-|o4-", re.IGNORECASE
)

# ---------------------------------------------------------------------------
# Token budget tiers
# ---------------------------------------------------------------------------

_TOKEN_TIERS = {
    "trivial": 1024,  # greetings, yes/no, factoid lookups
    "simple": 2048,  # short answers, definitions
    "moderate": 4096,  # explanations, summaries
    "complex": 8192,  # analysis, code generation, multi-step
    "very_complex": 16384,  # long-form, multi-part reasoning
}

# Thinking models need extra headroom for internal chain-of-thought.
_THINKING_TOKEN_MULTIPLIER = 2


# ---------------------------------------------------------------------------
# Complexity scoring
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ComplexityResult:
    """Output of the complexity analysis."""

    score: float  # 0.0–1.0
    tier: str
    suggested_max_tokens: int
    signals: dict


def _count_questions(query: str) -> int:
    """Count the number of question marks in the query."""
    return query.count("?")


def _count_sub_tasks(query: str) -> int:
    """Estimate the number of sub-tasks or enumerated items."""
    numbered = len(re.findall(r"^\s*\d+[.)]\s", query, re.MULTILINE))
    bulleted = len(re.findall(r"^\s*[-*]\s", query, re.MULTILINE))
    return numbered + bulleted


def _ordered_words(text: str, first: re.Pattern[str], second: re.Pattern[str]) -> bool:
    """Check word order without rescanning the suffix for each opening word."""
    opening = first.search(text)
    return opening is not None and second.search(text, opening.end()) is not None


def score_complexity(query: str) -> ComplexityResult:
    """Score a query's complexity from 0.0 (trivial) to 1.0 (very complex).

    The score is a weighted combination of independent signals, each
    contributing a fraction between 0 and 1.  Weights reflect how much
    each signal correlates with the amount of reasoning and output
    tokens a model will need.
    """
    signals: dict = {}
    score = 0.0

    # --- Length signal (0–0.20) ---
    length = len(query)
    if length < 20:
        length_score = 0.0
    elif length < 100:
        length_score = 0.3
    elif length < 300:
        length_score = 0.6
    elif length < 800:
        length_score = 0.8
    else:
        length_score = 1.0
    signals["length"] = length_score
    score += 0.20 * length_score

    # --- Domain signals (0–0.25) ---
    has_code = bool(_CODE_PATTERNS.search(query))
    has_math = bool(_MATH_PATTERNS.search(query))
    domain_score = 0.0
    if has_code:
        domain_score = max(domain_score, 0.7)
    if has_math:
        domain_score = max(domain_score, 0.8)
    if has_code and has_math:
        domain_score = 1.0
    signals["domain"] = domain_score
    signals["has_code"] = has_code
    signals["has_math"] = has_math
    score += 0.25 * domain_score

    # --- Reasoning signal (0–0.25) ---
    has_reasoning = bool(_REASONING_PATTERNS.search(query))
    has_multi_step = bool(_MULTI_STEP_PATTERNS.search(query)) or any(
        _ordered_words(query, first, second) for first, second in _MULTI_STEP_PAIRS
    )
    reasoning_score = 0.0
    if has_reasoning:
        reasoning_score = 0.6
    if has_multi_step:
        reasoning_score = max(reasoning_score, 0.8)
    if has_reasoning and has_multi_step:
        reasoning_score = 1.0
    signals["reasoning"] = reasoning_score
    signals["has_reasoning"] = has_reasoning
    signals["has_multi_step"] = has_multi_step
    score += 0.25 * reasoning_score

    # --- Question / sub-task count (0–0.15) ---
    n_questions = _count_questions(query)
    n_subtasks = _count_sub_tasks(query)
    multi_part = n_questions + n_subtasks
    if multi_part <= 1:
        multi_score = 0.0
    elif multi_part <= 3:
        multi_score = 0.5
    else:
        multi_score = 1.0
    signals["multi_part"] = multi_score
    signals["n_questions"] = n_questions
    signals["n_subtasks"] = n_subtasks
    score += 0.15 * multi_score

    # --- Creative / generative signal (0–0.15) ---
    has_creative = bool(_CREATIVE_PATTERNS.search(query)) or any(
        _ordered_words(line, first, second)
        for line in query.split("\n")
        for first, second in _CREATIVE_PAIRS
    )
    creative_score = 0.7 if has_creative else 0.0
    signals["creative"] = creative_score
    signals["has_creative"] = has_creative
    score += 0.15 * creative_score

    # Clamp
    score = max(0.0, min(1.0, score))

    # Map to tier
    if score < 0.15:
        tier = "trivial"
    elif score < 0.30:
        tier = "simple"
    elif score < 0.55:
        tier = "moderate"
    elif score < 0.80:
        tier = "complex"
    else:
        tier = "very_complex"

    suggested_max_tokens = _TOKEN_TIERS[tier]

    return ComplexityResult(
        score=round(score, 3),
        tier=tier,
        suggested_max_tokens=suggested_max_tokens,
        signals=signals,
    )


def is_thinking_model(model_name: str) -> bool:
    """Return True if the model is known to use internal chain-of-thought."""
    return bool(_THINKING_MODEL_PATTERNS.search(model_name))


def adjust_tokens_for_model(suggested: int, model_name: Optional[str] = None) -> int:
    """Multiply the token budget when the target is a thinking model."""
    if model_name and is_thinking_model(model_name):
        return suggested * _THINKING_TOKEN_MULTIPLIER
    return suggested


# ---------------------------------------------------------------------------
# QueryAnalyzer implementation
# ---------------------------------------------------------------------------


class ComplexityQueryAnalyzer(QueryAnalyzer):
    """Query analyzer that produces a complexity-aware RoutingContext.

    Drop-in replacement for ``DefaultQueryAnalyzer`` — adds
    ``complexity_score``, ``has_reasoning``, and ``suggested_max_tokens``
    to the returned ``RoutingContext``.
    """

    def analyze(self, query: str, **kwargs: object) -> RoutingContext:
        urgency = kwargs.get("urgency", 0.5)
        if not isinstance(urgency, (int, float)):
            urgency = 0.5
        model_name = kwargs.get("model")
        if not isinstance(model_name, str):
            model_name = None

        result = score_complexity(query)
        tokens = adjust_tokens_for_model(result.suggested_max_tokens, model_name)

        return RoutingContext(
            query=query,
            query_length=len(query),
            has_code=result.signals.get("has_code", False),
            has_math=result.signals.get("has_math", False),
            has_reasoning=result.signals.get("has_reasoning", False),
            urgency=float(urgency),
            complexity_score=result.score,
            suggested_max_tokens=tokens,
            metadata={"complexity_tier": result.tier, "signals": result.signals},
        )


@dataclass(frozen=True)
class ComplexityPrediction:
    """Calibrated probabilistic task complexity prediction (separate from intent)."""

    tier: str  # "simple" | "medium" | "complex"
    probabilities: Dict[str, float]  # {"simple": ..., "medium": ..., "complex": ...}
    confidence: float
    modifiers: Dict[str, bool]
    method: str
    latency_ms: float


class ProbabilisticComplexityClassifier:
    """Clean-room calibrated probabilistic complexity classifier (<0.5ms CPU, zero LLM)."""

    def predict(
        self,
        query: str,
        *,
        has_images: bool = False,
        history_turns: int = 0,
    ) -> ComplexityPrediction:
        t0 = time.perf_counter()
        text = (query or "").strip()
        n = len(text)
        has_code = bool(_CODE_PATTERNS.search(text))
        has_math = bool(_MATH_PATTERNS.search(text))
        has_reasoning = bool(_REASONING_PATTERNS.search(text))
        has_multi = bool(_MULTI_STEP_PATTERNS.search(text)) or _count_sub_tasks(text) > 1
        has_creative = bool(_CREATIVE_PATTERNS.search(text))
        questions = _count_questions(text)

        # Log-odds logits for [simple, medium, complex]
        l_simple = 2.4
        l_medium = 0.4
        l_complex = -1.6

        if n < 35 and not (has_code or has_math or has_reasoning or has_multi or has_images):
            l_simple += 2.8
        elif n < 120:
            l_simple -= 0.6
            l_medium += 2.0
        elif n < 350:
            l_simple -= 1.2
            l_medium += 1.2
            l_complex += 1.4
        else:
            l_simple -= 2.5
            l_complex += 3.2

        if has_code:
            l_simple -= 2.2
            l_medium += 1.0
            l_complex += 2.6
        if has_math:
            l_simple -= 2.0
            l_complex += 2.6
        if has_reasoning:
            l_simple -= 1.8
            l_medium += 1.2
            l_complex += 2.4
        if has_multi or questions >= 2:
            l_simple -= 2.5
            l_medium += 0.6
            l_complex += 3.0
        if has_code and (has_reasoning or has_multi):
            l_complex += 1.2
        if has_creative:
            l_medium += 1.2
        if has_images:
            l_simple -= 1.5
            l_medium += 1.5
            l_complex += 1.0
        if history_turns > 6:
            l_medium += 0.5
            l_complex += 0.6

        logits = {"simple": l_simple, "medium": l_medium, "complex": l_complex}
        m = max(logits.values())
        exps = {k: math.exp(v - m) for k, v in logits.items()}
        tot = sum(exps.values()) or 1.0
        probs = {k: round(v / tot, 4) for k, v in exps.items()}
        ordered = sorted(probs.items(), key=lambda kv: kv[1], reverse=True)
        tier, top_p = ordered[0]
        second_p = ordered[1][1]
        confidence = round(min(0.995, top_p * (0.85 + 0.15 * max(0.0, top_p - second_p))), 4)

        return ComplexityPrediction(
            tier=tier,
            probabilities=probs,
            confidence=confidence,
            modifiers={
                "has_code": has_code,
                "has_math": has_math,
                "has_reasoning": has_reasoning,
                "has_multi_step": has_multi,
                "has_images": has_images,
            },
            method="probabilistic_log_odds",
            latency_ms=round((time.perf_counter() - t0) * 1000.0, 4),
        )


class NadirCompatibleClassifier:
    """Apache-2.0 clean-room NadirClaw-compatible structural + centroid complexity scorer.

    NadirClaw is licensed under PolyForm Noncommercial, so zero NadirClaw code or
    weights are embedded. Instead, this reproduces its architectural interface:
    lightweight prototype similarity over structural lexical features + routing
    modifiers (tools, reasoning, vision, coding) with calibrated probabilities.
    """

    # Prototype vectors over [norm_len, code, math, reasoning, multi_step, creative, vision]
    _CENTROIDS = {
        "simple": [0.10, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        "medium": [0.40, 0.4, 0.1, 0.5, 0.3, 0.6, 0.4],
        "complex": [0.80, 0.8, 0.6, 0.9, 0.9, 0.5, 0.3],
    }

    def predict(
        self,
        query: str,
        *,
        has_images: bool = False,
        history_turns: int = 0,
    ) -> ComplexityPrediction:
        t0 = time.perf_counter()
        text = (query or "").strip()
        vec = [
            min(1.0, len(text) / 400.0),
            1.0 if _CODE_PATTERNS.search(text) else 0.0,
            1.0 if _MATH_PATTERNS.search(text) else 0.0,
            1.0 if _REASONING_PATTERNS.search(text) else 0.0,
            1.0 if (_MULTI_STEP_PATTERNS.search(text) or _count_sub_tasks(text) > 1) else 0.0,
            1.0 if _CREATIVE_PATTERNS.search(text) else 0.0,
            1.0 if has_images else 0.0,
        ]
        # Negative squared Euclidean distance -> temperature softmax
        logits: Dict[str, float] = {}
        for tier, cent in self._CENTROIDS.items():
            dist2 = sum((a - b) ** 2 for a, b in zip(vec, cent))
            logits[tier] = -3.2 * dist2
        if history_turns > 8:
            logits["complex"] += 0.5
        if has_images:
            logits["medium"] += 2.2
            logits["complex"] += 1.4

        m = max(logits.values())
        exps = {k: math.exp(v - m) for k, v in logits.items()}
        tot = sum(exps.values()) or 1.0
        probs = {k: round(v / tot, 4) for k, v in exps.items()}
        ordered = sorted(probs.items(), key=lambda kv: kv[1], reverse=True)
        tier, top_p = ordered[0]
        return ComplexityPrediction(
            tier=tier,
            probabilities=probs,
            confidence=round(top_p, 4),
            modifiers={
                "needs_coding": vec[1] > 0.5,
                "needs_reasoning": vec[3] > 0.5 or vec[2] > 0.5,
                "needs_vision": has_images,
                "multi_step": vec[4] > 0.5,
            },
            method="nadir_compatible_centroid",
            latency_ms=round((time.perf_counter() - t0) * 1000.0, 4),
        )


def benchmark_complexity_classifiers(dataset: List[tuple[str, str]]) -> Dict[str, Any]:
    """Benchmark deterministic rules vs probabilistic log-odds vs Nadir-compatible."""
    prob_clf = ProbabilisticComplexityClassifier()
    nadir_clf = NadirCompatibleClassifier()

    def _rule_tier(q: str) -> str:
        t = score_complexity(q).tier
        if t in {"trivial", "simple"}:
            return "simple"
        if t == "moderate":
            return "medium"
        return "complex"

    stats: Dict[str, Dict[str, Any]] = {
        "deterministic_rules": {"correct": 0, "total_ms": 0.0},
        "probabilistic_classifier": {"correct": 0, "total_ms": 0.0},
        "nadir_compatible": {"correct": 0, "total_ms": 0.0},
    }
    for query, expected in dataset:
        t0 = time.perf_counter()
        if _rule_tier(query) == expected:
            stats["deterministic_rules"]["correct"] += 1
        stats["deterministic_rules"]["total_ms"] += (time.perf_counter() - t0) * 1000.0

        p_res = prob_clf.predict(query)
        if p_res.tier == expected:
            stats["probabilistic_classifier"]["correct"] += 1
        stats["probabilistic_classifier"]["total_ms"] += p_res.latency_ms

        n_res = nadir_clf.predict(query)
        if n_res.tier == expected:
            stats["nadir_compatible"]["correct"] += 1
        stats["nadir_compatible"]["total_ms"] += n_res.latency_ms

    n = max(1, len(dataset))
    for k, v in stats.items():
        v["accuracy"] = round(v["correct"] / n, 4)
        v["avg_ms"] = round(v["total_ms"] / n, 4)
    return stats


__all__ = [
    "ComplexityPrediction",
    "ComplexityQueryAnalyzer",
    "ComplexityResult",
    "NadirCompatibleClassifier",
    "ProbabilisticComplexityClassifier",
    "adjust_tokens_for_model",
    "benchmark_complexity_classifiers",
    "is_thinking_model",
    "score_complexity",
]
