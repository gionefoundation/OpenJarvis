"""Calibrated Predictive Intent & Confidence Classifier + Smart OmniRoute Router.

Inspired by RouteLLM (LMSYS) and vLLM Semantic Router ("When to Reason"), this
module replaces monolithic "send everything to coding combo" routing with a
sub-millisecond probabilistic classifier computing calibrated posteriors over
Stewpid intents, negative-evidence uncertainty penalties, and thresholded fast paths.
"""

from __future__ import annotations

import math
import re
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Literal, Optional, Tuple

RouteMode = Literal[
    "deterministic_fast_path",
    "fast_llm",
    "coding_llm",
    "reasoning_llm",
    "agent_tools",
]

FAST_PATH_INTENTS = frozenset(
    {
        "youtube_play",
        "youtube_control",
        "brave_open_url",
        "brave_list_tabs",
    }
)
DETERMINISTIC_THRESHOLD = 0.85

# Precompiled patterns
_GREETING_RE = re.compile(
    r"^\s*(?:hi+|hello+|hey+(?:\s+(?:jarvis|stewpid))?|namaste|yo|sup|good\s+(?:morning|afternoon|evening)|"
    r"kaise\s+ho(?:\s+bhai)?|kya\s+haal\s+(?:hai|h))\s*[!?.]*\s*$",
    re.IGNORECASE,
)
_HOW_TO_OR_QUESTION_RE = re.compile(
    r"\b(?:how\s+(?:do|can|to)|why\s+(?:did|does|is)|explain|what\s+is|write\s+(?:code|a\s+script)|"
    r"don'?t|do\s+not|mat\s+kar|nahi\s+karna|mat\s+chalao|instead\s+of|without)\b",
    re.IGNORECASE,
)
_MULTI_STEP_RE = re.compile(
    r"(?:\b(?:and\s+then|then\s+|after\s+that|uske\s+baad|aur\s+phir|phir)\b|[;\n])",
    re.IGNORECASE,
)
_URL_RE = re.compile(
    r"(https?://[^\s<>\"']+|(?:[a-z0-9-]+\.)+(?:com|org|net|io|dev|ai|in|co|edu|gov|app)(?:/[^\s<>\"']*)?)",
    re.IGNORECASE,
)
_PROFILE_STEWPID_RE = re.compile(r"\bstewpid\b(?:\s+profile)?", re.IGNORECASE)
_PROFILE_GYAN_RE = re.compile(r"\bgyan\b(?:\s+profile)?", re.IGNORECASE)
_NEW_TAB_RE = re.compile(r"\b(?:new\s+tab|naye\s+tab|naya\s+tab|separate\s+tab)\b", re.IGNORECASE)

_YT_WORD_RE = re.compile(r"\b(?:youtube|yt)\b", re.IGNORECASE)
_YT_PLAY_VERBS_RE = re.compile(
    r"(?:\b(?:play|chala(?:o|\s+do|\s+de)?|baja(?:o|\s+do|\s+de)?|sunao|lagao|laga\s+do|start\s+playing)\b|\bplay(?=[a-z]{3,}))",
    re.IGNORECASE,
)
_YT_MEDIA_HINT_RE = re.compile(
    r"\b(?:song|gaana|gana|music|track|video|lofi|bhajan|chalisa|aarti|podcast|remix)\b",
    re.IGNORECASE,
)
_YT_CTRL_PAUSE_RE = re.compile(
    r"\b(?:pause|stop|band\s+kar(?:o|do)?|rok(?:\s+do)?|ruko)\b", re.IGNORECASE
)
_YT_CTRL_RESUME_RE = re.compile(
    r"\b(?:resume|unpause|continue\s+playing|wapas\s+chala(?:o)?)\b", re.IGNORECASE
)
_YT_CTRL_MUTE_RE = re.compile(r"\bmute\b|\bawaaz\s+band\b", re.IGNORECASE)
_YT_CTRL_UNMUTE_RE = re.compile(
    r"\bunmute\b|\bawaaz\s+(?:kholo|badhao|on)\b|\bsound\s+on\b", re.IGNORECASE
)
_YT_CTRL_NEXT_RE = re.compile(r"\b(?:next\s+(?:song|track|video)|skip|agla\s+gaana)\b", re.IGNORECASE)
_YT_CTRL_STATUS_RE = re.compile(
    r"\b(?:youtube\s+status|song\s+status|what(?:'s|\s+is)\s+playing(?:\s+on\s+youtube)?|kya\s+chal\s+rha)\b",
    re.IGNORECASE,
)

_BRAVE_OPEN_RE = re.compile(
    r"\b(?:open|kholo|khol\s+do|launch|visit|go\s+to)\b", re.IGNORECASE
)
_BRAVE_HINT_RE = re.compile(r"\b(?:brave|browser|website|site|url|link)\b", re.IGNORECASE)
_LIST_TABS_RE = re.compile(
    r"\b(?:list|show|what|kaunse|konsa|check)\b.*\b(?:tabs?|open\s+tabs)\b", re.IGNORECASE
)

_CODING_RE = re.compile(
    r"\b(?:code|python|typescript|javascript|rust|cargo|pytest|vitest|bug|debug|refactor|"
    r"function|class|stack\s*trace|traceback|exception|compile|build|git\s+|commit|diff|pr\b|"
    r"sql|regex|api\s+endpoint|dockerfile|script)\b",
    re.IGNORECASE,
)
_REASONING_RE = re.compile(
    r"\b(?:architect|design\s+system|trade-?offs?|compare\s+and\s+contrast|deeply\s+analyze|"
    r"prove|derive|strategy|roadmap|prd|benchmark\s+analysis|audit)\b",
    re.IGNORECASE,
)
_FILE_OP_RE = re.compile(
    r"\b(?:file|folder|directory|read_text_file|list_directory|documents|pdf|txt|csv|desktop|downloads)\b",
    re.IGNORECASE,
)
_GUI_OP_RE = re.compile(
    r"\b(?:click|screenshot|screen|snapshot|scroll|type\s+on|window|app|notepad|calculator|"
    r"hotkey|shortcut|minimize|maximize|computer\s+use|mcp(?:\s+tools?)?|desktop\s+control)\b",
    re.IGNORECASE,
)
_WEB_RESEARCH_RE = re.compile(
    r"\b(?:search\s+(?:the\s+)?web|latest\s+news|current\s+price|weather|research\s+about|look\s+up)\b",
    re.IGNORECASE,
)
_PHOTO_CURATE_RE = re.compile(
    r"\b(?:photo_curate|curate\s+photos?|photo\s+curation|blurry\s+photos?|duplicate\s+photos?|"
    r"best\s+shots?|gallery\s+cleanup|sort\s+photos?|cull\s+photos?)\b",
    re.IGNORECASE,
)
_SHELL_EXEC_RE = re.compile(
    r"\b(?:shell_exec|powershell|run\s+(?:a\s+)?(?:shell|command|cmd|bash)|execute\s+command|"
    r"terminal\s+command|ipconfig|disk\s+space|systeminfo|running\s+processes|"
    r"scan\s+(?:my\s+)?(?:pc|computer|system|disk|desktop)|(?:pc|system)\s+scan|check\s+(?:my\s+)?pc)\b",
    re.IGNORECASE,
)
_SCHEDULER_RE = re.compile(
    r"\b(?:schedule_task|list_scheduled_tasks|pause_scheduled_task|resume_scheduled_task|"
    r"cancel_scheduled_task|schedule\s+(?:a\s+)?task|cron\s+job|scheduled\s+tasks?|"
    r"remind\s+me\s+(?:every|at)|recurring\s+task)\b",
    re.IGNORECASE,
)
_SUBAGENT_RE = re.compile(
    r"\b(?:agent_spawn|agent_send|agent_list|agent_kill|spawn\s+(?:a\s+)?(?:sub-?agent|agent)|"
    r"sub-?agent|delegate\s+to\s+agent|list\s+sub-?agents)\b",
    re.IGNORECASE,
)

# Clean query extraction prefixes/suffixes for youtube_play
_YT_AFTER_PLAY_RE = re.compile(
    r"(?:.*\b(?:and|aur|then)\s+)?\b(?:play|chala(?:o|\s+do|\s+de)?|baja(?:o|\s+do|\s+de)?|sunao|laga\s+do|lagao)\s*(.+)$",
    re.IGNORECASE,
)
_YT_STRIP_PREFIX_RE = re.compile(
    r"^\s*(?:hey\s+(?:stewpid|jarvis)[,\s]*|please\s+|bhai\s+|can\s+you\s+|could\s+you\s+|"
    r"on\s+youtube\s+|in\s+brave\s+|in\s+browser\s+|browser\s+pe\s+|browser\s+par\s+|youtube\s+pe\s+|youtube\s+par\s+|"
    r"(?:play|chala(?:o|\s+do|\s+de)?|baja(?:o|\s+do|\s+de)?|sunao|laga\s+do|lagao|search\s+and\s+play)\b\s*)+",
    re.IGNORECASE,
)
_YT_STRIP_SUFFIX_RE = re.compile(
    r"\s+(?:on\s+youtube|in\s+youtube|on\s+brave|in\s+brave|in\s+browser|browser\s+pe|browser\s+par|youtube\s+pe|youtube\s+par|"
    r"in\s+(?:stewpid|gyan)\s+profile|in\s+new\s+tab|please|bhai|song\s+on\s+youtube|chala(?:o|\s+do|\s+de)?|baja(?:o|\s+do|\s+de)?|sunao|lagao)\s*$",
    re.IGNORECASE,
)


@dataclass(slots=True)
class IntentPrediction:
    """Structured output of the predictive intent & confidence classifier."""

    intent: str
    confidence: float
    probabilities: Dict[str, float]
    route_mode: RouteMode
    recommended_model: str
    entities: Dict[str, Any] = field(default_factory=dict)
    latency_ms: float = 0.0
    uncertainty_reasons: List[str] = field(default_factory=list)


def _softmax(logits: Dict[str, float], temp: float = 1.0) -> Dict[str, float]:
    max_v = max(logits.values())
    exps = {k: math.exp((v - max_v) / temp) for k, v in logits.items()}
    total = sum(exps.values()) or 1.0
    return {k: v / total for k, v in exps.items()}


def _extract_profile(text: str) -> str:
    if _PROFILE_STEWPID_RE.search(text):
        return "stewpid"
    if _PROFILE_GYAN_RE.search(text):
        return "gyan"
    return "gyan"


def _extract_youtube_query(text: str) -> str:
    q = text.strip().rstrip(".!?")
    m_compound = _YT_AFTER_PLAY_RE.search(q)
    if m_compound and ("youtube.com" in q.lower() or re.search(r"\b(?:open|iopen|brave|profile)\b", q, re.IGNORECASE)):
        q = m_compound.group(1).strip()
    for _ in range(4):
        prev = q
        q = _YT_STRIP_PREFIX_RE.sub("", q).strip()
        q = _YT_STRIP_SUFFIX_RE.sub("", q).strip()
        if q == prev:
            break
    # Strip trailing standalone "on youtube" or "song" noise if something meaningful remains
    cleaned = re.sub(r"\s+(?:on\s+youtube|in\s+brave|youtube)\b.*$", "", q, flags=re.IGNORECASE).strip()
    if len(cleaned) >= 2:
        q = cleaned
    q = q.strip(" \"'")
    # Generic filler phrases with no actual song/video name should trigger SOP clarification
    if q.lower() in {"a", "an", "any", "some", "koi", "song", "a song", "any song", "gana", "gaana", "koi gana", "koi gaana", "music", "video", "a video"}:
        return ""
    return q


def _extract_youtube_control(text: str) -> Optional[str]:
    if _YT_CTRL_UNMUTE_RE.search(text):
        return "unmute"
    if _YT_CTRL_MUTE_RE.search(text):
        return "mute"
    if _YT_CTRL_PAUSE_RE.search(text):
        return "pause"
    if _YT_CTRL_NEXT_RE.search(text):
        return "next"
    if _YT_CTRL_STATUS_RE.search(text):
        return "status"
    if _YT_CTRL_RESUME_RE.search(text):
        return "play"
    return None


def _well_known_url_from_text(text: str) -> Optional[str]:
    m = _URL_RE.search(text)
    if m:
        url = m.group(1).rstrip(".,!?)")
        if not url.lower().startswith(("http://", "https://")):
            url = f"https://{url}"
        return url
    lower = text.lower()
    known = {
        "youtube": "https://www.youtube.com",
        "github": "https://github.com",
        "gmail": "https://mail.google.com",
        "google": "https://www.google.com",
        "chatgpt": "https://chatgpt.com",
    }
    for name, url in known.items():
        if re.search(rf"\b{name}\b", lower):
            return url
    return None


class PredictiveIntentClassifier:
    """Calibrated log-odds probabilistic classifier for Stewpid routing."""

    def classify(self, text: str, *, requested_model: str = "") -> IntentPrediction:
        t0 = time.perf_counter()
        raw = (text or "").strip()
        uncertainty: List[str] = []

        if not raw:
            return IntentPrediction(
                intent="simple_qa",
                confidence=0.5,
                probabilities={"simple_qa": 1.0},
                route_mode="fast_llm",
                recommended_model="fast-completion",
                latency_ms=(time.perf_counter() - t0) * 1000,
            )

        # Base prior log-odds across candidate intents
        logits: Dict[str, float] = {
            "greeting": -4.0,
            "youtube_play": -4.0,
            "youtube_control": -4.0,
            "brave_open_url": -4.0,
            "brave_list_tabs": -4.0,
            "coding": -2.5,
            "reasoning": -3.0,
            "agent_tools": -2.2,
            "photo_curate": -3.5,
            "shell_exec": -3.5,
            "scheduler": -3.5,
            "subagent": -3.5,
            "simple_qa": -0.5,
        }

        has_neg_or_q = bool(_HOW_TO_OR_QUESTION_RE.search(raw))
        is_multi_step = bool(_MULTI_STEP_RE.search(raw))
        is_long = len(raw) > 160
        if has_neg_or_q:
            uncertainty.append("question_or_negation")
        if is_multi_step:
            uncertainty.append("multi_step")
        if is_long:
            uncertainty.append("long_prompt")

        # 1. Greeting evidence
        if _GREETING_RE.match(raw):
            logits["greeting"] += 11.5

        # 2. YouTube play vs control evidence
        yt_mentioned = bool(_YT_WORD_RE.search(raw))
        yt_play_verb = bool(_YT_PLAY_VERBS_RE.search(raw))
        yt_media = bool(_YT_MEDIA_HINT_RE.search(raw))
        yt_ctrl = _extract_youtube_control(raw)

        if yt_ctrl is not None and not yt_play_verb:
            # e.g. "pause youtube", "stop music", "unmute song", "youtube status"
            if yt_mentioned or yt_media or yt_ctrl in {"pause", "unmute", "mute", "next", "status", "play"}:
                logits["youtube_control"] += 8.2
                if yt_mentioned or yt_media:
                    logits["youtube_control"] += 2.6
        if yt_play_verb and (yt_mentioned or yt_media):
            logits["youtube_play"] += 10.6
        elif yt_mentioned and len(raw) < 60 and _BRAVE_OPEN_RE.search(raw) and not yt_ctrl:
            # "open youtube" -> brave_open_url
            logits["brave_open_url"] += 8.8

        # 3. Brave tabs & open URL
        if _LIST_TABS_RE.search(raw) and (_BRAVE_HINT_RE.search(raw) or "tab" in raw.lower()):
            logits["brave_list_tabs"] += 10.0

        extracted_url = _well_known_url_from_text(raw)
        if extracted_url and _BRAVE_OPEN_RE.search(raw) and not yt_play_verb and yt_ctrl is None:
            logits["brave_open_url"] += 8.5 + (1.8 if _BRAVE_HINT_RE.search(raw) or _URL_RE.search(raw) else 0.4)

        # 4. Coding / Reasoning / Agent tools evidence
        coding_hits = len(_CODING_RE.findall(raw))
        if coding_hits:
            logits["coding"] += min(9.5, 4.0 + coding_hits * 1.9)
        if _REASONING_RE.search(raw):
            logits["reasoning"] += 6.2
        if _FILE_OP_RE.search(raw) or _GUI_OP_RE.search(raw) or _WEB_RESEARCH_RE.search(raw):
            logits["agent_tools"] += 6.4
        if _PHOTO_CURATE_RE.search(raw):
            logits["photo_curate"] += 8.6
        if _SHELL_EXEC_RE.search(raw):
            logits["shell_exec"] += 8.6
        if _SCHEDULER_RE.search(raw):
            logits["scheduler"] += 8.6
        if _SUBAGENT_RE.search(raw):
            logits["subagent"] += 8.6

        # 5. Simple short QA boost when no tool/coding markers fired
        if len(raw) <= 120 and coding_hits == 0 and not _FILE_OP_RE.search(raw) and not _GUI_OP_RE.search(raw):
            logits["simple_qa"] += 2.4

        # Penalize deterministic intents under negative/multi-step/long evidence
        if uncertainty:
            penalty = 3.5 * len(uncertainty)
            for k in FAST_PATH_INTENTS:
                logits[k] -= penalty
            logits["agent_tools"] += 1.6

        probs = _softmax(logits, temp=1.0)
        sorted_probs = sorted(probs.items(), key=lambda kv: kv[1], reverse=True)
        top_intent, top_prob = sorted_probs[0]
        second_prob = sorted_probs[1][1] if len(sorted_probs) > 1 else 0.0
        # Calibrate confidence with margin awareness for deterministic classes
        confidence = max(0.0, min(0.999, top_prob * (0.85 + 0.15 * max(0.0, top_prob - second_prob))))

        entities: Dict[str, Any] = {
            "profile": _extract_profile(raw),
            "new_tab": bool(_NEW_TAB_RE.search(raw)),
        }
        if top_intent == "youtube_play":
            q = _extract_youtube_query(raw)
            entities["query"] = q
            if len(q) < 2:
                confidence = min(confidence, 0.55)
                uncertainty.append("empty_query")
        elif top_intent == "youtube_control":
            entities["control"] = yt_ctrl or "status"
        elif top_intent == "brave_open_url":
            if extracted_url:
                entities["url"] = extracted_url
            else:
                confidence = min(confidence, 0.50)
                uncertainty.append("missing_url")

        # Determine route mode & target OmniRoute model
        if (
            top_intent in FAST_PATH_INTENTS
            and confidence >= DETERMINISTIC_THRESHOLD
            and not uncertainty
        ):
            route_mode: RouteMode = "deterministic_fast_path"
            rec_model = "deterministic"
        elif top_intent == "coding":
            route_mode = "coding_llm"
            rec_model = requested_model or "coding combo"
        elif top_intent == "reasoning":
            route_mode = "reasoning_llm"
            rec_model = requested_model or "coding combo"
        elif top_intent in {"agent_tools", "photo_curate", "shell_exec", "scheduler", "subagent"}:
            route_mode = "agent_tools"
            rec_model = "fast-completion" if len(raw) < 120 else (requested_model or "coding combo")
        else:
            route_mode = "fast_llm"
            rec_model = "fast-completion"

        top3 = {k: round(v, 4) for k, v in sorted_probs[:4]}
        return IntentPrediction(
            intent=top_intent,
            confidence=round(confidence, 4),
            probabilities=top3,
            route_mode=route_mode,
            recommended_model=rec_model,
            entities=entities,
            latency_ms=round((time.perf_counter() - t0) * 1000, 3),
            uncertainty_reasons=uncertainty,
        )


def select_omniroute_model(
    prediction: IntentPrediction,
    requested_model: str,
) -> str:
    """Resolve the most efficient OmniRoute model for the predicted intent.

    When the desktop UI defaults to ``coding combo`` or ``auto`` for trivial QA /
    greetings, route to ``fast-completion`` (~0.9s instead of ~5.8s). Explicit
    user-selected non-default models are always respected.
    """
    req = (requested_model or "").strip()
    req_lower = req.lower()
    auto_replaceable = req_lower in {"", "auto", "coding combo"} or req_lower.startswith("auto/")
    if not auto_replaceable:
        return req
    if prediction.route_mode in {"fast_llm", "deterministic_fast_path"}:
        return "fast-completion"
    if prediction.route_mode in {"coding_llm", "reasoning_llm"}:
        return "codex/gpt-5.6-terra-high"
    if prediction.route_mode == "agent_tools":
        # Simple tool dispatch works cleanly on fast-completion; complex multi-tool uses coding model
        if "multi_step" not in prediction.uncertainty_reasons and "long_prompt" not in prediction.uncertainty_reasons:
            return "fast-completion"
        return "codex/gpt-5.6-terra-high"
    return "fast-completion"


__all__ = [
    "DETERMINISTIC_THRESHOLD",
    "FAST_PATH_INTENTS",
    "IntentPrediction",
    "PredictiveIntentClassifier",
    "RouteMode",
    "select_omniroute_model",
]
