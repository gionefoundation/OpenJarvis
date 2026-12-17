"""Edge Neural TTS backend — fast, natural Hindi, Hinglish, and Indian English speech."""

from __future__ import annotations

import asyncio
import logging
import re
import threading
from typing import List

from openjarvis.core.registry import TTSRegistry
from openjarvis.speech.tts import TTSBackend, TTSResult

logger = logging.getLogger(__name__)

DEFAULT_ENGLISH_VOICE = "en-IN-NeerjaNeural"
DEFAULT_HINGLISH_VOICE = "hi-IN-SwaraNeural"

_DEVANAGARI_RE = re.compile(r"[\u0900-\u097f]")
_HINGLISH_WORDS_RE = re.compile(
    r"\b("
    r"namaste|bhai|dost|ji|kya|hai|hain|hoon|hu|nahi|nhi|na|karo|kar|kaha|"
    r"rha|raha|rahi|rahe|main|mein|toh|aur|yaar|aaj|abhi|tum|aap|mere|mera|"
    r"meri|tera|teri|khula|khul|btao|batao|bata|samjho|samajh|chahiye|dekho|"
    r"suno|sunno|acha|accha|achha|theek|thik|bilkul|haan|han|koi|kuch|kaise|"
    r"kaisa|kaisi|kaun|kyu|kyun|kyunki|gaya|gayi|liye|wala|wali|wale|jaldi|"
    r"shuru|chal|chala|baat|kaam|sab|karde|kardo|hogaya|hoga|hogi|dekh|bhej|"
    r"bol|sun|pata|lag|jao|aao|karna|karne|shukriya|dhanyavaad"
    r")\b",
    re.IGNORECASE,
)

# Shared persistent event-loop worker thread so synthesize() safely works from
# any sync or async caller without RuntimeError or per-call loop teardown cost.
_BG_LOOP_LOCK = threading.Lock()
_BG_LOOP: asyncio.AbstractEventLoop | None = None


def _get_bg_loop() -> asyncio.AbstractEventLoop:
    global _BG_LOOP
    with _BG_LOOP_LOCK:
        if _BG_LOOP is None or _BG_LOOP.is_closed():
            loop = asyncio.new_event_loop()
            thread = threading.Thread(
                target=loop.run_forever,
                name="openjarvis-edge-tts",
                daemon=True,
            )
            thread.start()
            _BG_LOOP = loop
        return _BG_LOOP


def pick_indian_voice(text: str, requested_voice: str = "") -> str:
    """Choose a natural Indian neural voice for Hindi, Hinglish, or English text."""
    voice = (requested_voice or "").strip()
    if voice and voice.lower() not in {"auto", "indian", "default"}:
        return voice
    if _DEVANAGARI_RE.search(text) or _HINGLISH_WORDS_RE.search(text):
        return DEFAULT_HINGLISH_VOICE
    return DEFAULT_ENGLISH_VOICE


def _format_rate(speed: float) -> str:
    """Convert numeric playback speed (e.g. 1.0, 1.15) to Edge TTS rate syntax."""
    pct = max(-50, min(100, round((speed - 1.0) * 100)))
    return f"{pct:+d}%"


async def _synthesize_edge_audio(text: str, voice: str, rate: str) -> bytes:
    """Stream MP3 audio bytes from Microsoft Edge TTS over WebSocket."""
    import edge_tts

    communicate = edge_tts.Communicate(text, voice=voice, rate=rate)
    buf = bytearray()
    async for chunk in communicate.stream():
        if chunk.get("type") == "audio":
            buf.extend(chunk["data"])
    return bytes(buf)


@TTSRegistry.register("edge_tts")
class EdgeTTSBackend(TTSBackend):
    """Fast Microsoft Edge Neural TTS with Hindi, Hinglish, and Indian English support."""

    backend_id = "edge_tts"

    def synthesize(
        self,
        text: str,
        *,
        voice_id: str = "auto",
        speed: float = 1.0,
        output_format: str = "mp3",
    ) -> TTSResult:
        chosen_voice = pick_indian_voice(text, voice_id)
        rate = _format_rate(speed)
        future = asyncio.run_coroutine_threadsafe(
            _synthesize_edge_audio(text, chosen_voice, rate),
            _get_bg_loop(),
        )
        audio_bytes = future.result(timeout=45.0)
        if not audio_bytes:
            raise RuntimeError(f"Edge TTS returned empty audio for voice {chosen_voice}")

        return TTSResult(
            audio=audio_bytes,
            format="mp3",
            voice_id=chosen_voice,
            sample_rate=24000,
            metadata={"backend": self.backend_id, "rate": rate},
        )

    def available_voices(self) -> List[str]:
        return [
            "auto",
            "hi-IN-SwaraNeural",
            "en-IN-NeerjaExpressiveNeural",
            "en-IN-NeerjaNeural",
            "hi-IN-MadhurNeural",
            "en-IN-PrabhatNeural",
        ]

    def health(self) -> bool:
        try:
            import edge_tts  # noqa: F401

            return True
        except ImportError:
            return False


__all__ = ["EdgeTTSBackend", "pick_indian_voice"]
