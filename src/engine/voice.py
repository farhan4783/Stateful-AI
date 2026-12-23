"""Wave 4.1: Expressive Neural Voice Pipeline (PAD+Emoji Prosody Compiler, SSML, STT & Neural TTS)."""

from __future__ import annotations

import base64
import re
from dataclasses import dataclass, field
from typing import Any

import httpx

from src.config import get_setting
from src.engine.sanitizer import EMOJI_REGEX
from src.engine.state_machine import AffectiveState, PersonaStudioConfig, Stimulus


@dataclass
class SpeechSegment:
    text: str
    rate: float
    pitch: float
    pause_after_ms: int = 180
    cue: str = "neutral"

    def to_dict(self) -> dict[str, Any]:
        return {
            "text": self.text,
            "rate": round(self.rate, 3),
            "pitch": round(self.pitch, 3),
            "pause_after_ms": self.pause_after_ms,
            "cue": self.cue,
        }


@dataclass
class VoiceProsodyProfile:
    style: str
    rate: float
    pitch: float
    warmth: float
    energy: float
    breath_pause_ms: int
    ssml: str
    segments: list[SpeechSegment] = field(default_factory=list)
    elevenlabs_voice_settings: dict[str, Any] = field(default_factory=dict)
    cartesia_emotion_controls: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "style": self.style,
            "rate": round(self.rate, 3),
            "pitch": round(self.pitch, 3),
            "warmth": round(self.warmth, 3),
            "energy": round(self.energy, 3),
            "breath_pause_ms": self.breath_pause_ms,
            "ssml": self.ssml,
            "segments": [s.to_dict() for s in self.segments],
            "elevenlabs_voice_settings": self.elevenlabs_voice_settings,
            "cartesia_emotion_controls": self.cartesia_emotion_controls,
        }


def _escape_xml(text: str) -> str:
    return (
        text.replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
    )


def compile_voice_prosody(
    state: AffectiveState,
    reply_text: str,
    stimulus: Stimulus | None = None,
    studio: PersonaStudioConfig | None = None,
) -> VoiceProsodyProfile:
    """Map continuous PAD vector, emojis, and safety state into vocal prosody, SSML, and neural TTS controls."""
    active_studio = studio or state.persona_studio
    p = state.pad.pleasure
    a = state.pad.arousal
    d = state.pad.dominance

    emojis = EMOJI_REGEX.findall(reply_text)
    has_laugh = any(e in {"😂", "🤣", "💀", "😭", "😏"} for e in emojis)
    has_comfort = any(e in {"🫂", "🥺", "🤍", "😌"} for e in emojis)
    has_hype = any(e in {"🔥", "🥳", "🚀", "🙌"} for e in emojis)

    if state.crisis_active or (stimulus and stimulus.is_crisis):
        style = "crisis_calm"
        base_rate = 0.88
        base_pitch = 0.94
        breath_ms = 420
        warmth = 0.95
        energy = 0.22
    elif state.archetype_key == "empathetic" or has_comfort:
        style = "warm_gentle"
        base_rate = max(0.82, min(1.02, 0.94 + a * 0.12))
        base_pitch = max(0.88, min(1.08, 0.98 + p * 0.10))
        breath_ms = 340
        warmth = min(1.0, 0.72 + active_studio.warmth * 0.28)
        energy = max(0.20, min(0.55, 0.42 + a * 0.20))
    elif state.archetype_key == "hyped" or has_hype:
        style = "upbeat_excited"
        base_rate = max(1.04, min(1.26, 1.08 + a * 0.18))
        base_pitch = max(1.02, min(1.24, 1.06 + p * 0.18))
        breath_ms = 140
        warmth = min(1.0, 0.55 + active_studio.warmth * 0.35)
        energy = min(1.0, 0.78 + a * 0.22)
    elif state.archetype_key == "playful" or has_laugh:
        style = "playful_chuckle"
        base_rate = max(0.96, min(1.18, 1.04 + a * 0.14))
        base_pitch = max(0.98, min(1.20, 1.04 + p * 0.15))
        breath_ms = 170
        warmth = 0.68
        energy = 0.74
    elif state.archetype_key == "guarded":
        style = "guarded_dry"
        base_rate = 0.93
        base_pitch = 0.91
        breath_ms = 320
        warmth = 0.22
        energy = 0.35
    else:
        style = "calm_conversational"
        base_rate = max(0.86, min(1.16, 1.00 + a * 0.15))
        base_pitch = max(0.90, min(1.14, 1.00 + p * 0.12))
        breath_ms = 220
        warmth = active_studio.warmth
        energy = max(0.35, min(0.75, 0.50 + a * 0.22))

    # Strip emojis for clean spoken text while translating punctuation into natural pauses
    spoken_clean = EMOJI_REGEX.sub("", reply_text)
    spoken_clean = re.sub(r"[\uFE0F\uFE0E]", "", spoken_clean)
    spoken_clean = re.sub(r"\s{2,}", " ", spoken_clean).strip()

    raw_clauses = [c.strip() for c in re.split(r"(?<=[.!?—])\s+|\s*\.\.\.\s*", spoken_clean) if c.strip()]
    if not raw_clauses and spoken_clean:
        raw_clauses = [spoken_clean]

    segments: list[SpeechSegment] = []
    ssml_parts: list[str] = [f'<speak data-aura-style="{style}">']
    for idx, clause in enumerate(raw_clauses):
        is_exclaim = clause.endswith("!")
        is_question = clause.endswith("?")
        seg_rate = min(1.30, base_rate + (0.04 if is_exclaim else 0.0))
        seg_pitch = min(1.28, base_pitch + (0.05 if is_question else 0.03 if is_exclaim else 0.0))
        pause_ms = breath_ms + (110 if idx < len(raw_clauses) - 1 and ("—" in clause or is_question) else 0)
        cue = "laughter" if (has_laugh and idx == 0) else ("soft_empathy" if style == "warm_gentle" else style)
        segments.append(
            SpeechSegment(
                text=clause,
                rate=seg_rate,
                pitch=seg_pitch,
                pause_after_ms=pause_ms,
                cue=cue,
            )
        )
        rate_pct = int(round(seg_rate * 100))
        pitch_st = round((seg_pitch - 1.0) * 10.0, 1)
        pitch_str = f"{pitch_st:+.1f}st"
        ssml_parts.append(
            f'<prosody rate="{rate_pct}%" pitch="{pitch_str}">{_escape_xml(clause)}</prosody>'
            f'<break time="{pause_ms}ms"/>'
        )
    ssml_parts.append("</speak>")

    cartesia_controls: list[str] = []
    if p >= 0.45 and a >= 0.35:
        cartesia_controls.append("positivity:high")
    elif p <= -0.20:
        cartesia_controls.append("sadness:low" if style == "warm_gentle" else "anger:low")
    else:
        cartesia_controls.append("curiosity:medium")
    cartesia_controls.append(f"speed:{'fast' if base_rate >= 1.08 else 'slow' if base_rate <= 0.92 else 'normal'}")

    elevenlabs_settings = {
        "stability": round(max(0.25, min(0.85, 0.65 - abs(a) * 0.25)), 2),
        "similarity_boost": 0.78,
        "style": round(max(0.0, min(1.0, active_studio.expressiveness * (0.4 + 0.5 * max(0.0, p + d)))), 2),
        "use_speaker_boost": True,
    }

    return VoiceProsodyProfile(
        style=style,
        rate=base_rate,
        pitch=base_pitch,
        warmth=warmth,
        energy=energy,
        breath_pause_ms=breath_ms,
        ssml="".join(ssml_parts),
        segments=segments,
        elevenlabs_voice_settings=elevenlabs_settings,
        cartesia_emotion_controls=cartesia_controls,
    )


class VoicePipelineService:
    """STT (Whisper) + Expressive Neural TTS (ElevenLabs / Cartesia / OpenAI / Browser fallback)."""

    async def transcribe_audio(
        self,
        audio_bytes: bytes,
        filename: str = "speech.webm",
        provider: str | None = None,
    ) -> dict[str, Any]:
        """Transcribe uploaded audio bytes using OpenAI Whisper API if configured."""
        openai_key = get_setting("OPENAI_API_KEY", "")
        chosen = (provider or ("openai_whisper" if openai_key else "browser_web_speech")).lower()
        if chosen == "openai_whisper" and openai_key and audio_bytes:
            async with httpx.AsyncClient(timeout=30.0) as client:
                resp = await client.post(
                    "https://api.openai.com/v1/audio/transcriptions",
                    headers={"Authorization": f"Bearer {openai_key}"},
                    files={"file": (filename, audio_bytes, "audio/webm")},
                    data={"model": "whisper-1"},
                )
                resp.raise_for_status()
                return {"text": resp.json().get("text", "").strip(), "stt_provider": "openai_whisper"}

        return {
            "text": "",
            "stt_provider": "unavailable_offline",
            "note": "Configure OPENAI_API_KEY for server-side Whisper STT or use browser Web Speech API.",
        }

    async def synthesize_speech(
        self,
        text: str,
        prosody: VoiceProsodyProfile,
        provider: str | None = None,
        voice_id: str | None = None,
    ) -> dict[str, Any]:
        """Synthesize audio via ElevenLabs, Cartesia, or OpenAI TTS; otherwise return browser prosody segments."""
        clean_spoken = " ".join(seg.text for seg in prosody.segments).strip() or EMOJI_REGEX.sub("", text).strip()
        eleven_key = get_setting("ELEVENLABS_API_KEY", "")
        cartesia_key = get_setting("CARTESIA_API_KEY", "")
        openai_key = get_setting("OPENAI_API_KEY", "")

        chosen = (
            provider
            or (
                "elevenlabs"
                if eleven_key
                else "cartesia"
                if cartesia_key
                else "openai"
                if openai_key
                else "browser_web_speech"
            )
        ).lower()

        if chosen == "elevenlabs" and eleven_key and clean_spoken:
            vid = voice_id or get_setting("ELEVENLABS_VOICE_ID", "21m00Tcm4TlvDq8ikWAM")
            async with httpx.AsyncClient(timeout=30.0) as client:
                resp = await client.post(
                    f"https://api.elevenlabs.io/v1/text-to-speech/{vid}",
                    headers={"xi-api-key": eleven_key, "Content-Type": "application/json"},
                    json={
                        "text": clean_spoken,
                        "model_id": "eleven_turbo_v2_5",
                        "voice_settings": prosody.elevenlabs_voice_settings,
                    },
                )
                resp.raise_for_status()
                return {
                    "tts_provider": "elevenlabs",
                    "mime_type": "audio/mpeg",
                    "audio_b64": base64.b64encode(resp.content).decode("ascii"),
                    "prosody": prosody.to_dict(),
                }

        if chosen == "cartesia" and cartesia_key and clean_spoken:
            vid = voice_id or get_setting("CARTESIA_VOICE_ID", "a0e99841-438c-4a64-b679-ae501e7d6091")
            async with httpx.AsyncClient(timeout=30.0) as client:
                resp = await client.post(
                    "https://api.cartesia.ai/tts/bytes",
                    headers={
                        "X-API-Key": cartesia_key,
                        "Cartesia-Version": "2024-06-10",
                        "Content-Type": "application/json",
                    },
                    json={
                        "model_id": "sonic-english",
                        "transcript": clean_spoken,
                        "voice": {
                            "mode": "id",
                            "id": vid,
                            "__experimental_controls": {"emotion": prosody.cartesia_emotion_controls},
                        },
                        "output_format": {"container": "wav", "encoding": "pcm_s16le", "sample_rate": 24000},
                    },
                )
                resp.raise_for_status()
                return {
                    "tts_provider": "cartesia",
                    "mime_type": "audio/wav",
                    "audio_b64": base64.b64encode(resp.content).decode("ascii"),
                    "prosody": prosody.to_dict(),
                }

        if chosen == "openai" and openai_key and clean_spoken:
            vid = voice_id or "nova"
            async with httpx.AsyncClient(timeout=30.0) as client:
                resp = await client.post(
                    "https://api.openai.com/v1/audio/speech",
                    headers={"Authorization": f"Bearer {openai_key}", "Content-Type": "application/json"},
                    json={
                        "model": "tts-1",
                        "voice": vid,
                        "input": clean_spoken,
                        "speed": round(max(0.75, min(1.5, prosody.rate)), 2),
                    },
                )
                resp.raise_for_status()
                return {
                    "tts_provider": "openai",
                    "mime_type": "audio/mpeg",
                    "audio_b64": base64.b64encode(resp.content).decode("ascii"),
                    "prosody": prosody.to_dict(),
                }

        return {
            "tts_provider": "browser_web_speech",
            "mime_type": None,
            "audio_b64": None,
            "prosody": prosody.to_dict(),
        }
