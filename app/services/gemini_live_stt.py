"""Optional Gemini Multimodal Live API WebSocket client for real-time audio transcription."""

from __future__ import annotations

import asyncio
import base64
import json
import logging
import urllib.request
from typing import Awaitable, Callable

import numpy as np
import websockets

logger = logging.getLogger(__name__)

GEMINI_LIVE_WS_URL = (
    "wss://generativelanguage.googleapis.com/ws/"
    "google.ai.generativelanguage.v1beta.GenerativeService.BidiGenerateContent"
)
TRANSLATION_MODELS = ("gemini-3.5-flash", "gemini-3-flash-preview")


def translate_to_english(text: str, api_key: str) -> str:
    """Translate Hindi/Hinglish or other language text into natural English using Gemini."""
    cleaned = text.strip()
    if not cleaned or not api_key:
        return cleaned

    prompt = (
        "Translate the following speech transcript (which may be Hindi, Devanagari, Hinglish, "
        "or another language) into natural, accurate English. Output ONLY the English translation "
        "with no commentary or quotes.\n\n"
        f"{cleaned}"
    )
    body = json.dumps(
        {
            "contents": [{"parts": [{"text": prompt}]}],
            "generationConfig": {"temperature": 0.0},
        }
    ).encode("utf-8")

    for model_name in TRANSLATION_MODELS:
        url = (
            f"https://generativelanguage.googleapis.com/v1beta/models/"
            f"{model_name}:generateContent?key={api_key}"
        )
        req = urllib.request.Request(
            url,
            data=body,
            headers={"Content-Type": "application/json"},
        )
        try:
            with urllib.request.urlopen(req, timeout=8) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            parts = data.get("candidates", [{}])[0].get("content", {}).get("parts", [])
            translated = "".join(p.get("text", "") for p in parts).strip()
            if translated:
                return translated
        except Exception as exc:
            logger.warning("Gemini translation failed on %s: %s", model_name, exc)

    return cleaned


class GeminiLiveSession:
    """Streams 16 kHz PCM audio to Gemini Live API and emits real-time transcripts."""

    def __init__(
        self,
        api_key: str,
        model: str,
        language_mode: str,
        on_transcript: Callable[[str, bool], Awaitable[None]],
        on_error: Callable[[str], Awaitable[None]],
        on_activity: Callable[[str], Awaitable[None]] | None = None,
    ) -> None:
        self._api_key = api_key
        self._model = model if model.startswith("models/") else f"models/{model}"
        self._language_mode = language_mode
        self._on_transcript = on_transcript
        self._on_error = on_error
        self._on_activity = on_activity
        self._ws = None
        self._recv_task: asyncio.Task | None = None
        self._closed = False

    def _response_modalities(self) -> list[str]:
        """Dedicated transcription models accept TEXT; audio-live models require AUDIO."""
        lower = self._model.lower()
        if "transcribe" in lower:
            return ["TEXT"]
        return ["AUDIO"]

    async def connect(self) -> None:
        """Open WebSocket connection to Gemini Live and send initial setup frame."""
        uri = f"{GEMINI_LIVE_WS_URL}?key={self._api_key}"
        self._ws = await websockets.connect(uri, max_size=4 * 1024 * 1024)

        lang_hint = (
            "mixed Hindi and English (Hinglish), preserving Hindi words in Devanagari or natural script "
            "and English words in English"
            if self._language_mode in ("hinglish", "auto")
            else f"language code '{self._language_mode}'"
        )

        setup_payload: dict = {
            "model": self._model,
            "generationConfig": {
                "responseModalities": self._response_modalities(),
                "temperature": 0.0,
            },
            "inputAudioTranscription": {},
        }

        if "transcribe" not in self._model.lower():
            setup_payload["systemInstruction"] = {
                "parts": [
                    {
                        "text": (
                            "You are a silent real-time multilingual speech transcriber. "
                            f"Listen to speech in {lang_hint}. Do not engage in conversation."
                        )
                    }
                ]
            }

        await self._ws.send(json.dumps({"setup": setup_payload}))
        self._recv_task = asyncio.create_task(self._receive_loop())

    async def send_audio(self, pcm_float32: np.ndarray) -> None:
        """Encode float32 PCM [-1, 1] as 16-bit LE PCM and stream to Gemini Live."""
        if self._ws is None or self._closed:
            return
        int16_pcm = (np.clip(pcm_float32, -1.0, 1.0) * 32767.0).astype("<i2")
        b64_audio = base64.b64encode(int16_pcm.tobytes()).decode("ascii")
        payload = {
            "realtimeInput": {
                "mediaChunks": [
                    {
                        "mimeType": "audio/pcm;rate=16000",
                        "data": b64_audio,
                    }
                ]
            }
        }
        await self._ws.send(json.dumps(payload))

    async def _receive_loop(self) -> None:
        """Listen for Gemini Live server responses and forward interim/final transcripts."""
        assert self._ws is not None
        try:
            async for raw in self._ws:
                data = json.loads(raw)

                voice_activity = data.get("voiceActivity", {})
                if voice_activity.get("type") == "ACTIVITY_START" and self._on_activity:
                    await self._on_activity("speech_detected")

                server_content = data.get("serverContent")
                if not server_content:
                    continue

                interim_tx = server_content.get("interimInputTranscription", {})
                if interim_tx.get("text"):
                    await self._on_transcript(interim_tx["text"].strip(), False)

                input_tx = server_content.get("inputTranscription", {})
                if input_tx.get("text"):
                    await self._on_transcript(input_tx["text"].strip(), True)
        except asyncio.CancelledError:
            pass
        except Exception as exc:
            if not self._closed:
                logger.warning("Gemini Live receive error: %s", exc)
                await self._on_error(f"Gemini Live connection error: {exc}")

    async def close(self) -> None:
        """Gracefully close Gemini Live session."""
        self._closed = True
        if self._recv_task is not None:
            self._recv_task.cancel()
            try:
                await self._recv_task
            except asyncio.CancelledError:
                pass
        if self._ws is not None:
            await self._ws.close()
            self._ws = None
