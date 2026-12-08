"""WebSocket endpoint for real-time multilingual speech-to-text streaming."""

from __future__ import annotations

import asyncio
import json
import logging
import time
from dataclasses import dataclass, field

import numpy as np
from fastapi import APIRouter, WebSocket, WebSocketDisconnect

from app import database as db_module
from app.config import get_settings
from app.dependencies import get_whisper_service
from app.schemas import TranscriptionCreate, TranscriptionResponse
from app.services import repository
from app.services.gemini_live_stt import GeminiLiveSession, translate_to_english
from app.services.whisper_stt import WhisperSTTService

logger = logging.getLogger(__name__)
router = APIRouter(tags=["websocket"])


@dataclass
class StreamSessionState:
    """Mutable per-connection state for real-time VAD and incremental transcription."""

    engine: str = "whisper"
    language_mode: str = "hinglish"
    model_size: str = "base"
    gemini_model: str = "models/gemini-3.5-transcribe-live"
    task: str = "transcribe"
    auto_save: bool = True
    gemini_api_key: str | None = None

    buffer_chunks: list[np.ndarray] = field(default_factory=list)
    total_samples: int = 0
    speech_active: bool = False
    last_speech_time: float = 0.0
    last_partial_time: float = 0.0
    inference_running: bool = False
    last_partial_text: str = ""
    closed: bool = False

    def append_chunk(self, chunk: np.ndarray) -> None:
        self.buffer_chunks.append(chunk)
        self.total_samples += len(chunk)

    def clear_buffer(self) -> None:
        self.buffer_chunks.clear()
        self.total_samples = 0
        self.speech_active = False
        self.last_partial_text = ""

    def snapshot_audio(self) -> np.ndarray:
        if not self.buffer_chunks:
            return np.empty(0, dtype=np.float32)
        return np.concatenate(self.buffer_chunks)


def _persist_transcription(
    text: str,
    language_mode: str,
    detected_language: str | None,
    language_probability: float | None,
    engine: str,
    duration_seconds: float,
) -> dict:
    """Synchronously persist a finalized transcript segment to SQLite."""
    with db_module.SessionLocal() as db:
        record = repository.create_transcription(
            db,
            TranscriptionCreate(
                title=repository.generate_auto_title(text),
                text=text,
                language=language_mode,
                detected_language=detected_language,
                language_probability=language_probability,
                engine=engine,
                duration_seconds=round(duration_seconds, 2),
            ),
        )
        return TranscriptionResponse.model_validate(record).model_dump(mode="json")


@router.websocket("/ws/transcribe")
async def websocket_transcribe(websocket: WebSocket) -> None:
    """Receive 16 kHz float32 PCM audio chunks and stream back real-time transcripts."""
    await websocket.accept()
    settings = get_settings()
    whisper: WhisperSTTService = get_whisper_service()

    state = StreamSessionState(
        model_size=settings.whisper_model_size,
        gemini_model=settings.gemini_live_model,
        gemini_api_key=settings.gemini_api_key,
    )
    send_lock = asyncio.Lock()
    gemini_session: GeminiLiveSession | None = None
    gemini_latest_partial: str = ""

    async def send_json_safe(payload: dict) -> None:
        if state.closed:
            return
        async with send_lock:
            try:
                await websocket.send_json(payload)
            except Exception:
                state.closed = True

    async def run_whisper_pass(audio: np.ndarray, is_final: bool) -> None:
        """Execute Whisper transcription in a worker thread and emit partial/final event."""
        if state.inference_running and not is_final:
            return
        state.inference_running = True
        try:
            if not whisper.is_ready() or whisper.model_size != state.model_size:
                await send_json_safe({"type": "status", "status": "loading_model"})

            result = await asyncio.to_thread(
                whisper.transcribe_audio,
                audio,
                settings.sample_rate,
                state.language_mode,
                state.task,
                False,
                state.model_size,
            )
            text = result.text.strip()
            if not text:
                return

            if is_final:
                saved_record = None
                if state.auto_save:
                    saved_record = await asyncio.to_thread(
                        _persist_transcription,
                        text,
                        state.language_mode,
                        result.language,
                        result.language_probability,
                        result.engine,
                        result.duration_seconds,
                    )
                await send_json_safe(
                    {
                        "type": "final",
                        "text": text,
                        "language": result.language or state.language_mode,
                        "language_probability": result.language_probability,
                        "duration_seconds": round(result.duration_seconds, 2),
                        "engine": result.engine,
                        "saved_record": saved_record,
                    }
                )
            else:
                if text != state.last_partial_text:
                    state.last_partial_text = text
                    await send_json_safe(
                        {
                            "type": "partial",
                            "text": text,
                            "language": result.language or state.language_mode,
                            "language_probability": result.language_probability,
                            "duration_seconds": round(result.duration_seconds, 2),
                            "engine": result.engine,
                        }
                    )
        except Exception as exc:
            logger.exception("Whisper streaming transcription error")
            await send_json_safe({"type": "error", "message": f"Transcription error: {exc}"})
        finally:
            state.inference_running = False

    async def finalize_current_utterance() -> None:
        """Snapshot buffered audio, clear buffer, and emit final transcript."""
        nonlocal gemini_latest_partial
        if state.engine == "gemini":
            combined = gemini_latest_partial.strip()
            gemini_latest_partial = ""
            if combined:
                out_lang = state.language_mode
                if state.task == "translate":
                    api_key = state.gemini_api_key or settings.gemini_api_key
                    if api_key:
                        combined = await asyncio.to_thread(translate_to_english, combined, api_key)
                        out_lang = "en"
                saved_record = None
                if state.auto_save:
                    saved_record = await asyncio.to_thread(
                        _persist_transcription,
                        combined,
                        state.language_mode,
                        out_lang,
                        None,
                        f"gemini-live ({state.gemini_model})",
                        0.0,
                    )
                await send_json_safe(
                    {
                        "type": "final",
                        "text": combined,
                        "language": out_lang,
                        "duration_seconds": 0.0,
                        "engine": f"gemini-live ({state.gemini_model})",
                        "saved_record": saved_record,
                    }
                )
            return

        min_samples = int(settings.min_speech_sec * settings.sample_rate)
        audio = state.snapshot_audio()
        state.clear_buffer()
        if len(audio) >= min_samples:
            await run_whisper_pass(audio, is_final=True)

    async def start_gemini_if_requested() -> None:
        nonlocal gemini_session
        if gemini_session is not None:
            await gemini_session.close()
            gemini_session = None

        api_key = state.gemini_api_key or settings.gemini_api_key
        if not api_key:
            await send_json_safe(
                {
                    "type": "error",
                    "message": "Gemini Live requires a GEMINI_API_KEY. Falling back to local Faster-Whisper.",
                }
            )
            state.engine = "whisper"
            return

        async def on_gemini_text(text: str, is_final: bool) -> None:
            nonlocal gemini_latest_partial
            cleaned = text.strip()
            if not cleaned:
                return
            if is_final:
                gemini_latest_partial = cleaned
                await finalize_current_utterance()
            else:
                gemini_latest_partial = cleaned
                await send_json_safe(
                    {
                        "type": "partial",
                        "text": cleaned,
                        "language": state.language_mode,
                        "engine": f"gemini-live ({state.gemini_model})",
                    }
                )

        async def on_gemini_error(msg: str) -> None:
            await send_json_safe({"type": "error", "message": msg})

        async def on_gemini_activity(status_name: str) -> None:
            await send_json_safe({"type": "status", "status": status_name})

        gemini_session = GeminiLiveSession(
            api_key=api_key,
            model=state.gemini_model,
            language_mode=state.language_mode,
            on_transcript=on_gemini_text,
            on_error=on_gemini_error,
            on_activity=on_gemini_activity,
        )
        await gemini_session.connect()

    await send_json_safe(
        {
            "type": "ready",
            "engine": state.engine,
            "language_mode": state.language_mode,
            "model_size": state.model_size,
        }
    )

    active_tasks: set[asyncio.Task] = set()

    def _spawn(coro) -> None:
        task = asyncio.create_task(coro)
        active_tasks.add(task)
        task.add_done_callback(active_tasks.discard)

    try:
        while True:
            message = await websocket.receive()
            if message.get("type") == "websocket.disconnect":
                break

            if "text" in message and message["text"] is not None:
                try:
                    data = json.loads(message["text"])
                except json.JSONDecodeError:
                    continue

                msg_type = data.get("type")
                if msg_type == "config":
                    prev_conn_key = (
                        state.engine,
                        state.gemini_model,
                        state.language_mode,
                        state.gemini_api_key,
                    )
                    state.engine = data.get("engine", state.engine)
                    state.language_mode = data.get("language_mode", state.language_mode)
                    state.model_size = data.get("model_size", state.model_size)
                    if data.get("gemini_model"):
                        state.gemini_model = str(data["gemini_model"]).strip()
                    state.task = data.get("task", state.task)
                    state.auto_save = bool(data.get("auto_save", state.auto_save))
                    if data.get("gemini_api_key"):
                        state.gemini_api_key = str(data["gemini_api_key"]).strip()

                    new_conn_key = (
                        state.engine,
                        state.gemini_model,
                        state.language_mode,
                        state.gemini_api_key,
                    )
                    if state.engine == "gemini" and (gemini_session is None or new_conn_key != prev_conn_key):
                        try:
                            await start_gemini_if_requested()
                        except Exception as exc:
                            await send_json_safe(
                                {
                                    "type": "error",
                                    "message": f"Failed to connect Gemini Live ({exc}). Using Faster-Whisper.",
                                }
                            )
                            state.engine = "whisper"
                    elif state.engine != "gemini" and gemini_session is not None:
                        await gemini_session.close()
                        gemini_session = None

                    await send_json_safe(
                        {
                            "type": "status",
                            "status": "listening",
                            "engine": state.engine,
                            "language_mode": state.language_mode,
                            "model_size": state.model_size,
                        }
                    )

                elif msg_type in ("flush", "stop"):
                    await finalize_current_utterance()
                    if msg_type == "stop":
                        await send_json_safe({"type": "status", "status": "stopped"})

            elif "bytes" in message and message["bytes"] is not None:
                raw_bytes: bytes = message["bytes"]
                if len(raw_bytes) < 4:
                    continue
                chunk = np.frombuffer(raw_bytes, dtype="<f4").copy()

                if state.engine == "gemini" and gemini_session is not None:
                    await gemini_session.send_audio(chunk)
                    continue

                # Self-deployed Faster-Whisper real-time VAD + sliding buffer
                now = time.monotonic()
                rms = float(np.sqrt(np.mean(chunk**2))) if len(chunk) else 0.0
                is_speech = rms >= settings.vad_energy_threshold

                if is_speech:
                    if not state.speech_active:
                        state.speech_active = True
                        state.last_partial_time = now
                        await send_json_safe({"type": "status", "status": "speech_detected"})
                    state.last_speech_time = now
                    state.append_chunk(chunk)
                elif state.speech_active:
                    # Keep trailing silence briefly so word endings aren't clipped
                    state.append_chunk(chunk)

                if not state.speech_active:
                    continue

                buffered_sec = state.total_samples / settings.sample_rate
                silence_elapsed = now - state.last_speech_time

                if (
                    silence_elapsed >= settings.silence_timeout_sec
                    or buffered_sec >= settings.max_utterance_sec
                ):
                    audio = state.snapshot_audio()
                    state.clear_buffer()
                    if len(audio) >= int(settings.min_speech_sec * settings.sample_rate):
                        _spawn(run_whisper_pass(audio, is_final=True))
                elif (
                    (now - state.last_partial_time) >= settings.partial_interval_sec
                    and buffered_sec >= settings.min_speech_sec
                    and not state.inference_running
                ):
                    state.last_partial_time = now
                    audio = state.snapshot_audio()
                    _spawn(run_whisper_pass(audio, is_final=False))

    except WebSocketDisconnect:
        logger.debug("WebSocket client disconnected.")
    finally:
        state.closed = True
        for t in list(active_tasks):
            t.cancel()
        if gemini_session is not None:
            await gemini_session.close()
