"""Self-deployed open-source multilingual STT using Faster-Whisper (CTranslate2)."""

from __future__ import annotations

import logging
import threading
from typing import TYPE_CHECKING

import numpy as np

from app.config import Settings
from app.services.stt_base import STTEngine, TranscriptSegment, TranscriptionResult

if TYPE_CHECKING:
    from faster_whisper import WhisperModel

logger = logging.getLogger(__name__)

# Bilingual prompt encourages Whisper to preserve mixed Hindi & English (Hinglish) naturally.
HINGLISH_PROMPT = (
    "नमस्ते, आज हम Hindi और English mix करके बात कर रहे हैं। "
    "Hello, today we are speaking a natural mix of Hindi and English."
)


class WhisperSTTService(STTEngine):
    """Thread-safe wrapper around Faster-Whisper for streaming and batch transcription."""

    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._model_size = settings.whisper_model_size
        self._model: WhisperModel | None = None
        self._load_lock = threading.Lock()
        self._infer_lock = threading.Lock()
        self._load_error: str | None = None

    @property
    def model_size(self) -> str:
        return self._model_size

    @property
    def load_error(self) -> str | None:
        return self._load_error

    def is_ready(self) -> bool:
        return self._model is not None

    def ensure_loaded(self, model_size: str | None = None) -> WhisperModel:
        """Load the Faster-Whisper model lazily (or reload if size changed)."""
        target_size = model_size or self._model_size
        if self._model is not None and target_size == self._model_size:
            return self._model

        with self._load_lock:
            if self._model is not None and target_size == self._model_size:
                return self._model

            from faster_whisper import WhisperModel

            logger.info(
                "Loading Faster-Whisper model=%s device=%s compute_type=%s",
                target_size,
                self._settings.whisper_device,
                self._settings.whisper_compute_type,
            )
            try:
                self._model = WhisperModel(
                    target_size,
                    device=self._settings.whisper_device,
                    compute_type=self._settings.whisper_compute_type,
                )
                self._model_size = target_size
                self._load_error = None
                logger.info("Faster-Whisper model '%s' ready.", target_size)
                return self._model
            except Exception as exc:
                self._load_error = str(exc)
                logger.exception("Failed to load Faster-Whisper model '%s'", target_size)
                raise

    @staticmethod
    def _normalize_audio(audio: np.ndarray, sample_rate: int, target_rate: int = 16000) -> np.ndarray:
        """Convert audio to contiguous 1D float32 at 16 kHz."""
        if audio.ndim > 1:
            audio = np.mean(audio, axis=1)
        audio = audio.astype(np.float32, copy=False)
        if np.max(np.abs(audio), initial=0.0) > 1.0:
            # Handle int16-scaled arrays gracefully
            audio = np.clip(audio / 32768.0, -1.0, 1.0)
        if sample_rate != target_rate and len(audio) > 0:
            new_len = max(1, int(round(len(audio) * target_rate / sample_rate)))
            old_idx = np.linspace(0.0, 1.0, num=len(audio), endpoint=False)
            new_idx = np.linspace(0.0, 1.0, num=new_len, endpoint=False)
            audio = np.interp(new_idx, old_idx, audio).astype(np.float32)
        return np.ascontiguousarray(audio, dtype=np.float32)

    @staticmethod
    def _resolve_language_params(language_mode: str, task: str = "transcribe") -> tuple[str | None, str | None]:
        """Map UI language selection and task to Whisper language code and initial prompt."""
        mode = (language_mode or "hinglish").strip().lower()
        if task == "translate":
            lang = None if mode in ("auto", "", "hinglish", "hi-en", "hi+en") else mode
            return lang, "Translate the spoken Hindi and English into natural English."
        if mode in ("auto", ""):
            return None, None
        if mode in ("hinglish", "hi-en", "hi+en"):
            return None, HINGLISH_PROMPT
        return mode, None

    def transcribe_audio(
        self,
        audio: np.ndarray,
        sample_rate: int = 16000,
        language_mode: str = "hinglish",
        task: str = "transcribe",
        vad_filter: bool = False,
        model_size: str | None = None,
    ) -> TranscriptionResult:
        """Run Faster-Whisper transcription on an audio buffer."""
        waveform = self._normalize_audio(audio, sample_rate, target_rate=16000)
        duration = float(len(waveform) / 16000.0)
        if len(waveform) < 1600:  # < 0.1s
            return TranscriptionResult(
                text="",
                duration_seconds=duration,
                engine=f"faster-whisper ({self._model_size})",
            )

        model = self.ensure_loaded(model_size=model_size)
        normalized_task = task if task in ("transcribe", "translate") else "transcribe"
        language_code, initial_prompt = self._resolve_language_params(language_mode, normalized_task)

        with self._infer_lock:
            segments_iter, info = model.transcribe(
                waveform,
                language=language_code,
                task=normalized_task,
                initial_prompt=initial_prompt,
                beam_size=1 if not vad_filter else 3,
                best_of=1,
                temperature=0.0,
                condition_on_previous_text=False,
                vad_filter=vad_filter,
            )
            collected: list[TranscriptSegment] = []
            text_parts: list[str] = []
            for seg in segments_iter:
                cleaned = seg.text.strip()
                if cleaned:
                    collected.append(
                        TranscriptSegment(start=float(seg.start), end=float(seg.end), text=cleaned)
                    )
                    text_parts.append(cleaned)

        detected_lang = getattr(info, "language", None)
        lang_prob = getattr(info, "language_probability", None)
        return TranscriptionResult(
            text=" ".join(text_parts).strip(),
            language=detected_lang,
            language_probability=float(lang_prob) if lang_prob is not None else None,
            duration_seconds=duration,
            engine=f"faster-whisper ({self._model_size})",
            segments=collected,
        )
