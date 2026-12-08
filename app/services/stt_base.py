"""Shared interfaces and data structures for Speech-to-Text engines."""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
import numpy as np


@dataclass(slots=True)
class TranscriptSegment:
    """Single timed segment within a transcription result."""

    start: float
    end: float
    text: str


@dataclass(slots=True)
class TranscriptionResult:
    """Normalized output returned by any STT backend."""

    text: str
    language: str | None = None
    language_probability: float | None = None
    duration_seconds: float = 0.0
    engine: str = "unknown"
    segments: list[TranscriptSegment] = field(default_factory=list)


class STTEngine(ABC):
    """Abstract interface for speech-to-text engines."""

    @abstractmethod
    def is_ready(self) -> bool:
        """Return True if the engine is loaded and ready for inference."""

    @abstractmethod
    def transcribe_audio(
        self,
        audio: np.ndarray,
        sample_rate: int = 16000,
        language_mode: str = "hinglish",
        task: str = "transcribe",
        vad_filter: bool = False,
    ) -> TranscriptionResult:
        """Transcribe a 1D float32 PCM waveform normalized to [-1.0, 1.0]."""
