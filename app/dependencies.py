"""Shared service instances and FastAPI dependency providers."""

from functools import lru_cache

from app.config import get_settings
from app.services.tts_service import TTSService
from app.services.whisper_stt import WhisperSTTService


@lru_cache
def get_whisper_service() -> WhisperSTTService:
    """Return singleton Faster-Whisper STT service."""
    return WhisperSTTService(get_settings())


@lru_cache
def get_tts_service() -> TTSService:
    """Return singleton offline TTS service."""
    return TTSService()
