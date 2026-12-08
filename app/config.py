"""Application configuration loaded from environment variables and defaults."""

from functools import lru_cache
from pathlib import Path
from dotenv import load_dotenv
from pydantic_settings import BaseSettings, SettingsConfigDict


BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env", override=False)


class Settings(BaseSettings):
    """Runtime settings for the Speech-to-Text web service."""

    app_name: str = "PolyGlot Real-Time Speech-to-Text"
    database_url: str = f"sqlite:///{(BASE_DIR / 'transcriptions.db').as_posix()}"

    # Self-deployed open-source Faster-Whisper settings
    whisper_model_size: str = "base"
    whisper_device: str = "cpu"
    whisper_compute_type: str = "int8"

    # Optional Gemini Live API settings (if user supplies an API key)
    gemini_api_key: str | None = None
    gemini_live_model: str = "models/gemini-3.5-transcribe-live"

    # Real-time audio streaming & VAD parameters (16 kHz mono float32 PCM)
    sample_rate: int = 16000
    partial_interval_sec: float = 1.0
    silence_timeout_sec: float = 1.25
    max_utterance_sec: float = 25.0
    min_speech_sec: float = 0.45
    vad_energy_threshold: float = 0.008

    model_config = SettingsConfigDict(
        env_file=str(BASE_DIR / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )


@lru_cache
def get_settings() -> Settings:
    """Return cached application settings."""
    return Settings()
