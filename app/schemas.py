"""Pydantic schemas for REST API requests and responses."""

from datetime import datetime
from pydantic import BaseModel, ConfigDict, Field, computed_field


class TranscriptionBase(BaseModel):
    """Shared fields for transcription creation and updates."""

    title: str = Field(..., min_length=1, max_length=200)
    text: str = Field(..., min_length=1)
    language: str = Field(default="auto", max_length=32)
    detected_language: str | None = Field(default=None, max_length=32)
    language_probability: float | None = Field(default=None, ge=0.0, le=1.0)
    engine: str = Field(default="manual", max_length=64)
    duration_seconds: float = Field(default=0.0, ge=0.0)
    notes: str | None = None
    is_pinned: bool = False


class TranscriptionCreate(TranscriptionBase):
    """Payload to create a new transcription entry."""


class TranscriptionUpdate(BaseModel):
    """Partial update payload for modifying an existing transcription."""

    title: str | None = Field(default=None, min_length=1, max_length=200)
    text: str | None = Field(default=None, min_length=1)
    language: str | None = Field(default=None, max_length=32)
    detected_language: str | None = Field(default=None, max_length=32)
    notes: str | None = None
    is_pinned: bool | None = None


class TranscriptionResponse(TranscriptionBase):
    """Serialized transcription record returned by the API."""

    id: int
    created_at: datetime
    updated_at: datetime

    model_config = ConfigDict(from_attributes=True)

    @computed_field
    @property
    def word_count(self) -> int:
        """Count whitespace-delimited words in the transcript."""
        return len(self.text.split())


class TranscriptionListResponse(BaseModel):
    """Paginated list response with summary statistics."""

    items: list[TranscriptionResponse]
    total: int
    total_duration_seconds: float
    languages: list[str]


class TTSRequest(BaseModel):
    """Request payload for backend text-to-speech synthesis."""

    text: str = Field(..., min_length=1, max_length=2000)
    rate: int = Field(default=175, ge=80, le=320)


class HealthResponse(BaseModel):
    """Service readiness and active engine status."""

    status: str
    whisper_loaded: bool
    whisper_model: str
    gemini_configured: bool
    tts_available: bool
