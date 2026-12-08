"""REST API endpoints for Transcription CRUD, export, file transcription, and TTS."""

from __future__ import annotations

import asyncio
import csv
import io
import json
import wave
from typing import Literal

import numpy as np
from fastapi import APIRouter, Depends, File, Form, HTTPException, Query, Response, UploadFile, status
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from app.database import get_db
from app.dependencies import get_tts_service, get_whisper_service
from app.schemas import (
    TTSRequest,
    TranscriptionCreate,
    TranscriptionListResponse,
    TranscriptionResponse,
    TranscriptionUpdate,
)
from app.services import repository
from app.services.tts_service import TTSService
from app.services.whisper_stt import WhisperSTTService

router = APIRouter(prefix="/api", tags=["transcriptions"])


class BulkDeleteRequest(BaseModel):
    """List of transcription IDs to delete."""

    ids: list[int] = Field(..., min_length=1)


def _decode_audio_bytes(raw_bytes: bytes, filename: str) -> tuple[np.ndarray, int]:
    """Decode uploaded audio (WAV/MP3/WebM/OGG/M4A) into 16 kHz mono float32 PCM."""
    # Fast path for standard PCM WAV via stdlib wave
    if filename.lower().endswith(".wav"):
        try:
            with wave.open(io.BytesIO(raw_bytes), "rb") as wf:
                sr = wf.getframerate()
                channels = wf.getnchannels()
                sampwidth = wf.getsampwidth()
                frames = wf.readframes(wf.getnframes())
            if sampwidth == 2:
                audio = np.frombuffer(frames, dtype="<i2").astype(np.float32) / 32768.0
            elif sampwidth == 4:
                audio = np.frombuffer(frames, dtype="<i4").astype(np.float32) / 2147483648.0
            elif sampwidth == 1:
                audio = (np.frombuffer(frames, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
            else:
                raise ValueError(f"Unsupported WAV sample width: {sampwidth}")
            if channels > 1:
                audio = audio.reshape(-1, channels).mean(axis=1)
            return audio, int(sr)
        except Exception:
            pass

    # General decoding via PyAV (bundled with faster-whisper, no system ffmpeg binary required)
    try:
        import av

        container = av.open(io.BytesIO(raw_bytes))
        audio_stream = next((s for s in container.streams if s.type == "audio"), None)
        if audio_stream is None:
            raise ValueError("No audio stream found in uploaded file.")

        resampler = av.AudioResampler(format="flt", layout="mono", rate=16000)
        chunks: list[np.ndarray] = []
        for frame in container.decode(audio_stream):
            resampled_frames = resampler.resample(frame)
            if not isinstance(resampled_frames, list):
                resampled_frames = [resampled_frames]
            for rf in resampled_frames:
                arr = rf.to_ndarray().reshape(-1).astype(np.float32)
                chunks.append(arr)

        if not chunks:
            raise ValueError("Uploaded audio file contains zero samples.")
        return np.concatenate(chunks), 16000
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Unsupported or corrupt audio file '{filename}': {exc}",
        ) from exc


@router.get("/transcriptions", response_model=TranscriptionListResponse)
def list_transcriptions(
    search: str | None = Query(default=None, description="Search in title, text, or notes"),
    language: str | None = Query(default=None, description="Filter by language code"),
    pinned_only: bool = Query(default=False),
    sort_by: Literal["created_at", "updated_at", "title", "duration_seconds"] = "created_at",
    sort_order: Literal["asc", "desc"] = "desc",
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
    db: Session = Depends(get_db),
) -> TranscriptionListResponse:
    """List transcriptions with search, filtering, sorting, and aggregate stats."""
    items, total, total_duration, languages = repository.list_transcriptions(
        db=db,
        search=search,
        language=language,
        pinned_only=pinned_only,
        sort_by=sort_by,
        sort_order=sort_order,
        limit=limit,
        offset=offset,
    )
    return TranscriptionListResponse(
        items=[TranscriptionResponse.model_validate(item) for item in items],
        total=total,
        total_duration_seconds=round(total_duration, 2),
        languages=languages,
    )


@router.get("/transcriptions/export")
def export_transcriptions(
    format: Literal["json", "txt", "csv"] = Query(default="json"),
    search: str | None = Query(default=None),
    language: str | None = Query(default=None),
    db: Session = Depends(get_db),
) -> Response:
    """Export stored transcriptions as downloadable JSON, TXT, or CSV."""
    items, _, _, _ = repository.list_transcriptions(
        db=db, search=search, language=language, limit=1000, offset=0
    )

    if format == "json":
        payload = [TranscriptionResponse.model_validate(item).model_dump(mode="json") for item in items]
        return Response(
            content=json.dumps(payload, indent=2, ensure_ascii=False),
            media_type="application/json; charset=utf-8",
            headers={"Content-Disposition": 'attachment; filename="transcriptions.json"'},
        )

    if format == "csv":
        buf = io.StringIO()
        writer = csv.writer(buf)
        writer.writerow(
            [
                "id",
                "title",
                "text",
                "language",
                "detected_language",
                "engine",
                "duration_seconds",
                "is_pinned",
                "notes",
                "created_at",
            ]
        )
        for item in items:
            writer.writerow(
                [
                    item.id,
                    item.title,
                    item.text,
                    item.language,
                    item.detected_language or "",
                    item.engine,
                    round(item.duration_seconds, 2),
                    item.is_pinned,
                    item.notes or "",
                    item.created_at.isoformat(),
                ]
            )
        return Response(
            content=buf.getvalue().encode("utf-8-sig"),
            media_type="text/csv; charset=utf-8",
            headers={"Content-Disposition": 'attachment; filename="transcriptions.csv"'},
        )

    lines = []
    for item in items:
        lang = item.detected_language or item.language
        lines.append(f"[{item.created_at.isoformat()}] ({lang}) {item.title}")
        lines.append(item.text)
        if item.notes:
            lines.append(f"Notes: {item.notes}")
        lines.append("-" * 60)
    return Response(
        content="\n".join(lines).encode("utf-8"),
        media_type="text/plain; charset=utf-8",
        headers={"Content-Disposition": 'attachment; filename="transcriptions.txt"'},
    )


@router.post("/transcriptions", response_model=TranscriptionResponse, status_code=status.HTTP_201_CREATED)
def create_transcription(
    payload: TranscriptionCreate,
    db: Session = Depends(get_db),
) -> TranscriptionResponse:
    """Create a new transcription entry manually."""
    record = repository.create_transcription(db, payload)
    return TranscriptionResponse.model_validate(record)


@router.get("/transcriptions/{transcription_id}", response_model=TranscriptionResponse)
def get_transcription(
    transcription_id: int,
    db: Session = Depends(get_db),
) -> TranscriptionResponse:
    """Retrieve a single transcription by ID."""
    record = repository.get_transcription(db, transcription_id)
    if record is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Transcription not found")
    return TranscriptionResponse.model_validate(record)


@router.patch("/transcriptions/{transcription_id}", response_model=TranscriptionResponse)
def update_transcription(
    transcription_id: int,
    payload: TranscriptionUpdate,
    db: Session = Depends(get_db),
) -> TranscriptionResponse:
    """Update title, transcript text, language tag, notes, or pinned state."""
    record = repository.get_transcription(db, transcription_id)
    if record is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Transcription not found")
    updated = repository.update_transcription(db, record, payload)
    return TranscriptionResponse.model_validate(updated)


@router.delete("/transcriptions/{transcription_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_transcription(
    transcription_id: int,
    db: Session = Depends(get_db),
) -> Response:
    """Delete a transcription by ID."""
    record = repository.get_transcription(db, transcription_id)
    if record is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Transcription not found")
    repository.delete_transcription(db, record)
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@router.post("/transcriptions/bulk-delete")
def bulk_delete_transcriptions(
    payload: BulkDeleteRequest,
    db: Session = Depends(get_db),
) -> dict[str, int]:
    """Delete multiple transcriptions by ID."""
    deleted = repository.bulk_delete_transcriptions(db, payload.ids)
    return {"deleted": deleted}


@router.post("/transcribe-file", response_model=TranscriptionResponse, status_code=status.HTTP_201_CREATED)
async def transcribe_uploaded_file(
    file: UploadFile = File(...),
    language_mode: str = Form(default="hinglish"),
    task: str = Form(default="transcribe"),
    title: str | None = Form(default=None),
    save_to_db: bool = Form(default=True),
    db: Session = Depends(get_db),
    whisper: WhisperSTTService = Depends(get_whisper_service),
) -> TranscriptionResponse:
    """Transcribe an uploaded audio file with Faster-Whisper and persist to DB."""
    raw = await file.read()
    if not raw:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Uploaded file is empty.")

    audio, sr = _decode_audio_bytes(raw, file.filename or "audio.wav")
    if sr != 16000 and len(audio) > 0:
        new_len = max(1, int(round(len(audio) * 16000 / sr)))
        old_idx = np.linspace(0.0, 1.0, num=len(audio), endpoint=False)
        new_idx = np.linspace(0.0, 1.0, num=new_len, endpoint=False)
        audio = np.interp(new_idx, old_idx, audio).astype(np.float32)

    result = await asyncio.to_thread(
        whisper.transcribe_audio,
        audio,
        16000,
        language_mode,
        task,
        True,
    )

    text = result.text.strip()
    if not text:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="No intelligible speech detected in the uploaded audio.",
        )

    final_title = (title or "").strip() or repository.generate_auto_title(text)
    payload = TranscriptionCreate(
        title=final_title,
        text=text,
        language=language_mode,
        detected_language=result.language,
        language_probability=result.language_probability,
        engine=result.engine,
        duration_seconds=round(result.duration_seconds, 2),
        notes=f"Uploaded file: {file.filename}",
    )
    if save_to_db:
        record = repository.create_transcription(db, payload)
        return TranscriptionResponse.model_validate(record)

    # Return an unsaved preview object if save_to_db=False
    from datetime import datetime, timezone

    now = datetime.now(timezone.utc)
    return TranscriptionResponse(
        id=0,
        created_at=now,
        updated_at=now,
        **payload.model_dump(),
    )


@router.post("/tts")
async def synthesize_speech(
    payload: TTSRequest,
    tts: TTSService = Depends(get_tts_service),
) -> Response:
    """Synthesize speech audio (WAV) from transcript text using open-source pyttsx3."""
    if not tts.is_available():
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Offline TTS backend (pyttsx3) is unavailable on this host.",
        )
    try:
        wav_bytes = await asyncio.to_thread(tts.synthesize_wav, payload.text, payload.rate)
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"TTS synthesis failed: {exc}",
        ) from exc

    return Response(content=wav_bytes, media_type="audio/wav")
