"""Automated test suite covering CRUD API, multilingual persistence, file upload, and WebSocket STT."""

from __future__ import annotations

import io
import json
import wave
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from app import database as db_module
from app.database import Base, get_db
from app.dependencies import get_whisper_service
from app.main import app
from app.services.stt_base import TranscriptSegment, TranscriptionResult


class FakeWhisperService:
    """Deterministic in-memory STT stub for fast API & WebSocket tests."""

    model_size = "base"

    def is_ready(self) -> bool:
        return True

    def ensure_loaded(self, model_size: str | None = None):
        return self

    def transcribe_audio(
        self,
        audio: np.ndarray,
        sample_rate: int = 16000,
        language_mode: str = "hinglish",
        task: str = "transcribe",
        vad_filter: bool = False,
        model_size: str | None = None,
    ) -> TranscriptionResult:
        duration = float(len(audio) / sample_rate)
        return TranscriptionResult(
            text="नमस्ते everyone, today's meeting is going great.",
            language="hi",
            language_probability=0.91,
            duration_seconds=duration,
            engine="faster-whisper (stub)",
            segments=[
                TranscriptSegment(
                    start=0.0,
                    end=duration,
                    text="नमस्ते everyone, today's meeting is going great.",
                )
            ],
        )


@pytest.fixture()
def client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Provide an isolated SQLite DB and mocked Whisper service per test."""
    db_file = tmp_path / "test_transcriptions.db"
    test_engine = create_engine(
        f"sqlite:///{db_file.as_posix()}",
        connect_args={"check_same_thread": False},
        future=True,
    )
    TestingSessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=test_engine, future=True)
    Base.metadata.create_all(bind=test_engine)

    def override_get_db():
        db = TestingSessionLocal()
        try:
            yield db
        finally:
            db.close()

    fake_whisper = FakeWhisperService()
    monkeypatch.setattr(db_module, "engine", test_engine)
    monkeypatch.setattr(db_module, "SessionLocal", TestingSessionLocal)
    app.dependency_overrides[get_db] = override_get_db
    app.dependency_overrides[get_whisper_service] = lambda: fake_whisper
    # Also ensure ws_transcribe uses fake_whisper without downloading model during unit tests
    monkeypatch.setattr("app.routers.ws_transcribe.get_whisper_service", lambda: fake_whisper)
    monkeypatch.setattr("app.main.get_whisper_service", lambda: fake_whisper)

    with TestClient(app) as test_client:
        yield test_client

    app.dependency_overrides.clear()
    test_engine.dispose()


def _make_wav_bytes(duration_sec: float = 1.0, sample_rate: int = 16000) -> bytes:
    t = np.linspace(0, duration_sec, int(sample_rate * duration_sec), endpoint=False)
    tone = (0.25 * np.sin(2 * np.pi * 440.0 * t) * 32767).astype("<i2")
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(tone.tobytes())
    return buf.getvalue()


def test_health_and_dashboard_served(client: TestClient) -> None:
    resp = client.get("/api/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert body["whisper_loaded"] is True

    home = client.get("/")
    assert home.status_code == 200
    assert "PolyGlot STT" in home.text


def test_crud_lifecycle_with_multilingual_text(client: TestClient) -> None:
    # Create
    create_resp = client.post(
        "/api/transcriptions",
        json={
            "title": "Hinglish Standup",
            "text": "आज का sprint review बहुत productive था, we shipped the feature!",
            "language": "hinglish",
            "detected_language": "hi",
            "language_probability": 0.88,
            "engine": "faster-whisper (base)",
            "duration_seconds": 4.2,
            "notes": "Daily sync",
            "is_pinned": True,
        },
    )
    assert create_resp.status_code == 201
    created = create_resp.json()
    record_id = created["id"]
    assert created["word_count"] == 11
    assert created["is_pinned"] is True

    # Read single
    get_resp = client.get(f"/api/transcriptions/{record_id}")
    assert get_resp.status_code == 200
    assert "productive" in get_resp.json()["text"]

    # List & search
    list_resp = client.get("/api/transcriptions", params={"search": "sprint", "language": "hi"})
    assert list_resp.status_code == 200
    listed = list_resp.json()
    assert listed["total"] == 1
    assert listed["total_duration_seconds"] == pytest.approx(4.2, abs=0.01)

    # Update
    patch_resp = client.patch(
        f"/api/transcriptions/{record_id}",
        json={"title": "Updated Standup", "is_pinned": False, "notes": "Reviewed"},
    )
    assert patch_resp.status_code == 200
    updated = patch_resp.json()
    assert updated["title"] == "Updated Standup"
    assert updated["is_pinned"] is False
    assert updated["notes"] == "Reviewed"

    # Delete
    del_resp = client.delete(f"/api/transcriptions/{record_id}")
    assert del_resp.status_code == 204
    assert client.get(f"/api/transcriptions/{record_id}").status_code == 404


def test_bulk_delete_and_exports(client: TestClient) -> None:
    ids = []
    for i in range(3):
        r = client.post(
            "/api/transcriptions",
            json={"title": f"Note {i}", "text": f"Sentence number {i}", "language": "en"},
        )
        ids.append(r.json()["id"])

    for fmt, expected_ct in [
        ("json", "application/json"),
        ("csv", "text/csv"),
        ("txt", "text/plain"),
    ]:
        exp = client.get("/api/transcriptions/export", params={"format": fmt})
        assert exp.status_code == 200
        assert expected_ct in exp.headers["content-type"]

    bulk = client.post("/api/transcriptions/bulk-delete", json={"ids": ids[:2]})
    assert bulk.status_code == 200
    assert bulk.json()["deleted"] == 2

    remaining = client.get("/api/transcriptions").json()
    assert remaining["total"] == 1


def test_audio_file_upload_transcription(client: TestClient) -> None:
    wav_bytes = _make_wav_bytes(duration_sec=1.2)
    resp = client.post(
        "/api/transcribe-file",
        files={"file": ("sample_hinglish.wav", wav_bytes, "audio/wav")},
        data={"language_mode": "hinglish", "task": "transcribe", "save_to_db": "true"},
    )
    assert resp.status_code == 201
    data = resp.json()
    assert "नमस्ते" in data["text"]
    assert data["detected_language"] == "hi"
    assert data["duration_seconds"] == pytest.approx(1.2, abs=0.05)

    # Confirm persisted in DB
    listed = client.get("/api/transcriptions").json()
    assert listed["total"] == 1


def test_websocket_realtime_transcription_and_autosave(client: TestClient) -> None:
    with client.websocket_connect("/ws/transcribe") as ws:
        ready_msg = ws.receive_json()
        assert ready_msg["type"] == "ready"

        ws.send_text(
            json.dumps(
                {
                    "type": "config",
                    "engine": "whisper",
                    "language_mode": "hinglish",
                    "auto_save": True,
                }
            )
        )
        status_msg = ws.receive_json()
        assert status_msg["type"] == "status"
        assert status_msg["status"] == "listening"

        # Stream 0.8s of loud synthetic float32 PCM (triggers VAD speech_detected)
        t = np.linspace(0, 0.8, int(16000 * 0.8), endpoint=False, dtype=np.float32)
        pcm = (0.35 * np.sin(2 * np.pi * 300.0 * t)).astype("<f4")
        ws.send_bytes(pcm.tobytes())

        speech_msg = ws.receive_json()
        assert speech_msg["type"] == "status"
        assert speech_msg["status"] == "speech_detected"

        # Flush utterance immediately
        ws.send_text(json.dumps({"type": "flush"}))
        final_msg = ws.receive_json()
        assert final_msg["type"] == "final"
        assert "नमस्ते" in final_msg["text"]
        assert final_msg["saved_record"] is not None
        assert final_msg["saved_record"]["id"] >= 1

    # Verify auto-saved record exists in DB
    listed = client.get("/api/transcriptions").json()
    assert listed["total"] == 1


def test_tts_endpoint(client: TestClient) -> None:
    health = client.get("/api/health").json()
    if not health["tts_available"]:
        pytest.skip("pyttsx3 unavailable in this environment")
    resp = client.post("/api/tts", json={"text": "Hello from PolyGlot STT", "rate": 180})
    assert resp.status_code == 200
    assert resp.headers["content-type"] == "audio/wav"
    assert resp.content[:4] == b"RIFF"


def test_whisper_language_prompt_resolution_for_translate() -> None:
    from app.services.whisper_stt import HINGLISH_PROMPT, WhisperSTTService

    lang_tx, prompt_tx = WhisperSTTService._resolve_language_params("hinglish", "translate")
    assert lang_tx is None
    assert prompt_tx is not None
    assert prompt_tx != HINGLISH_PROMPT
    assert "English" in prompt_tx

    lang_tr, prompt_tr = WhisperSTTService._resolve_language_params("hinglish", "transcribe")
    assert lang_tr is None
    assert prompt_tr == HINGLISH_PROMPT


