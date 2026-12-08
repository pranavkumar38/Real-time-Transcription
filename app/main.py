"""FastAPI application entrypoint and static dashboard mounting."""

from __future__ import annotations

import asyncio
import logging
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from app.config import get_settings
from app.database import init_db
from app.dependencies import get_tts_service, get_whisper_service
from app.routers import transcriptions, ws_transcribe
from app.schemas import HealthResponse

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)

STATIC_DIR = Path(__file__).resolve().parent / "static"


@asynccontextmanager
async def lifespan(_app: FastAPI):
    """Initialize SQLite schema and warm up Whisper model in background."""
    init_db()
    whisper = get_whisper_service()
    # Warm up model in background so server boots instantly while model loads/caches
    warmup_task = asyncio.create_task(asyncio.to_thread(_safe_warmup, whisper))
    try:
        yield
    finally:
        warmup_task.cancel()


def _safe_warmup(whisper) -> None:
    try:
        whisper.ensure_loaded()
    except Exception as exc:
        logger.warning("Background Whisper warmup deferred: %s", exc)


settings = get_settings()
app = FastAPI(
    title=settings.app_name,
    version="1.0.0",
    description="Real-time multilingual Speech-to-Text web service with SQLite CRUD dashboard.",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(transcriptions.router)
app.include_router(ws_transcribe.router)

if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.get("/api/health", response_model=HealthResponse, tags=["health"])
def health_check() -> HealthResponse:
    """Return service health, STT readiness, and TTS availability."""
    whisper = get_whisper_service()
    tts = get_tts_service()
    return HealthResponse(
        status="ok",
        whisper_loaded=whisper.is_ready(),
        whisper_model=whisper.model_size,
        gemini_configured=bool(settings.gemini_api_key),
        tts_available=tts.is_available(),
    )


@app.get("/", include_in_schema=False)
def serve_dashboard() -> FileResponse:
    """Serve the single-page Speech-to-Text web application."""
    return FileResponse(STATIC_DIR / "index.html")
