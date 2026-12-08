# PolyGlot STT — Real-Time Multilingual Speech-to-Text

A Python FastAPI web application for **real-time multilingual speech-to-text transcription** (including Hindi + English / Hinglish code-switching), backed by a **SQLite database** and a full **CRUD Transcription History Dashboard**.

## Key Features

- **Self-Deployed Open-Source STT (Default)**: Uses [`faster-whisper`](https://github.com/SYSTRAN/faster-whisper) (CTranslate2) locally on CPU/GPU with zero external API keys required. Supports 99+ languages and mixed Hindi + English (`hinglish`) prompting.
- **Optional Gemini Live API Mode**: Includes a WebSocket adapter (`app/services/gemini_live_stt.py`) if you choose to provide a `GEMINI_API_KEY`.
- **Real-Time Audio Streaming**: Browser `AudioWorklet` downsamples microphone input to 16 kHz mono float32 PCM and streams chunks over WebSockets (`/ws/transcribe`) with energy-based Voice Activity Detection (VAD) and live partial + finalized transcripts.
- **SQLite Persistence & Full CRUD Dashboard**:
  - **Create**: Auto-saves finalized real-time sentences, supports manual entries, and supports audio file uploads (`.wav`, `.mp3`, `.webm`, `.ogg`, `.m4a`).
  - **Read**: Search across titles, transcript text, and notes; filter by detected language or pinned status; view aggregate duration & word counts.
  - **Update**: Edit titles, transcript text, language tags, notes, and pin/unpin entries.
  - **Delete**: Single-record delete and bulk delete.
  - **Export**: Download transcripts as JSON, CSV, or TXT.
- **Offline Open-Source TTS Playback**: Optional `pyttsx3` text-to-speech endpoint (`POST /api/tts`) with browser `speechSynthesis` fallback.

## Project Structure

```text
realtime-stt-app/
├── app/
│   ├── main.py                  # FastAPI app, lifespan warmup, static serving
│   ├── config.py                # Pydantic settings (.env support)
│   ├── database.py              # SQLAlchemy engine & SQLite WAL setup
│   ├── models.py                # Transcription ORM model
│   ├── schemas.py               # Pydantic request/response schemas
│   ├── dependencies.py          # Singleton service providers
│   ├── routers/
│   │   ├── transcriptions.py    # REST CRUD, export, file upload, TTS endpoints
│   │   └── ws_transcribe.py     # Real-time WebSocket audio streaming + VAD
│   ├── services/
│   │   ├── stt_base.py          # STTEngine abstract interface
│   │   ├── whisper_stt.py       # Faster-Whisper multilingual service
│   │   ├── gemini_live_stt.py   # Optional Gemini Live WebSocket adapter
│   │   ├── tts_service.py       # Offline pyttsx3 WAV synthesis
│   │   └── repository.py        # Database CRUD & query helpers
│   └── static/
│       ├── index.html
│       ├── styles.css
│       ├── app.js
│       └── audio-processor.js   # AudioWorklet 16 kHz PCM downsampler
├── tests/
│   └── test_app.py              # API, DB CRUD, file upload & WebSocket tests
├── requirements.txt
└── .env.example
```

## Setup & Running Locally

```powershell
cd realtime-stt-app
.\.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

For development auto-reload, scope the watcher to `app` so `.venv` does not trigger restarts:

```powershell
.\.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload --reload-dir app
```

Open `http://127.0.0.1:8000` in Chrome or Edge and allow microphone access.

> **First run note:** On first startup, `faster-whisper` downloads the `base` multilingual model (~145 MB) from Hugging Face and caches it locally. Subsequent launches start in seconds.

## Running Tests

```powershell
cd realtime-stt-app
.\.venv\Scripts\pytest.exe -v
```
