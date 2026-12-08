"""Open-source offline Text-to-Speech helper using pyttsx3."""

from __future__ import annotations

import logging
import os
import tempfile
import threading
from pathlib import Path

logger = logging.getLogger(__name__)


class TTSService:
    """Synthesizes speech into WAV bytes using pyttsx3 (offline system voices)."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._available = self._probe_availability()

    @staticmethod
    def _probe_availability() -> bool:
        try:
            import pyttsx3  # noqa: F401
            return True
        except Exception:
            return False

    def is_available(self) -> bool:
        return self._available

    def synthesize_wav(self, text: str, rate: int = 175) -> bytes:
        """Render text to a temporary WAV file and return its raw bytes."""
        if not self._available:
            raise RuntimeError("pyttsx3 is not installed.")

        with self._lock:
            # Windows SAPI5 requires COM initialization inside worker threads
            com_initialized = False
            try:
                import pythoncom  # type: ignore

                pythoncom.CoInitialize()
                com_initialized = True
            except Exception:
                pass

            tmp_fd, tmp_path = tempfile.mkstemp(suffix=".wav")
            os.close(tmp_fd)
            try:
                import pyttsx3

                engine = pyttsx3.init()
                engine.setProperty("rate", rate)
                engine.save_to_file(text, tmp_path)
                engine.runAndWait()
                engine.stop()
                data = Path(tmp_path).read_bytes()
                if not data:
                    raise RuntimeError("TTS engine produced an empty audio file.")
                return data
            finally:
                try:
                    os.remove(tmp_path)
                except OSError:
                    pass
                if com_initialized:
                    try:
                        import pythoncom  # type: ignore

                        pythoncom.CoUninitialize()
                    except Exception:
                        pass
