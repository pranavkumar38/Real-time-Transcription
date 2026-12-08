"""Database repository functions for Transcription CRUD and filtering."""

from __future__ import annotations

from sqlalchemy import asc, desc, func, or_, select
from sqlalchemy.orm import Session

from app.models import Transcription
from app.schemas import TranscriptionCreate, TranscriptionUpdate


def generate_auto_title(text: str, max_words: int = 7) -> str:
    """Build a concise readable title from the opening words of a transcript."""
    words = text.strip().split()
    if not words:
        return "Untitled Transcription"
    snippet = " ".join(words[:max_words])
    if len(words) > max_words:
        snippet += "..."
    return snippet[:200]


def create_transcription(db: Session, payload: TranscriptionCreate) -> Transcription:
    """Insert and return a new Transcription record."""
    record = Transcription(
        title=payload.title.strip() or generate_auto_title(payload.text),
        text=payload.text.strip(),
        language=payload.language,
        detected_language=payload.detected_language,
        language_probability=payload.language_probability,
        engine=payload.engine,
        duration_seconds=payload.duration_seconds,
        notes=payload.notes,
        is_pinned=payload.is_pinned,
    )
    db.add(record)
    db.commit()
    db.refresh(record)
    return record


def get_transcription(db: Session, transcription_id: int) -> Transcription | None:
    """Fetch a single transcription by primary key."""
    return db.get(Transcription, transcription_id)


def list_transcriptions(
    db: Session,
    search: str | None = None,
    language: str | None = None,
    pinned_only: bool = False,
    sort_by: str = "created_at",
    sort_order: str = "desc",
    limit: int = 50,
    offset: int = 0,
) -> tuple[list[Transcription], int, float, list[str]]:
    """Query transcriptions with search, language filter, sorting, and summary stats."""
    stmt = select(Transcription)
    count_stmt = select(func.count(Transcription.id))
    duration_stmt = select(func.coalesce(func.sum(Transcription.duration_seconds), 0.0))

    filters = []
    if search and search.strip():
        pattern = f"%{search.strip()}%"
        filters.append(
            or_(
                Transcription.title.ilike(pattern),
                Transcription.text.ilike(pattern),
                Transcription.notes.ilike(pattern),
            )
        )
    if language and language.strip() and language != "all":
        filters.append(
            or_(
                Transcription.language == language,
                Transcription.detected_language == language,
            )
        )
    if pinned_only:
        filters.append(Transcription.is_pinned.is_(True))

    if filters:
        stmt = stmt.where(*filters)
        count_stmt = count_stmt.where(*filters)
        duration_stmt = duration_stmt.where(*filters)

    sort_col = {
        "created_at": Transcription.created_at,
        "updated_at": Transcription.updated_at,
        "title": Transcription.title,
        "duration_seconds": Transcription.duration_seconds,
    }.get(sort_by, Transcription.created_at)

    order_fn = asc if sort_order.lower() == "asc" else desc
    stmt = stmt.order_by(desc(Transcription.is_pinned), order_fn(sort_col)).offset(offset).limit(limit)

    items = list(db.scalars(stmt).all())
    total = int(db.scalar(count_stmt) or 0)
    total_duration = float(db.scalar(duration_stmt) or 0.0)

    lang_rows = db.scalars(
        select(func.coalesce(Transcription.detected_language, Transcription.language)).distinct()
    ).all()
    languages = sorted({lang for lang in lang_rows if lang})

    return items, total, total_duration, languages


def update_transcription(
    db: Session,
    record: Transcription,
    payload: TranscriptionUpdate,
) -> Transcription:
    """Apply partial updates to an existing Transcription record."""
    updates = payload.model_dump(exclude_unset=True)
    for field, value in updates.items():
        if isinstance(value, str) and field in ("title", "text"):
            value = value.strip()
        setattr(record, field, value)
    db.add(record)
    db.commit()
    db.refresh(record)
    return record


def delete_transcription(db: Session, record: Transcription) -> None:
    """Delete a single Transcription record."""
    db.delete(record)
    db.commit()


def bulk_delete_transcriptions(db: Session, ids: list[int]) -> int:
    """Delete multiple transcriptions by ID and return count removed."""
    if not ids:
        return 0
    rows = list(db.scalars(select(Transcription).where(Transcription.id.in_(ids))).all())
    for row in rows:
        db.delete(row)
    db.commit()
    return len(rows)
