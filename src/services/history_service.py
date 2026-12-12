"""Recognition history and practice records. All reads/writes are scoped to a user_id."""
from __future__ import annotations

from datetime import datetime
from typing import List, Optional

import pandas as pd
from sqlalchemy import func, select

from src.config import MODES
from src.db.database import Database
from src.db.models import PracticeAttempt, PracticeSession, RecognitionRecord, UserSettings, utcnow

SOURCES = ("live", "snapshot", "upload")


def record_recognition(db: Database, user_id: int, mode: str, label: str, confidence: float,
                       source: str = "live") -> bool:
    """Store one confirmed recognition. Returns False (and stores nothing) if history is switched off."""
    if mode not in MODES or source not in SOURCES or not label:
        raise ValueError("Invalid recognition record.")
    with db.session() as s:
        prefs = s.get(UserSettings, user_id)
        if prefs is not None and not prefs.save_history:
            return False
        s.add(RecognitionRecord(user_id=user_id, mode=mode, label=label,
                                confidence=float(min(max(confidence, 0.0), 1.0)), source=source))
        return True


def clear_recognition_history(db: Database, user_id: int) -> int:
    with db.session() as s:
        rows = s.scalars(select(RecognitionRecord).where(RecognitionRecord.user_id == user_id)).all()
        for row in rows:
            s.delete(row)
        return len(rows)


# ------------------------------------------------------------------ practice
def start_practice_session(db: Database, user_id: int, mode: str, planned_questions: int) -> int:
    if mode not in MODES:
        raise ValueError("Unknown mode")
    with db.session() as s:
        session = PracticeSession(user_id=user_id, mode=mode, planned_questions=planned_questions)
        s.add(session)
        s.flush()
        return session.id


def record_practice_attempt(db: Database, user_id: int, session_id: int, target: str,
                            predicted: Optional[str], confidence: float, correct: bool) -> None:
    with db.session() as s:
        session = s.get(PracticeSession, session_id)
        if session is None or session.user_id != user_id:       # never write into someone else's session
            raise PermissionError("Practice session does not belong to this user.")
        s.add(PracticeAttempt(session_id=session_id, user_id=user_id, mode=session.mode, target=target,
                              predicted=predicted, confidence=float(confidence), correct=bool(correct)))


def finish_practice_session(db: Database, user_id: int, session_id: int) -> None:
    with db.session() as s:
        session = s.get(PracticeSession, session_id)
        if session is not None and session.user_id == user_id and session.ended_at is None:
            session.ended_at = utcnow()


# ------------------------------------------------------------------ queries (DataFrames for analytics)
def recognition_frame(db: Database, user_id: int, since: Optional[datetime] = None) -> pd.DataFrame:
    cols = ["mode", "label", "confidence", "source", "created_at"]
    with db.session() as s:
        q = select(*[getattr(RecognitionRecord, c) for c in cols]).where(RecognitionRecord.user_id == user_id)
        if since is not None:
            q = q.where(RecognitionRecord.created_at >= since)
        rows = s.execute(q.order_by(RecognitionRecord.created_at)).all()
    return pd.DataFrame(rows, columns=cols)


def practice_frame(db: Database, user_id: int, since: Optional[datetime] = None) -> pd.DataFrame:
    cols = ["session_id", "mode", "target", "predicted", "confidence", "correct", "created_at"]
    with db.session() as s:
        q = select(*[getattr(PracticeAttempt, c) for c in cols]).where(PracticeAttempt.user_id == user_id)
        if since is not None:
            q = q.where(PracticeAttempt.created_at >= since)
        rows = s.execute(q.order_by(PracticeAttempt.created_at)).all()
    return pd.DataFrame(rows, columns=cols)


def count_sessions(db: Database, user_id: int) -> int:
    with db.session() as s:
        return int(s.scalar(select(func.count(PracticeSession.id)).where(PracticeSession.user_id == user_id)) or 0)
