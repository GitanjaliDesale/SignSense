"""Analytics computed from a user's stored records (pandas in, pandas out; no UI, no DB)."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Optional

import pandas as pd

PERIODS = {"Last 7 days": 7, "Last 30 days": 30, "All time": None}


def period_start(days: Optional[int], now: Optional[datetime] = None) -> Optional[datetime]:
    if days is None:
        return None
    return (now or datetime.now(timezone.utc).replace(tzinfo=None)) - timedelta(days=days)


def summary(recognitions: pd.DataFrame, practice: pd.DataFrame) -> dict:
    attempts = len(practice)
    correct = int(practice["correct"].sum()) if attempts else 0
    top = (recognitions["label"].value_counts().head(5) if len(recognitions) else pd.Series(dtype=int))
    return {
        "total_recognitions": int(len(recognitions)),
        "practice_attempts": attempts,
        "correct_attempts": correct,
        "practice_accuracy": (correct / attempts) if attempts else None,
        "top_signs": top,
    }


def activity_over_time(recognitions: pd.DataFrame) -> pd.DataFrame:
    """Recognitions per day."""
    if recognitions.empty:
        return pd.DataFrame(columns=["date", "count"])
    days = pd.to_datetime(recognitions["created_at"]).dt.date
    return days.value_counts().sort_index().rename_axis("date").reset_index(name="count")


def accuracy_trend(practice: pd.DataFrame) -> pd.DataFrame:
    """Practice accuracy per day (0-100) with the number of attempts behind each point."""
    if practice.empty:
        return pd.DataFrame(columns=["date", "accuracy", "attempts"])
    df = practice.assign(date=pd.to_datetime(practice["created_at"]).dt.date)
    grouped = df.groupby("date")["correct"].agg(["mean", "count"]).reset_index()
    return grouped.rename(columns={"mean": "accuracy", "count": "attempts"}).assign(
        accuracy=lambda g: g["accuracy"] * 100)


def mode_split(recognitions: pd.DataFrame) -> pd.DataFrame:
    if recognitions.empty:
        return pd.DataFrame(columns=["mode", "count"])
    return recognitions["mode"].value_counts().rename_axis("mode").reset_index(name="count")


def sign_frequency(recognitions: pd.DataFrame, top: int = 10) -> pd.DataFrame:
    if recognitions.empty:
        return pd.DataFrame(columns=["label", "count"])
    return recognitions["label"].value_counts().head(top).rename_axis("label").reset_index(name="count")


def practice_by_sign(practice: pd.DataFrame) -> pd.DataFrame:
    """Per-target attempts and accuracy, weakest signs first."""
    if practice.empty:
        return pd.DataFrame(columns=["target", "attempts", "accuracy"])
    grouped = practice.groupby("target")["correct"].agg(["count", "mean"]).reset_index()
    grouped.columns = ["target", "attempts", "accuracy"]
    grouped["accuracy"] *= 100
    return grouped.sort_values(["accuracy", "attempts"], ascending=[True, False]).reset_index(drop=True)


def recent_activity(recognitions: pd.DataFrame, limit: int = 8) -> pd.DataFrame:
    if recognitions.empty:
        return pd.DataFrame(columns=["when", "mode", "sign", "confidence"])
    df = recognitions.sort_values("created_at", ascending=False).head(limit)
    return pd.DataFrame({"when": df["created_at"].dt.strftime("%d %b %H:%M"), "mode": df["mode"].str.title(),
                         "sign": df["label"], "confidence": (df["confidence"] * 100).round(0).astype(int).astype(str) + "%"})
