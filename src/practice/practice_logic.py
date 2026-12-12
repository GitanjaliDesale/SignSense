"""Practice-mode rules: question selection, answer checking, summaries. Pure Python, no UI/DB."""
from __future__ import annotations

import random
from dataclasses import dataclass
from typing import List, Optional, Sequence


@dataclass(frozen=True)
class AttemptResult:
    target: str
    predicted: Optional[str]
    confidence: float
    correct: bool
    message: str


def build_question_queue(classes: Sequence[str], n_questions: int, rng: Optional[random.Random] = None) -> List[str]:
    """Pick ``n_questions`` targets from the classes the model really supports.

    Every class is used before any repeats, so a short session never asks the same sign twice
    unless there are fewer classes than questions.
    """
    pool = list(dict.fromkeys(classes))
    if not pool:
        raise ValueError("No classes available for practice.")
    rng = rng or random.Random()
    queue: List[str] = []
    while len(queue) < n_questions:
        batch = pool[:]
        rng.shuffle(batch)
        if queue and batch[0] == queue[-1] and len(batch) > 1:      # avoid an immediate repeat
            batch[0], batch[-1] = batch[-1], batch[0]
        queue.extend(batch)
    return queue[:n_questions]


def evaluate_attempt(target: str, predicted: Optional[str], confidence: float) -> AttemptResult:
    """Compare the model's *actual* stable prediction with the target. No hand => not correct."""
    if predicted is None:
        return AttemptResult(target, None, 0.0, False, "No sign was recognised. Show your hand clearly and hold it steady.")
    if predicted == target:
        return AttemptResult(target, predicted, confidence, True, "Correct! Great job.")
    return AttemptResult(target, predicted, confidence, False, f"Not quite. The model recognised {predicted}.")


def summarise(attempts: Sequence[AttemptResult]) -> dict:
    total = len(attempts)
    correct = sum(a.correct for a in attempts)
    return {"attempted": total, "correct": correct, "accuracy": (correct / total) if total else 0.0}
