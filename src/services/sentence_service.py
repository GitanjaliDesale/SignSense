"""Sentence construction from recognised letters."""
from __future__ import annotations

from typing import List


class SentenceBuilder:
    """Holds the text being spelled out, one letter at a time."""

    def __init__(self) -> None:
        self.text: str = ""
        self.history: List[str] = []   # letters captured, newest last

    def add_letter(self, letter: str) -> bool:
        letter = (letter or "").strip()
        if len(letter) != 1 or not letter.isalnum():
            return False
        self.text += letter.upper()
        self.history.append(letter.upper())
        return True

    def add_space(self) -> bool:
        if not self.text or self.text.endswith(" "):
            return False  # no leading or doubled spaces
        self.text += " "
        return True

    def delete_last(self) -> bool:
        if not self.text:
            return False
        self.text = self.text[:-1]
        return True

    def clear(self) -> None:
        self.text = ""
        self.history.clear()

    def set_text(self, text: str) -> None:
        """Replace the text (used when the user edits it by hand)."""
        self.text = text or ""

    def __str__(self) -> str:
        return self.text
