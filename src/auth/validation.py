"""Input validation for registration, login and profile forms (no third-party imports)."""
from __future__ import annotations

import re
from typing import Dict

from src.config import PASSWORD_MAX_BYTES, PASSWORD_MIN_LENGTH, USERNAME_PATTERN

_EMAIL = re.compile(r"^[A-Za-z0-9._%+\-]+@[A-Za-z0-9\-]+(\.[A-Za-z0-9\-]+)*\.[A-Za-z]{2,}$")


class ValidationError(ValueError):
    """Carries one message per invalid field: ``errors = {"email": "..."}``."""

    def __init__(self, errors: Dict[str, str]):
        super().__init__("; ".join(errors.values()))
        self.errors = errors


def normalise_email(email: str) -> str:
    return (email or "").strip().lower()


def normalise_username_key(username: str) -> str:
    return (username or "").strip().lower()


def validate_full_name(name: str) -> str | None:
    name = (name or "").strip()
    if len(name) < 2:
        return "Please enter your full name."
    if len(name) > 100:
        return "Full name is too long (100 characters max)."
    return None


def validate_username(username: str) -> str | None:
    if not re.match(USERNAME_PATTERN, (username or "").strip()):
        return "Username must be 3-30 characters: letters, numbers, dot, dash or underscore."
    return None


def validate_email(email: str) -> str | None:
    email = normalise_email(email)
    if len(email) > 254 or not _EMAIL.match(email):
        return "Please enter a valid email address."
    return None


def validate_password(password: str) -> str | None:
    if len(password or "") < PASSWORD_MIN_LENGTH:
        return f"Password must be at least {PASSWORD_MIN_LENGTH} characters."
    if len(password.encode("utf-8")) > PASSWORD_MAX_BYTES:
        return f"Password is too long (maximum {PASSWORD_MAX_BYTES} bytes)."
    if not (any(c.isalpha() for c in password) and any(c.isdigit() for c in password)):   # Unicode-aware
        return "Password must contain at least one letter and one number."
    return None


def validate_registration(full_name: str, username: str, email: str, password: str, confirm: str) -> None:
    """Raise ValidationError listing every problem found."""
    errors = {}
    for field, problem in (("full_name", validate_full_name(full_name)), ("username", validate_username(username)),
                           ("email", validate_email(email)), ("password", validate_password(password))):
        if problem:
            errors[field] = problem
    if "password" not in errors and password != confirm:
        errors["confirm"] = "Passwords do not match."
    if errors:
        raise ValidationError(errors)
