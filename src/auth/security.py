"""Password hashing (bcrypt) and opaque token helpers."""
from __future__ import annotations

import hashlib
import secrets
from functools import lru_cache

import bcrypt

BCRYPT_ROUNDS = 12


def hash_password(password: str) -> str:
    """bcrypt hash (includes its own random salt). The plain password is never stored."""
    return bcrypt.hashpw(password.encode("utf-8"), bcrypt.gensalt(rounds=BCRYPT_ROUNDS)).decode("ascii")


def verify_password(password: str, password_hash: str) -> bool:
    try:
        return bcrypt.checkpw(password.encode("utf-8"), password_hash.encode("ascii"))
    except (ValueError, TypeError):
        return False


@lru_cache(maxsize=1)
def _dummy_hash() -> str:
    return hash_password("signsense-dummy-password")


def burn_verification_time(password: str) -> None:
    """Run a bcrypt check against a dummy hash so unknown users take as long as known ones."""
    verify_password(password, _dummy_hash())


def new_token() -> str:
    return secrets.token_urlsafe(32)


def hash_token(token: str) -> str:
    """Tokens are high-entropy random strings, so a fast SHA-256 is appropriate for storage."""
    return hashlib.sha256(token.encode("utf-8")).hexdigest()
