"""Registration, login, profile and remember-me logic. Returns plain dataclasses, never ORM objects."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Optional

from sqlalchemy import or_, select
from sqlalchemy.exc import IntegrityError

from src.auth import security, validation
from src.auth.validation import ValidationError
from src.config import LOCKOUT_MINUTES, MAX_FAILED_LOGINS, REMEMBER_ME_DAYS
from src.db.database import Database
from src.db.models import RememberToken, User, UserSettings, utcnow
from src.config import DEFAULT_SETTINGS


class AuthError(Exception):
    """Login failed. The message is safe to show (it never says which part was wrong)."""


@dataclass(frozen=True)
class AuthUser:
    id: int
    full_name: str
    username: str
    email: str
    created_at: datetime


def _to_user(row: User) -> AuthUser:
    return AuthUser(row.id, row.full_name, row.username, row.email, row.created_at)


def register_user(db: Database, full_name: str, username: str, email: str, password: str, confirm: str) -> AuthUser:
    """Create an account with a bcrypt-hashed password and default settings."""
    validation.validate_registration(full_name, username, email, password, confirm)
    username, email = username.strip(), validation.normalise_email(email)
    key = validation.normalise_username_key(username)
    with db.session() as s:
        errors = {}
        if s.scalar(select(User.id).where(User.username_key == key)):
            errors["username"] = "That username is already taken."
        if s.scalar(select(User.id).where(User.email == email)):
            errors["email"] = "An account with that email already exists."
        if errors:
            raise ValidationError(errors)
        user = User(full_name=full_name.strip(), username=username, username_key=key, email=email,
                    password_hash=security.hash_password(password))
        s.add(user)
        try:
            s.flush()
        except IntegrityError as exc:                       # race between two registrations
            raise ValidationError({"username": "That username or email is already registered."}) from exc
        s.add(UserSettings(user_id=user.id, **DEFAULT_SETTINGS))
        return _to_user(user)


def authenticate(db: Database, identifier: str, password: str) -> AuthUser:
    """Check email/username + password. Locks the account briefly after repeated failures."""
    identifier = (identifier or "").strip().lower()
    if not identifier or not password:
        raise AuthError("Please enter your email or username and your password.")
    with db.session() as s:
        user = s.scalar(select(User).where(or_(User.email == identifier, User.username_key == identifier)))
        if user is None:
            security.burn_verification_time(password)
            raise AuthError("Invalid email/username or password.")
        now = utcnow()
        if user.locked_until and user.locked_until > now:
            minutes = int((user.locked_until - now).total_seconds() // 60) + 1
            raise AuthError(f"Too many failed attempts. Try again in about {minutes} minute(s).")
        if not security.verify_password(password, user.password_hash):
            user.failed_logins = (user.failed_logins or 0) + 1
            if user.failed_logins >= MAX_FAILED_LOGINS:
                user.locked_until = now + timedelta(minutes=LOCKOUT_MINUTES)
                user.failed_logins = 0
            s.commit()                                      # keep the counter even though we raise
            raise AuthError("Invalid email/username or password.")
        user.failed_logins, user.locked_until = 0, None
        return _to_user(user)


def get_user(db: Database, user_id: int) -> Optional[AuthUser]:
    with db.session() as s:
        row = s.get(User, user_id)
        return _to_user(row) if row else None


def update_profile(db: Database, user_id: int, full_name: str, email: str) -> AuthUser:
    errors = {}
    if (p := validation.validate_full_name(full_name)):
        errors["full_name"] = p
    if (p := validation.validate_email(email)):
        errors["email"] = p
    if errors:
        raise ValidationError(errors)
    email = validation.normalise_email(email)
    with db.session() as s:
        other = s.scalar(select(User.id).where(User.email == email, User.id != user_id))
        if other:
            raise ValidationError({"email": "Another account already uses that email."})
        user = s.get(User, user_id)
        user.full_name, user.email = full_name.strip(), email
        return _to_user(user)


def change_password(db: Database, user_id: int, current: str, new: str, confirm: str) -> None:
    if (problem := validation.validate_password(new)):
        raise ValidationError({"new_password": problem})
    if new != confirm:
        raise ValidationError({"confirm": "Passwords do not match."})
    with db.session() as s:
        user = s.get(User, user_id)
        if not security.verify_password(current, user.password_hash):
            raise ValidationError({"current": "Current password is incorrect."})
        user.password_hash = security.hash_password(new)
        for row in s.scalars(select(RememberToken).where(RememberToken.user_id == user_id)):
            s.delete(row)                                   # sign out remembered devices


# ------------------------------------------------------------------ remember me
def issue_remember_token(db: Database, user_id: int) -> str:
    token = security.new_token()
    with db.session() as s:
        s.add(RememberToken(user_id=user_id, token_hash=security.hash_token(token),
                            expires_at=utcnow() + timedelta(days=REMEMBER_ME_DAYS)))
    return token


def user_for_token(db: Database, token: str) -> Optional[AuthUser]:
    if not token:
        return None
    with db.session() as s:
        row = s.scalar(select(RememberToken).where(RememberToken.token_hash == security.hash_token(token)))
        if row is None:
            return None
        if row.expires_at < utcnow():
            s.delete(row)
            return None
        user = s.get(User, row.user_id)
        return _to_user(user) if user else None


def revoke_token(db: Database, token: str) -> None:
    if not token:
        return
    with db.session() as s:
        row = s.scalar(select(RememberToken).where(RememberToken.token_hash == security.hash_token(token)))
        if row:
            s.delete(row)
