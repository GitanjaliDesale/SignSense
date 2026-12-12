"""Needs: pip install sqlalchemy bcrypt  (skipped automatically when they are missing)."""
import pytest

pytest.importorskip("sqlalchemy")
pytest.importorskip("bcrypt")

from datetime import timedelta  # noqa: E402

from sqlalchemy import select  # noqa: E402

from src.auth import security, service  # noqa: E402
from src.auth.service import AuthError  # noqa: E402
from src.auth.validation import ValidationError  # noqa: E402
from src.config import MAX_FAILED_LOGINS  # noqa: E402
from src.db.database import Database  # noqa: E402
from src.db.models import RememberToken, User, utcnow  # noqa: E402


@pytest.fixture
def db(tmp_path):
    database = Database(f"sqlite:///{(tmp_path / 't.db').as_posix()}")
    database.create_all()
    return database


def _register(db, username="asha", email="asha@example.com", pw="Secret123"):
    return service.register_user(db, "Asha Patil", username, email, pw, pw)


def test_registration_creates_user_with_hashed_password(db):
    user = _register(db)
    assert user.username == "asha" and user.email == "asha@example.com"
    with db.session() as s:
        row = s.scalar(select(User))
        assert row.password_hash != "Secret123" and row.password_hash.startswith("$2")
        assert "Secret123" not in row.password_hash


def test_duplicate_username_and_email_are_rejected_case_insensitively(db):
    _register(db)
    with pytest.raises(ValidationError) as exc:
        _register(db, username="ASHA", email="other@example.com")
    assert "username" in exc.value.errors
    with pytest.raises(ValidationError) as exc:
        _register(db, username="other", email="ASHA@example.com")
    assert "email" in exc.value.errors


def test_login_by_email_or_username_and_wrong_password(db):
    _register(db)
    assert service.authenticate(db, "asha@example.com", "Secret123").username == "asha"
    assert service.authenticate(db, "ASHA", "Secret123").email == "asha@example.com"
    for ident, pw in (("asha", "wrong"), ("nobody", "Secret123"), ("", ""), ("asha", "")):
        with pytest.raises(AuthError):
            service.authenticate(db, ident, pw)


def test_error_message_does_not_reveal_which_part_was_wrong(db):
    _register(db)
    msgs = set()
    for ident in ("asha", "nobody"):
        with pytest.raises(AuthError) as exc:
            service.authenticate(db, ident, "wrongpass1")
        msgs.add(str(exc.value))
    assert len(msgs) == 1


def test_account_locks_after_repeated_failures_then_unlocks(db):
    _register(db)
    for _ in range(MAX_FAILED_LOGINS):
        with pytest.raises(AuthError):
            service.authenticate(db, "asha", "wrongpass1")
    with pytest.raises(AuthError, match="Too many"):
        service.authenticate(db, "asha", "Secret123")          # even the right password is refused
    with db.session() as s:
        s.scalar(select(User)).locked_until = utcnow() - timedelta(minutes=1)
    assert service.authenticate(db, "asha", "Secret123").username == "asha"


def test_remember_token_roundtrip_expiry_and_revocation(db):
    user = _register(db)
    token = service.issue_remember_token(db, user.id)
    with db.session() as s:
        stored = s.scalar(select(RememberToken))
        assert stored.token_hash != token and token not in stored.token_hash        # only a hash is stored
    assert service.user_for_token(db, token).id == user.id
    assert service.user_for_token(db, "garbage") is None and service.user_for_token(db, "") is None
    service.revoke_token(db, token)
    assert service.user_for_token(db, token) is None
    t2 = service.issue_remember_token(db, user.id)
    with db.session() as s:
        s.scalar(select(RememberToken)).expires_at = utcnow() - timedelta(days=1)
    assert service.user_for_token(db, t2) is None


def test_change_password_requires_current_and_revokes_remembered_devices(db):
    user = _register(db)
    token = service.issue_remember_token(db, user.id)
    with pytest.raises(ValidationError):
        service.change_password(db, user.id, "wrong", "NewSecret1", "NewSecret1")
    with pytest.raises(ValidationError):
        service.change_password(db, user.id, "Secret123", "NewSecret1", "Mismatch1")
    service.change_password(db, user.id, "Secret123", "NewSecret1", "NewSecret1")
    assert service.authenticate(db, "asha", "NewSecret1").id == user.id
    with pytest.raises(AuthError):
        service.authenticate(db, "asha", "Secret123")
    assert service.user_for_token(db, token) is None


def test_profile_update_and_email_uniqueness(db):
    a, b = _register(db), _register(db, "bela", "bela@example.com")
    assert service.update_profile(db, a.id, "Asha P", "new@example.com").email == "new@example.com"
    with pytest.raises(ValidationError):
        service.update_profile(db, b.id, "Bela", "new@example.com")


def test_bcrypt_helpers():
    h = security.hash_password("Secret123")
    assert security.verify_password("Secret123", h) and not security.verify_password("Secret124", h)
    assert not security.verify_password("x", "not-a-hash")
    assert h != security.hash_password("Secret123")                       # salted
    assert security.hash_token("a") == security.hash_token("a") != security.hash_token("b")
