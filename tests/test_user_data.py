"""Settings, history, practice records and per-user data separation. Needs sqlalchemy + bcrypt."""
import pytest

pytest.importorskip("sqlalchemy")
pytest.importorskip("bcrypt")

from src.auth import service  # noqa: E402
from src.config import DEFAULT_SETTINGS  # noqa: E402
from src.db.database import Database  # noqa: E402
from src.services import history_service as hist, settings_service as sets  # noqa: E402


@pytest.fixture
def two_users(tmp_path):
    db = Database(f"sqlite:///{(tmp_path / 't.db').as_posix()}")
    db.create_all()
    a = service.register_user(db, "Asha Patil", "asha", "a@example.com", "Secret123", "Secret123")
    b = service.register_user(db, "Bela Rao", "bela", "b@example.com", "Secret123", "Secret123")
    return db, a, b


def test_new_users_get_default_settings(two_users):
    db, a, _ = two_users
    assert sets.get_settings(db, a.id) == DEFAULT_SETTINGS


def test_settings_persist_and_are_per_user(two_users):
    db, a, b = two_users
    sets.update_settings(db, a.id, theme="dark", speech_rate=1.2, language="Hindi", default_mode="number")
    again = sets.get_settings(db, a.id)                      # simulates logging in again
    assert (again["theme"], again["speech_rate"], again["language"], again["default_mode"]) == ("dark", 1.2, "Hindi", "number")
    assert sets.get_settings(db, b.id)["theme"] == "light"
    assert sets.speech_language(again) == "hi-IN"


@pytest.mark.parametrize("bad", [{"theme": "blue"}, {"speech_rate": 3}, {"language": "Klingon"},
                                 {"default_mode": "x"}, {"practice_questions": 7}, {"nope": 1}])
def test_invalid_settings_are_rejected(two_users, bad):
    db, a, _ = two_users
    with pytest.raises(ValueError):
        sets.update_settings(db, a.id, **bad)


def test_recognition_history_respects_save_preference(two_users):
    db, a, _ = two_users
    assert hist.record_recognition(db, a.id, "alphabet", "A", 0.9, "live") is True
    sets.update_settings(db, a.id, save_history=False)
    assert hist.record_recognition(db, a.id, "alphabet", "B", 0.9, "live") is False
    assert list(hist.recognition_frame(db, a.id)["label"]) == ["A"]


def test_users_cannot_see_each_others_data(two_users):
    db, a, b = two_users
    hist.record_recognition(db, a.id, "alphabet", "A", 0.9)
    s = hist.start_practice_session(db, a.id, "alphabet", 5)
    hist.record_practice_attempt(db, a.id, s, "A", "A", 0.9, True)
    assert hist.recognition_frame(db, b.id).empty and hist.practice_frame(db, b.id).empty
    assert len(hist.recognition_frame(db, a.id)) == 1
    with pytest.raises(PermissionError):                      # B cannot write into A's practice session
        hist.record_practice_attempt(db, b.id, s, "A", "A", 0.9, True)


def test_practice_session_lifecycle_and_clear_history(two_users):
    db, a, _ = two_users
    s = hist.start_practice_session(db, a.id, "number", 2)
    hist.record_practice_attempt(db, a.id, s, "3", None, 0.0, False)
    hist.record_practice_attempt(db, a.id, s, "3", "3", 0.8, True)
    hist.finish_practice_session(db, a.id, s)
    frame = hist.practice_frame(db, a.id)
    assert list(frame["correct"]) == [False, True] and hist.count_sessions(db, a.id) == 1
    hist.record_recognition(db, a.id, "number", "3", 0.9)
    assert hist.clear_recognition_history(db, a.id) == 1 and len(hist.practice_frame(db, a.id)) == 2


def test_invalid_records_rejected(two_users):
    db, a, _ = two_users
    with pytest.raises(ValueError):
        hist.record_recognition(db, a.id, "emoji", "A", 0.5)
    with pytest.raises(ValueError):
        hist.record_recognition(db, a.id, "alphabet", "", 0.5)
