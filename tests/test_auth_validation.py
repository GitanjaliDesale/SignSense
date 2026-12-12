import pytest

from src.auth import validation as v


def test_valid_registration_passes():
    v.validate_registration("Asha Patil", "asha_p", "Asha@Example.com", "Secret123", "Secret123")


@pytest.mark.parametrize("name,ok", [("ab", True), ("a", False), ("", False), ("x" * 101, False)])
def test_full_name(name, ok):
    assert (v.validate_full_name(name) is None) == ok


@pytest.mark.parametrize("u,ok", [("abc", True), ("a.b-c_9", True), ("ab", False), ("has space", False),
                                  ("bad!", False), ("x" * 31, False), ("", False)])
def test_username(u, ok):
    assert (v.validate_username(u) is None) == ok


@pytest.mark.parametrize("e,ok", [("a@b.co", True), ("first.last+tag@sub.example.org", True), ("a@b", False),
                                  ("@b.com", False), ("a b@c.com", False), ("", False)])
def test_email(e, ok):
    assert (v.validate_email(e) is None) == ok


@pytest.mark.parametrize("pw,ok", [("abcdefg1", True), ("short1", False), ("onlyletters", False),
                                   ("12345678", False), ("a1" * 40, False), ("é1" * 4, True), ("पासवर्ड123", True)])
def test_password_rules_including_bcrypt_72_byte_limit(pw, ok):
    assert (v.validate_password(pw) is None) == ok


def test_registration_collects_every_error_and_checks_confirmation():
    with pytest.raises(v.ValidationError) as exc:
        v.validate_registration("A", "x", "bad", "weak", "weak")
    assert set(exc.value.errors) == {"full_name", "username", "email", "password"}
    with pytest.raises(v.ValidationError) as exc:
        v.validate_registration("Asha Patil", "asha_p", "a@b.com", "Secret123", "Secret124")
    assert set(exc.value.errors) == {"confirm"}


def test_normalisation_makes_duplicates_case_insensitive():
    assert v.normalise_email("  A@B.com ") == "a@b.com"
    assert v.normalise_username_key(" Asha ") == "asha"
