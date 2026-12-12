import pytest

from src.services.sentence_service import SentenceBuilder
from src.services.speech_service import EmptyTextError, build_speech_component, prepare_speech_text


def test_forming_words_and_spaces():
    s = SentenceBuilder()
    for ch in "HI":
        assert s.add_letter(ch)
    assert s.add_space()
    for ch in "ALL":
        s.add_letter(ch)
    assert s.text == "HI ALL" and s.history == list("HIALL")


def test_no_leading_or_double_space():
    s = SentenceBuilder()
    assert not s.add_space()
    s.add_letter("a")
    assert s.add_space() and not s.add_space()
    assert s.text == "A "


def test_invalid_letters_rejected():
    s = SentenceBuilder()
    assert not s.add_letter("")
    assert not s.add_letter("AB")
    assert not s.add_letter("!")
    assert s.text == ""


def test_delete_last_character():
    s = SentenceBuilder()
    assert not s.delete_last()
    s.add_letter("A"); s.add_letter("B")
    assert s.delete_last() and s.text == "A"


def test_clear_sentence():
    s = SentenceBuilder()
    s.add_letter("A")
    s.clear()
    assert s.text == "" and s.history == []


def test_manual_edit_replaces_text():
    s = SentenceBuilder()
    s.set_text("HELLO WORLD")
    assert str(s) == "HELLO WORLD"
    s.set_text(None)
    assert s.text == ""


@pytest.mark.parametrize("text", ["", "   ", None, "\n\t"])
def test_speech_rejects_empty_text(text):
    with pytest.raises(EmptyTextError):
        prepare_speech_text(text)
    with pytest.raises(EmptyTextError):
        build_speech_component(text)


def test_speech_component_escapes_script_breakout():
    html = build_speech_component('HI</script><script>alert(1)</script>')
    assert "</script><script>alert" not in html
    assert "speechSynthesis" in html
