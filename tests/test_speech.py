from pathlib import Path

from voicerag.text_to_speech import MAX_PART_CHARS, prepare_for_speech, speech_parts

JS = "".join(f.read_text(encoding="utf-8") for f in (Path(__file__).resolve().parents[1] / "ui").glob("*.js"))


def test_prepare_removes_citations_and_markdown():
    out = prepare_for_speech("**Few-shot** learning uses `k` examples [1][2, 3].\n\n# Done")
    assert out == "Few-shot learning uses k examples. Done"


def test_list_items_are_separated_and_lose_their_marks():
    out = prepare_for_speech("Types:\n- Active learning [1]\n- Transfer learning [2]\n1. Last one")
    assert out == "Types: Active learning. Transfer learning. Last one"


def test_numbers_survive():
    assert prepare_for_speech("It takes 3 hours at 2.4 GHz.") == "It takes 3 hours at 2.4 GHz."


def test_parts_are_short_and_lose_nothing():
    text = "First sentence here. " * 20 + "word " * 300
    parts = speech_parts(text)
    assert all(len(p) <= MAX_PART_CHARS for p in parts)
    assert " ".join(parts).split() == prepare_for_speech(text).split()


def test_nothing_to_say():
    assert speech_parts("") == [] and speech_parts("  [1]  ") == [] and speech_parts("...") == []


def test_player_never_writes_text_as_html():
    """Answers are untrusted: the script may pass them to the speech engine but not to the page."""
    assert "innerHTML" not in JS and "insertAdjacentHTML" not in JS and "eval(" not in JS


def test_short_sentences_share_a_piece():
    assert speech_parts("Yes. It does. The battery lasts 90 minutes.") == ["Yes. It does. The battery lasts 90 minutes."]
    long = "This sentence is repeated to fill several pieces of speech. " * 10
    assert all(p.endswith(".") for p in speech_parts(long))  # pieces end at a sentence where possible


def test_browser_scripts_contact_no_one():
    assert not any(word in JS for word in ("fetch(", "XMLHttpRequest", "WebSocket", "http://", "https://", "sendBeacon"))
