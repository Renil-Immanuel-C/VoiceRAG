"""UI smoke tests using Streamlit's headless AppTest (no browser, no LLM calls)."""

import pathlib

import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

APP = str(pathlib.Path(__file__).resolve().parents[1] / "app.py")


@pytest.fixture
def app(tmp_path, monkeypatch):
    monkeypatch.setenv("VOICERAG_DATA_DIR", str(tmp_path))
    st.cache_resource.clear()  # app caches Settings/store; start fresh per test
    yield AppTest.from_file(APP, default_timeout=30)
    st.cache_resource.clear()


def test_empty_state_guides_the_user(app):
    app.run()
    assert not app.exception
    assert app.title[0].value == "Ask your documents"
    assert any("How it works" in s.value for s in app.subheader)
    assert app.chat_input[0].disabled  # can't ask before uploading anything


def test_sidebar_controls_present(app):
    app.run()
    assert [s.label for s in app.slider] == ["Passages to retrieve", "Minimum similarity"]
    assert any(b.label == "Clear conversation" and b.disabled for b in app.button)  # nothing to clear yet
    assert any(t.label == "Read answers aloud" for t in app.toggle)


def test_min_similarity_defaults_to_calibrated_setting(app, monkeypatch):
    monkeypatch.setenv("VOICERAG_MIN_SCORE", "0.61")
    app.run()
    assert next(s for s in app.slider if s.label == "Minimum similarity").value == pytest.approx(0.61)
