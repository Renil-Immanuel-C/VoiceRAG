"""UI smoke test using Streamlit's headless AppTest (no browser, no LLM calls)."""

import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

APP = str(__import__("pathlib").Path(__file__).resolve().parents[1] / "app.py")


@pytest.fixture
def app(tmp_path, monkeypatch):
    monkeypatch.setenv("VOICERAG_DATA_DIR", str(tmp_path))
    st.cache_resource.clear()  # app caches Settings/store; start fresh per test
    yield AppTest.from_file(APP, default_timeout=30)
    st.cache_resource.clear()


def test_app_starts_empty_without_errors(app):
    app.run()
    assert not app.exception
    assert any("No documents yet" in i.value for i in app.info)
    assert app.chat_input[0].disabled  # can't ask before uploading anything


def test_sidebar_controls_present(app):
    app.run()
    assert [s.label for s in app.slider] == ["Passages to retrieve (top-k)", "Min. similarity"]
    assert any(b.label == "Clear conversation" for b in app.button)
