import pytest

from app.utils import locale


@pytest.fixture(autouse=True)
def _reset(monkeypatch):
    monkeypatch.delenv("MIROFISH_LLM_LANGUAGE", raising=False)
    locale.set_locale("zh")


def test_without_override_the_thread_locale_decides():
    locale.set_locale("en")
    assert locale.get_language_instruction() == "Please respond in English."
    assert not locale.llm_writes_chinese()


def test_override_wins_in_a_thread_that_never_set_a_locale(monkeypatch):
    monkeypatch.setenv("MIROFISH_LLM_LANGUAGE", "zh-TW")
    assert "繁體中文" in locale.get_language_instruction()
    assert locale.get_llm_locale() == "zh-TW"
    assert locale.llm_writes_chinese()


def test_override_wins_over_accept_language(monkeypatch):
    from flask import Flask

    monkeypatch.setenv("MIROFISH_LLM_LANGUAGE", "zh-TW")
    with Flask(__name__).test_request_context(headers={"Accept-Language": "en"}):
        assert locale.get_locale() == "en"
        assert "繁體中文" in locale.get_language_instruction()


def test_unknown_override_is_ignored(monkeypatch):
    monkeypatch.setenv("MIROFISH_LLM_LANGUAGE", "klingon")
    locale.set_locale("en")
    assert locale.get_llm_locale() == "en"


def test_strict_instruction_names_traditional_against_simplified(monkeypatch):
    monkeypatch.setenv("MIROFISH_LLM_LANGUAGE", "zh-TW")
    strict = locale.get_strict_language_instruction()
    assert "繁體中文" in strict and "簡體" in strict

    monkeypatch.setenv("MIROFISH_LLM_LANGUAGE", "en")
    assert locale.get_strict_language_instruction().startswith("IMPORTANT:")

    monkeypatch.setenv("MIROFISH_LLM_LANGUAGE", "zh")
    assert locale.get_strict_language_instruction() == locale.get_language_instruction()
