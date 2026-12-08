"""Interview prefixes and persona fields follow the UI language."""
import pytest

from app.api.simulation import (
    INTERVIEW_PROMPT_PREFIX,
    INTERVIEW_PROMPT_PREFIX_EN,
    INTERVIEW_PROMPT_PREFIX_ZH_TW,
    optimize_interview_prompt,
)
from app.services.oasis_profile_generator import OasisAgentProfile, OasisProfileGenerator
from app.utils.locale import (
    get_language_instruction,
    get_strict_language_instruction,
    set_locale,
)


@pytest.fixture(autouse=True)
def _restore_locale():
    yield
    set_locale('zh')


def _generator():
    generator = object.__new__(OasisProfileGenerator)
    generator.zep_client = None
    return generator


def _saved_default_country(tmp_path):
    import json
    path = tmp_path / "reddit_profiles.json"
    profile = OasisAgentProfile(user_id=0, user_name="u", name="Ann", bio="", persona="")
    _generator().save_profiles(profiles=[profile], file_path=str(path), platform="reddit")
    return json.loads(path.read_text(encoding="utf-8"))[0]["country"]


def test_simplified_chinese_is_unchanged(tmp_path):
    set_locale('zh')

    assert optimize_interview_prompt("你怎么看？") == f"{INTERVIEW_PROMPT_PREFIX}你怎么看？"
    prompt = _generator()._build_individual_persona_prompt("Ann", "Person", "", {}, "")
    assert '6. country: 国家（使用中文，如"中国"）' in prompt
    assert _saved_default_country(tmp_path) == "中国"


def test_traditional_chinese_gets_a_traditional_prefix_and_fields(tmp_path):
    set_locale('zh-TW')

    prompt = optimize_interview_prompt("你怎麼看？")

    assert prompt.startswith(INTERVIEW_PROMPT_PREFIX_ZH_TW)
    assert prompt.endswith(get_strict_language_instruction())
    assert optimize_interview_prompt(prompt) == prompt
    persona_prompt = _generator()._build_group_persona_prompt("Acme", "Company", "", {}, "")
    assert "6. country: 國家（使用繁體中文" in persona_prompt
    assert f"7. profession: 机构职能描述（{get_language_instruction()}）" in persona_prompt
    assert _saved_default_country(tmp_path) == "中國"


def test_other_locales_get_an_english_prefix_and_their_own_language(tmp_path):
    set_locale('en')

    prompt = optimize_interview_prompt("What do you think?")

    assert prompt.startswith(INTERVIEW_PROMPT_PREFIX_EN)
    assert prompt.endswith(get_strict_language_instruction())
    assert optimize_interview_prompt(prompt) == prompt
    persona_prompt = _generator()._build_individual_persona_prompt("Ann", "Person", "", {}, "")
    assert "使用中文" not in persona_prompt
    assert _saved_default_country(tmp_path) == "China"
    fallback = _generator()._generate_profile_rule_based("Acme", "Organization", "", {})
    assert fallback["country"] == "China"


def test_forced_llm_language_wins_over_the_ui_locale(tmp_path, monkeypatch):
    set_locale('en')
    monkeypatch.setenv('MIROFISH_LLM_LANGUAGE', 'zh-TW')

    assert optimize_interview_prompt("你怎麼看？").startswith(INTERVIEW_PROMPT_PREFIX_ZH_TW)
    assert _saved_default_country(tmp_path) == "中國"
