"""Interview prefixes and persona field hints follow the UI language."""
import pytest

from app.api.simulation import (
    INTERVIEW_PROMPT_PREFIX,
    INTERVIEW_PROMPT_PREFIX_EN,
    optimize_interview_prompt,
)
from app.services.oasis_profile_generator import OasisProfileGenerator
from app.utils.locale import get_language_instruction, set_locale


@pytest.fixture(autouse=True)
def _restore_locale():
    yield
    set_locale('zh')


@pytest.mark.parametrize("locale", ["zh", "zh-TW"])
def test_chinese_locales_keep_the_chinese_prefix_and_country_hint(locale):
    set_locale(locale)

    assert optimize_interview_prompt("你怎么看？") == f"{INTERVIEW_PROMPT_PREFIX}你怎么看？"
    assert "中文" in OasisProfileGenerator._country_field_hint()


def test_other_locales_get_an_english_prefix_and_their_own_language():
    set_locale('en')

    prompt = optimize_interview_prompt("What do you think?")

    assert prompt.startswith(INTERVIEW_PROMPT_PREFIX_EN)
    assert prompt.endswith(get_language_instruction())
    assert optimize_interview_prompt(prompt) == prompt
    assert "中文" not in OasisProfileGenerator._country_field_hint()
    generator = object.__new__(OasisProfileGenerator)
    persona_prompt = generator._build_individual_persona_prompt("Ann", "Person", "", {}, "")
    assert '使用中文' not in persona_prompt
