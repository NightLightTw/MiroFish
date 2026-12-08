from types import SimpleNamespace

import pytest

from app.services.simulation_runner import SimulationRunner
from app.services.zep_tools import ZepToolsService
from app.utils import locale


@pytest.fixture(autouse=True)
def _reset(monkeypatch):
    monkeypatch.delenv("MIROFISH_LLM_LANGUAGE", raising=False)
    locale.set_locale("zh")


def _interview(monkeypatch, answer):
    profiles = [{"realname": "Alice"}]
    service = object.__new__(ZepToolsService)
    monkeypatch.setattr(service, "_load_agent_profiles", lambda simulation_id: profiles)
    monkeypatch.setattr(service, "_select_agents_for_interview", lambda **kwargs: (
        profiles, [0], "reason",
    ))
    monkeypatch.setattr(service, "_generate_interview_summary", lambda **kwargs: "summary")
    prompts = []

    def interview_batch(**kwargs):
        prompts.extend(item["prompt"] for item in kwargs["interviews"])
        return {"success": True, "result": {"results": {"twitter_0": {"response": answer}}}}

    monkeypatch.setattr(SimulationRunner, "interview_agents_batch", interview_batch)
    result = service.interview_agents("sim-1", "topic", custom_questions=["Q?"])
    return prompts[0], result


def test_traditional_chinese_interview_asks_in_traditional_and_ends_with_the_instruction(monkeypatch):
    monkeypatch.setenv("MIROFISH_LLM_LANGUAGE", "zh-TW")
    answer = "問題1：我認為這項政策對在地社區的影響相當深遠，值得大家持續關注。"

    prompt, result = _interview(monkeypatch, answer)

    assert "「問題X：」" in prompt
    assert "问题" not in prompt
    assert prompt.rstrip().endswith(locale.get_strict_language_instruction())
    assert result.interviews[0].key_quotes
    assert all("問題1" not in quote for quote in result.interviews[0].key_quotes)


def test_other_languages_get_the_english_prefix_and_marker(monkeypatch):
    monkeypatch.setenv("MIROFISH_LLM_LANGUAGE", "es")

    prompt, _ = _interview(monkeypatch, "Question 1: Creo que sí.")

    assert '"Question X:"' in prompt
    assert "问题" not in prompt and "問題" not in prompt
    assert "español" in prompt


def test_simplified_chinese_prompt_keeps_its_marker(monkeypatch):
    prompt, _ = _interview(monkeypatch, "问题1：好。")

    assert "「问题X：」" in prompt


@pytest.mark.parametrize("method, kwargs, reply", [
    ("_generate_sub_queries", {"query": "q", "simulation_requirement": "r"}, {"sub_queries": ["a"]}),
    (
        "_select_agents_for_interview",
        {"profiles": [{"realname": "A"}], "interview_requirement": "r",
         "simulation_requirement": "", "max_agents": 1},
        {"selected_indices": [0], "reasoning": "x"},
    ),
    (
        "_generate_interview_questions",
        {"interview_requirement": "r", "simulation_requirement": "", "selected_agents": []},
        {"questions": ["a"]},
    ),
])
def test_report_helper_prompts_carry_the_language_instruction(monkeypatch, method, kwargs, reply):
    monkeypatch.setenv("MIROFISH_LLM_LANGUAGE", "zh-TW")
    system_prompts = []

    def chat_json(messages, **_):
        system_prompts.append(messages[0]["content"])
        return reply

    service = object.__new__(ZepToolsService)
    service._llm_client = SimpleNamespace(chat_json=chat_json)

    getattr(service, method)(**kwargs)

    assert locale.get_language_instruction() in system_prompts[0]


def test_summary_prompt_carries_the_language_and_traditional_quote_instruction(monkeypatch):
    monkeypatch.setenv("MIROFISH_LLM_LANGUAGE", "zh-TW")
    system_prompts = []

    def chat(messages, **_):
        system_prompts.append(messages[0]["content"])
        return "摘要"

    service = object.__new__(ZepToolsService)
    service._llm_client = SimpleNamespace(chat=chat)
    interview = SimpleNamespace(agent_name="A", agent_role="r", response="回答")

    service._generate_interview_summary(interviews=[interview], interview_requirement="r")

    assert locale.get_language_instruction() in system_prompts[0]
    assert "引用受訪者原話" in system_prompts[0]
