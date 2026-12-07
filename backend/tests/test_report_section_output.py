from types import SimpleNamespace

import pytest

from app.services.report_agent import ReportAgent, ReportOutline, ReportSection
from app.utils.llm_client import LLMClient, LLMResponseError


CLAUDE_INVOKE_CALL = (
    '<invoke name="quick_search">\n'
    '<parameter name="query">林語晴 週末集中玩 選 A 或 B 方案</parameter>\n'
    '<parameter name="limit">10</parameter>\n'
    '</invoke>\n'
    '</invoke>\n'
    '</tool_call>'
)

SECTION_PROSE = "玩家多半先試用，再選 B 方案。"


def _json_call(query):
    return (
        '<tool_call>{"name": "quick_search", "parameters": {"query": "%s"}}</tool_call>'
        % query
    )


class ScriptedLLM:
    def __init__(self, *replies):
        self.replies = list(replies)

    def chat(self, **kwargs):
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply


class RecordingZep:
    def __init__(self):
        self.searches = []

    def quick_search(self, graph_id, query, limit):
        self.searches.append((query, limit))
        return SimpleNamespace(to_text=lambda: "search result")


def _agent(*replies):
    zep = RecordingZep()
    agent = ReportAgent(
        graph_id="graph",
        simulation_id="sim",
        simulation_requirement="requirement",
        llm_client=ScriptedLLM(*replies),
        zep_tools=zep,
    )
    return agent, zep


def _write_section(agent):
    section = ReportSection(title="方案接受度")
    outline = ReportOutline(title="報告", summary="摘要", sections=[section])
    return agent._generate_section_react(section, outline, previous_sections=[])


def test_parses_the_invoke_call_claude_emitted():
    agent, _ = _agent()

    assert agent._parse_tool_calls(CLAUDE_INVOKE_CALL) == [
        {
            "name": "quick_search",
            "parameters": {"query": "林語晴 週末集中玩 選 A 或 B 方案", "limit": "10"},
        }
    ]


def test_parses_an_invoke_call_that_was_never_closed():
    agent, _ = _agent()
    unclosed = '想再查一次。\n<invoke name="panorama_search">\n<parameter name="query">隱私</parameter>'

    assert agent._parse_tool_calls(unclosed) == [
        {"name": "panorama_search", "parameters": {"query": "隱私"}}
    ]


def test_invoke_call_is_executed_instead_of_saved_as_the_section():
    agent, zep = _agent(
        _json_call("a"),
        _json_call("b"),
        _json_call("c"),
        CLAUDE_INVOKE_CALL,
        f"Final Answer: {SECTION_PROSE}",
    )

    assert _write_section(agent) == SECTION_PROSE
    assert zep.searches[-1] == ("林語晴 週末集中玩 選 A 或 B 方案", 10)


@pytest.mark.parametrize(
    "malformed",
    [
        '<invoke name="no_such_tool">\n<parameter name="query">x</parameter>\n</invoke>',
        '<tool_call>{"name": "quick_search", "parameters": {"query": "x"',
        'Final Answer: 正文寫到一半 <invoke name=',
    ],
)
def test_unparseable_tool_markup_is_never_saved_as_the_section(malformed):
    agent, _ = _agent(
        _json_call("a"),
        _json_call("b"),
        _json_call("c"),
        malformed,
        f"Final Answer: {SECTION_PROSE}",
    )

    assert _write_section(agent) == SECTION_PROSE


def test_tool_markup_in_the_forced_final_reply_becomes_an_explicit_failure():
    agent, _ = _agent(*[_json_call(str(i)) for i in range(5)], CLAUDE_INVOKE_CALL)

    content = _write_section(agent)

    assert "invoke" not in content and "tool_call" not in content
    assert "生成失败" in content


def test_cut_off_section_reply_is_retried_instead_of_saved():
    agent, _ = _agent(
        _json_call("a"),
        _json_call("b"),
        _json_call("c"),
        LLMResponseError("cut off", finish_reason="length"),
        f"Final Answer: {SECTION_PROSE}",
    )

    assert _write_section(agent) == SECTION_PROSE


class CompletionSequence:
    def __init__(self, *results):
        self.results = list(results)
        self.calls = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        return self.results.pop(0)


def _response(content, finish_reason="stop"):
    return SimpleNamespace(
        choices=[
            SimpleNamespace(
                finish_reason=finish_reason,
                message=SimpleNamespace(content=content),
            )
        ]
    )


def _client_for(sequence):
    client = object.__new__(LLMClient)
    client.model = "compatible-model"
    client.client = SimpleNamespace(chat=SimpleNamespace(completions=sequence))
    return client


def test_chat_retries_a_cut_off_reply_without_the_token_cap():
    sequence = CompletionSequence(
        _response("目前只有承", finish_reason="length"),
        _response("目前只有承諾，還沒有實測。"),
    )

    text = _client_for(sequence).chat(
        messages=[{"role": "user", "content": "寫章節"}], max_tokens=4096
    )

    assert text == "目前只有承諾，還沒有實測。"
    assert sequence.calls[0]["max_tokens"] == 4096
    assert "max_tokens" not in sequence.calls[1]


def test_chat_never_returns_a_reply_that_is_still_cut_off():
    sequence = CompletionSequence(
        _response("目前只有承", finish_reason="length"),
        _response("目前只有承諾，還沒", finish_reason="length"),
    )

    with pytest.raises(LLMResponseError) as error:
        _client_for(sequence).chat(
            messages=[{"role": "user", "content": "寫章節"}], max_tokens=4096
        )

    assert error.value.finish_reason == "length"
    assert "目前只有承" not in str(error.value)


def test_chat_returns_a_complete_reply_in_one_request():
    sequence = CompletionSequence(_response("完整的回覆。"))

    assert _client_for(sequence).chat(messages=[], max_tokens=800) == "完整的回覆。"
    assert len(sequence.calls) == 1
