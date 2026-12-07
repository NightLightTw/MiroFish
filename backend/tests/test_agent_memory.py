"""Agent context stays bounded over a long run, through the real camel/OASIS memory path."""

import pytest
from camel.messages import BaseMessage, FunctionCallingMessage
from camel.models import ModelFactory
from camel.types import ModelPlatformType, OpenAIBackendRole
from oasis import AgentGraph, SocialAgent, UserInfo

from app.utils.agent_memory import HISTORY_TOKENS_ENV, bound_agent_memory

HISTORY_TOKENS = 3000
ROUNDS = 60


def make_graph():
    # Same call as the run scripts: a model name camel-ai has no metadata for.
    model = ModelFactory.create(
        model_platform=ModelPlatformType.OPENAI,
        model_type="claude-sonnet-5-5",
        api_key="offline",
    )
    agent = SocialAgent(
        agent_id=0,
        user_info=UserInfo(name="tester", description="d", profile=None, recsys_type="reddit"),
        model=model,
    )
    graph = AgentGraph()
    graph.add_agent(agent)
    return graph, agent


def one_round(agent, i, feed_words=250):
    """What ChatAgent.astep writes per activation: the feed, a tool call and its result."""
    feed = f"round {i} feed: " + " ".join(f"post{i}_{n}" for n in range(feed_words))
    agent.update_memory(BaseMessage.make_user_message("User", feed), OpenAIBackendRole.USER)
    call = dict(role_name="assistant", role_type=agent.role_type, meta_dict=None, content="",
                func_name="create_comment", tool_call_id=f"call_{i}")
    agent.update_memory(FunctionCallingMessage(**call, args={"content": f"my comment {i}"}),
                        OpenAIBackendRole.ASSISTANT)
    agent.update_memory(FunctionCallingMessage(**call, result={"success": True}),
                        OpenAIBackendRole.FUNCTION)
    return feed


def context_tokens(agent):
    return agent.memory.get_context()[1]


def count(agent, message):
    return agent.model_backend.token_counter.count_tokens_from_messages([message])


@pytest.fixture
def bounded(monkeypatch):
    monkeypatch.setenv(HISTORY_TOKENS_ENV, str(HISTORY_TOKENS))
    graph, agent = make_graph()
    assert bound_agent_memory(graph) == HISTORY_TOKENS
    return agent


def test_context_plateaus_and_no_message_is_chunked(bounded):
    agent = bounded
    sizes = []
    for i in range(ROUNDS):
        one_round(agent, i)
        sizes.append(context_tokens(agent))

    newest = count(agent, agent.memory.get_context()[0][-1])
    assert max(sizes) <= HISTORY_TOKENS + newest

    records = agent.memory.retrieve()
    assert len(records) == 1 + 3 * ROUNDS
    assert not any("[chunk " in (r.memory_record.message.content or "") for r in records)


def test_agent_keeps_persona_current_feed_and_recent_own_actions(bounded):
    agent = bounded
    for i in range(ROUNDS):
        feed = one_round(agent, i)
    agent.update_memory(BaseMessage.make_user_message("User", "newest feed"), OpenAIBackendRole.USER)

    messages = agent.memory.get_context()[0]
    assert messages[0]["role"] == "system"
    assert messages[-1]["content"] == "newest feed"
    text = str(messages)
    assert feed in text
    assert f"my comment {ROUNDS - 1}" in text
    assert "round 0 feed" not in text
    # Every tool result still has the call that produced it.
    calls = {c["id"] for m in messages for c in m.get("tool_calls") or []}
    assert calls and calls == {m["tool_call_id"] for m in messages if m["role"] == "tool"}


def test_feed_larger_than_the_budget_is_still_shown(bounded):
    agent = bounded
    for i in range(5):
        one_round(agent, i)
    huge = "huge feed " + "word " * (HISTORY_TOKENS * 2)
    agent.update_memory(BaseMessage.make_user_message("User", huge), OpenAIBackendRole.USER)

    messages = agent.memory.get_context()[0]
    assert messages[-1]["content"] == huge
    assert len(agent.memory.retrieve()) == 1 + 3 * 5 + 1
