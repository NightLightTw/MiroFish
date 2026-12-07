"""
Bound each simulation agent's LLM context.

camel-ai sizes ``ChatAgent`` memory from the model's token limit, which is
999,999,999 for any model name it does not know, so an agent's prompt grows
every round (upstream #848). Simply lowering that limit walks into camel
0.2.78's ``update_memory`` chunking, which shreds a message into 1-token
records once the context is nearly full (upstream #874).

``BoundedContextCreator`` keeps camel's own tool-call-aware, newest-first
truncation and avoids the chunking path.
"""

from __future__ import annotations

import logging
import os
from typing import List, Tuple

from camel.memories import ChatHistoryMemory, ScoreBasedContextCreator
from camel.memories.base import BaseContextCreator
from camel.memories.context_creators import score_based
from camel.memories.records import ContextRecord
from camel.messages import OpenAIMessage
from camel.utils import BaseTokenCounter

HISTORY_TOKENS_ENV = "SIM_AGENT_HISTORY_TOKENS"
DEFAULT_HISTORY_TOKENS = 16000


class BoundedContextCreator(BaseContextCreator):
    """System message + at most ``history_tokens`` of history + the newest record.

    The newest record (the feed the agent is reacting to) is always kept, however
    large: a budget smaller than one feed would otherwise leave the agent blind.
    Tokens are counted by camel's counter, not the provider's.
    """

    def __init__(self, token_counter: BaseTokenCounter, history_tokens: int) -> None:
        self._token_counter = token_counter
        self._history_tokens = history_tokens

    @property
    def token_counter(self) -> BaseTokenCounter:
        return self._token_counter

    @property
    def token_limit(self) -> int:
        # ChatAgent.update_memory chunks a message when it exceeds
        # token_limit - current context. Truncation is done in create_context,
        # so report camel's "unlimited" value here and nothing is ever chunked.
        return 999_999_999

    def create_context(self, records: List[ContextRecord]) -> Tuple[List[OpenAIMessage], int]:
        newest = (
            self._token_counter.count_tokens_from_messages([records[-1].memory_record.to_openai_message()])
            if records
            else 0
        )
        return ScoreBasedContextCreator(self._token_counter, self._history_tokens + newest).create_context(records)


def bound_agent_memory(agent_graph) -> int:
    """Give every agent in an OASIS agent graph a bounded memory. Call before the first step."""
    history_tokens = int(os.environ.get(HISTORY_TOKENS_ENV) or DEFAULT_HISTORY_TOKENS)
    # It warns on every truncated context, i.e. several times per agent step.
    score_based.logger.setLevel(logging.ERROR)
    for _, agent in agent_graph.get_agents():
        agent.memory = ChatHistoryMemory(
            BoundedContextCreator(agent.model_backend.token_counter, history_tokens),
            agent_id=agent.agent_id,
        )
    return history_tokens
