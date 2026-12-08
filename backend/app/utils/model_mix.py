"""
Per-agent model mix: which provider and model plays each simulation agent.

Stored in simulation_config.json under ``model_mix``::

    choices      [{"provider", "model", "weight"}]      what the user picked
    overrides    {"<agent_id>": {"provider", "model"}}  single agents set by hand
    assignments  {"<agent_id>": {"provider", "model"}}  the final mapping a run uses

``assignments`` is always derived here from the other two. A config without
``model_mix`` runs as before: one model per platform from ``.env``.
API keys never leave this module's ``Provider`` objects.
"""

from __future__ import annotations

import os
import random
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Optional
from urllib.parse import urlparse

import httpx

CONFIG_KEY = "model_mix"
SHIM_URL_ENV = "CHATGPT_PLAN_BASE_URL"
DEFAULT_SHIM_URL = "http://127.0.0.1:8787/v1"
DEFAULT_OPENAI_URL = "https://api.openai.com/v1"
LIST_TIMEOUT_S = 3.0

_HOST_LABELS = {"api.anthropic.com": "Anthropic", "openrouter.ai": "OpenRouter", "api.openai.com": "OpenAI"}


@dataclass(frozen=True)
class Provider:
    id: str
    label: str
    api_key: str
    base_url: str
    default_model: str = ""
    # The shim is only offered while it answers; the .env providers whenever a key is set.
    must_answer: bool = False


def _env_provider(provider_id: str, prefix: str) -> Optional[Provider]:
    api_key = os.environ.get(f"{prefix}_API_KEY", "")
    if not api_key:
        return None
    base_url = os.environ.get(f"{prefix}_BASE_URL", "") or DEFAULT_OPENAI_URL
    host = urlparse(base_url).hostname or base_url
    return Provider(
        provider_id,
        _HOST_LABELS.get(host, host),
        api_key,
        base_url,
        os.environ.get(f"{prefix}_MODEL_NAME", ""),
    )


def providers() -> Dict[str, Provider]:
    """Providers this server can call, by id. Read from the environment on every call."""
    found = [
        _env_provider("llm", "LLM"),
        _env_provider("boost", "LLM_BOOST"),
        Provider(
            "chatgpt_plan",
            "ChatGPT Plan",
            "chatgpt-plan",
            os.environ.get(SHIM_URL_ENV, "") or DEFAULT_SHIM_URL,
            must_answer=True,
        ),
    ]
    return {p.id: p for p in found if p}


def list_models(provider: Provider) -> Optional[List[str]]:
    """Model ids from the provider's ``GET /models``, or None when it does not answer."""
    headers = {"Authorization": f"Bearer {provider.api_key}"}
    if urlparse(provider.base_url).hostname == "api.anthropic.com":
        headers.update({"x-api-key": provider.api_key, "anthropic-version": "2023-06-01"})
    try:
        response = httpx.get(provider.base_url.rstrip("/") + "/models", headers=headers, timeout=LIST_TIMEOUT_S)
        response.raise_for_status()
        return [str(m["id"]) for m in response.json()["data"]]
    except Exception:
        return None


def public_providers() -> List[Dict[str, Any]]:
    """What the UI may see: id, label and model ids to suggest. Never a key or a URL."""
    known = list(providers().values())
    with ThreadPoolExecutor(max_workers=len(known)) as pool:
        listed = list(pool.map(list_models, known))
    out = []
    for provider, models in zip(known, listed):
        if models is None and provider.must_answer:
            continue
        ids = list(dict.fromkeys(filter(None, [provider.default_model, *(models or [])])))
        out.append({"id": provider.id, "label": provider.label, "models": ids, "default_model": provider.default_model})
    return out


def _quotas(weights: List[float], total: int) -> List[int]:
    """Largest-remainder split of ``total`` agents; ties go to the earlier choice."""
    weight_sum = sum(weights)
    exact = [total * w / weight_sum for w in weights]
    quotas = [int(x) for x in exact]
    by_remainder = sorted(range(len(weights)), key=lambda i: (quotas[i] - exact[i], i))
    for i in by_remainder[: total - sum(quotas)]:
        quotas[i] += 1
    return quotas


def assign(simulation_id: str, agent_ids: Iterable[int], choices: List[Dict[str, Any]]) -> Dict[int, Dict[str, str]]:
    """One model per agent, in proportion to the weights. The same inputs give the same mapping."""
    order = sorted(agent_ids)
    random.Random(simulation_id).shuffle(order)
    dealt = [
        {"provider": c["provider"], "model": c["model"]}
        for c, quota in zip(choices, _quotas([c["weight"] for c in choices], len(order)))
        for _ in range(quota)
    ]
    return dict(zip(order, dealt))


def build_mix(
    simulation_id: str,
    agent_ids: Iterable[int],
    choices: Any,
    overrides: Any,
    provider_ids: Iterable[str],
) -> Optional[Dict[str, Any]]:
    """Validate what the client sent and return the ``model_mix`` to store; None for no choices.

    Raises ValueError with a message naming the bad field.
    """
    if not choices:
        return None
    if not isinstance(choices, list) or not isinstance(overrides or {}, dict):
        raise ValueError("choices must be a list and overrides an object")
    provider_ids = set(provider_ids)
    clean: List[Dict[str, Any]] = []
    for choice in choices:
        if not isinstance(choice, dict):
            raise ValueError("each choice must be an object")
        provider = choice.get("provider")
        model = str(choice.get("model") or "").strip()
        weight = choice.get("weight", 1)
        if provider not in provider_ids:
            raise ValueError(f"unknown provider: {provider}")
        if not model:
            raise ValueError("model is required")
        if isinstance(weight, bool) or not isinstance(weight, (int, float)) or not 0 < weight <= 1000:
            raise ValueError("weight must be a number between 0 and 1000")
        if any(c["provider"] == provider and c["model"] == model for c in clean):
            raise ValueError(f"duplicate choice: {provider} {model}")
        clean.append({"provider": provider, "model": model, "weight": weight})

    agent_ids = list(agent_ids)
    assignments = assign(simulation_id, agent_ids, clean)
    clean_overrides: Dict[str, Dict[str, str]] = {}
    for key, value in (overrides or {}).items():
        pick = {"provider": (value or {}).get("provider"), "model": (value or {}).get("model")} if isinstance(value, dict) else None
        if not str(key).isdigit() or int(key) not in assignments:
            raise ValueError(f"unknown agent: {key}")
        if pick is None or not any(c["provider"] == pick["provider"] and c["model"] == pick["model"] for c in clean):
            raise ValueError(f"override for agent {key} is not one of the choices")
        assignments[int(key)] = pick
        clean_overrides[str(int(key))] = pick
    return {
        "choices": clean,
        "overrides": clean_overrides,
        "assignments": {str(agent_id): assignments[agent_id] for agent_id in sorted(assignments)},
    }


def apply_agent_models(agent_graph, config: Dict[str, Any]) -> Dict[int, str]:
    """Give every assigned agent its own single model. Call before ``bound_agent_memory``.

    OASIS's own list mode picks a random model per call; here each agent keeps one
    model for the whole run. Returns agent_id -> model id for the agents it changed.
    """
    assignments = (config.get(CONFIG_KEY) or {}).get("assignments") or {}
    if not assignments:
        return {}
    from camel.models import ModelFactory, ModelManager
    from camel.types import ModelPlatformType

    known = providers()
    backends: Dict[tuple, Any] = {}
    applied: Dict[int, str] = {}
    for agent_id, agent in agent_graph.get_agents():
        pick = assignments.get(str(agent_id))
        if not pick:
            continue
        key = (pick["provider"], pick["model"])
        if key not in backends:
            provider = known.get(pick["provider"])
            if provider is None:
                raise ValueError(f"model_mix uses provider '{pick['provider']}' but it is not configured in .env")
            backends[key] = ModelFactory.create(
                model_platform=ModelPlatformType.OPENAI,
                model_type=pick["model"],
                api_key=provider.api_key,
                url=provider.base_url,
            )
        agent.model_backend = ModelManager(backends[key])
        agent.model_type = agent.model_backend.model_type
        applied[agent_id] = pick["model"]
    return applied
