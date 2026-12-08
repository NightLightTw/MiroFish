"""Per-agent model mix: assignment, persistence, and the real camel/OASIS wiring against a local fake upstream."""

import asyncio
import json
import threading
from collections import Counter
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest
from camel.models import ModelFactory
from camel.types import ModelPlatformType
from oasis import AgentGraph, SocialAgent, UserInfo

from app import create_app
from app.services.simulation_manager import SimulationManager
from app.utils import cost_tracker as ct
from app.utils import model_mix
from app.utils.agent_memory import bound_agent_memory
from app.utils.cost_tracker import CostContext, Phase, read_records
from app.utils.model_mix import apply_agent_models, assign, build_mix

SID = "sim_0123456789ab"
CLAUDE = {"provider": "llm", "model": "claude-sonnet-5-5"}
HAIKU = {"provider": "boost", "model": "anthropic/claude-haiku-5.5"}
GPT = {"provider": "boost", "model": "openai/gpt-x"}
PLAN = {"provider": "chatgpt_plan", "model": "gpt-plan"}


def weighted(*pairs):
    return [{**choice, "weight": weight} for choice, weight in pairs]


def counts(assignments):
    return Counter(a["model"] for a in assignments.values())


# ---------- assignment ----------


def test_assignment_is_balanced_by_weight_and_stable():
    choices = weighted((CLAUDE, 2), (HAIKU, 1), (GPT, 1))
    first = assign(SID, range(14), choices)

    assert counts(first) == {CLAUDE["model"]: 7, HAIKU["model"]: 4, GPT["model"]: 3}
    assert first == assign(SID, reversed(range(14)), choices)
    assert len({json.dumps(assign(f"sim_{i:012x}", range(14), choices), sort_keys=True) for i in range(5)}) > 1


def test_every_agent_gets_exactly_one_model_for_any_weights():
    for n in (1, 2, 5, 14, 33):
        got = assign(SID, range(n), weighted((CLAUDE, 0.3), (HAIKU, 5), (GPT, 1)))
        assert sorted(got) == list(range(n))


def test_overrides_change_only_the_named_agents():
    choices = weighted((CLAUDE, 1), (HAIKU, 1))
    base = build_mix(SID, range(6), choices, {}, ["llm", "boost"])
    agent = next(k for k, v in base["assignments"].items() if v == HAIKU)

    mix = build_mix(SID, range(6), choices, {agent: CLAUDE}, ["llm", "boost"])

    assert mix["assignments"][agent] == CLAUDE
    assert {k: v for k, v in mix["assignments"].items() if k != agent} == {
        k: v for k, v in base["assignments"].items() if k != agent
    }
    assert mix["overrides"] == {agent: CLAUDE}


@pytest.mark.parametrize(
    "choices, overrides, message",
    [
        (weighted(({"provider": "nope", "model": "m"}, 1)), {}, "unknown provider"),
        (weighted(({"provider": "llm", "model": " "}, 1)), {}, "model is required"),
        (weighted((CLAUDE, 0)), {}, "weight"),
        (weighted((CLAUDE, 1), (CLAUDE, 2)), {}, "duplicate"),
        (weighted((CLAUDE, 1)), {"99": CLAUDE}, "unknown agent"),
        (weighted((CLAUDE, 1)), {"0": HAIKU}, "not one of the choices"),
    ],
)
def test_bad_input_is_refused(choices, overrides, message):
    with pytest.raises(ValueError, match=message):
        build_mix(SID, range(3), choices, overrides, ["llm", "boost"])


# ---------- providers ----------


@pytest.fixture
def env(monkeypatch):
    monkeypatch.setenv("LLM_API_KEY", "sk-llm-secret")
    monkeypatch.setenv("LLM_BASE_URL", "https://api.anthropic.com/v1/")
    monkeypatch.setenv("LLM_MODEL_NAME", "claude-sonnet-5-5")
    monkeypatch.setenv("LLM_BOOST_API_KEY", "sk-boost-secret")
    monkeypatch.setenv("LLM_BOOST_BASE_URL", "https://openrouter.ai/api/v1")
    monkeypatch.setenv("LLM_BOOST_MODEL_NAME", "anthropic/claude-haiku-5.5")
    monkeypatch.delenv(model_mix.SHIM_URL_ENV, raising=False)


def listing(answers):
    """A stand-in for the providers' GET /models, keyed by provider id."""
    return lambda provider: answers.get(provider.id)


def test_ui_sees_configured_providers_and_never_a_key(env, monkeypatch):
    monkeypatch.setattr(model_mix, "list_models", listing({"boost": ["openai/gpt-x", "anthropic/claude-haiku-5.5"]}))

    shown = model_mix.public_providers()

    assert [(p["id"], p["label"]) for p in shown] == [("llm", "Anthropic"), ("boost", "OpenRouter")]
    assert shown[0]["models"] == ["claude-sonnet-5-5"]  # listing failed: the configured id is still offered
    assert shown[1]["models"] == ["anthropic/claude-haiku-5.5", "openai/gpt-x"]
    assert "secret" not in json.dumps(shown) and "http" not in json.dumps(shown)


def test_chatgpt_plan_is_offered_only_while_the_shim_answers(env, monkeypatch):
    monkeypatch.setattr(model_mix, "list_models", listing({"chatgpt_plan": ["gpt-plan"]}))
    assert model_mix.public_providers()[-1] == {
        "id": "chatgpt_plan", "label": "ChatGPT Plan", "models": ["gpt-plan"], "default_model": "",
    }

    monkeypatch.delenv("LLM_BOOST_API_KEY")
    monkeypatch.setattr(model_mix, "list_models", listing({}))
    assert [p["id"] for p in model_mix.public_providers()] == ["llm"]


# ---------- API: persistence in simulation_config.json ----------


@pytest.fixture
def api(tmp_path, monkeypatch, env):
    monkeypatch.setattr(SimulationManager, "SIMULATION_DATA_DIR", str(tmp_path))
    config = {
        "simulation_id": SID,
        "time_config": {"total_simulation_hours": 24},
        "agent_configs": [{"agent_id": i, "entity_name": f"人物{i}", "entity_type": "Student"} for i in range(6)],
    }
    path = tmp_path / SID / "simulation_config.json"
    path.parent.mkdir()
    path.write_text(json.dumps(config, ensure_ascii=False), encoding="utf-8")
    app = create_app()
    app.config.update(TESTING=True)
    return app.test_client(), path


def stored(path):
    return json.loads(path.read_text(encoding="utf-8"))


def test_mix_and_override_persist_and_reload_unchanged(api):
    client, path = api
    url = f"/api/simulation/{SID}/model-mix"
    assert client.get(url).get_json()["data"]["assignments"] == {}

    choices = weighted((CLAUDE, 1), (HAIKU, 1))
    saved = client.put(url, json={"choices": choices, "overrides": {"2": CLAUDE}}).get_json()["data"]

    assert saved["assignments"]["2"] == CLAUDE
    assert counts(saved["assignments"])[HAIKU["model"]] in (2, 3)
    assert saved["agents"][2] == {"agent_id": 2, "name": "人物2", "entity_type": "Student"}
    on_disk = stored(path)
    assert on_disk["model_mix"] == {k: saved[k] for k in ("choices", "overrides", "assignments")}
    assert on_disk["time_config"] == {"total_simulation_hours": 24}
    assert client.get(url).get_json()["data"] == saved
    assert client.put(url, json={"choices": choices, "overrides": {"2": CLAUDE}}).get_json()["data"] == saved


def test_clearing_the_choices_restores_the_env_default(api):
    client, path = api
    url = f"/api/simulation/{SID}/model-mix"
    client.put(url, json={"choices": weighted((CLAUDE, 1))})
    assert "model_mix" in stored(path)

    assert client.put(url, json={"choices": []}).status_code == 200
    assert "model_mix" not in stored(path)


def test_api_refuses_bad_input_and_unknown_simulations(api):
    client, path = api
    bad = client.put(f"/api/simulation/{SID}/model-mix", json={"choices": weighted(({"provider": "x", "model": "m"}, 1))})
    assert bad.status_code == 400 and "unknown provider" in bad.get_json()["error"]
    assert "model_mix" not in stored(path)
    assert client.get("/api/simulation/sim_ffffffffffff/model-mix").status_code == 404
    assert client.put("/api/simulation/not-a-sim/model-mix", json={"choices": []}).status_code == 404


# ---------- the run: real camel/OASIS agents, a local fake upstream ----------


class Upstream:
    """Two OpenAI-compatible endpoints on one local server: /llm/v1 and /boost/v1."""

    def __init__(self):
        self.calls = []
        upstream = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                upstream.calls.append(
                    {"path": self.path, "key": self.headers["Authorization"], "model": body["model"]}
                )
                usage = {"prompt_tokens": 100, "completion_tokens": 10, "total_tokens": 110}
                if self.path.startswith("/plan/"):
                    usage["billing"] = "chatgpt_plan"
                reply = {
                    "id": "c1", "object": "chat.completion", "created": 0, "model": body["model"],
                    "choices": [{"index": 0, "finish_reason": "stop",
                                 "message": {"role": "assistant", "content": f"I am {body['model']}"}}],
                    "usage": usage,
                }
                data = json.dumps(reply).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def do_GET(self):
                listed = self.path == "/plan/v1/models" and self.headers["Authorization"] == "Bearer chatgpt-plan"
                data = json.dumps({"object": "list", "data": [{"id": "gpt-plan"}]}).encode() if listed else b"{}"
                self.send_response(200 if listed else 404)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def log_message(self, *args):
                pass

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_port}"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()


@pytest.fixture
def upstream(monkeypatch):
    up = Upstream()
    monkeypatch.setenv("LLM_API_KEY", "key-llm")
    monkeypatch.setenv("LLM_BASE_URL", f"{up.url}/llm/v1")
    monkeypatch.setenv("LLM_BOOST_API_KEY", "key-boost")
    monkeypatch.setenv("LLM_BOOST_BASE_URL", f"{up.url}/boost/v1")
    monkeypatch.setenv(model_mix.SHIM_URL_ENV, f"{up.url}/plan/v1")
    yield up
    up.server.shutdown()
    up.server.server_close()


def test_model_ids_come_from_the_providers_own_listing(upstream, monkeypatch):
    monkeypatch.setenv("LLM_MODEL_NAME", "claude-sonnet-5-5")
    monkeypatch.delenv("LLM_BOOST_MODEL_NAME", raising=False)

    shown = {p["id"]: p["models"] for p in model_mix.public_providers()}

    assert shown == {"llm": ["claude-sonnet-5-5"], "boost": [], "chatgpt_plan": ["gpt-plan"]}


def make_graph(n):
    """What the run scripts build: every agent on the one .env model."""
    default = ModelFactory.create(
        model_platform=ModelPlatformType.OPENAI, model_type="env-default", api_key="key-default", url="http://127.0.0.1:9/v1"
    )
    graph = AgentGraph()
    for i in range(n):
        info = UserInfo(name=f"agent{i}", description="d", profile=None, recsys_type="reddit")
        graph.add_agent(SocialAgent(agent_id=i, user_info=info, model=default))
    return graph, default


def backends(graph):
    return {agent_id: agent.model_backend for agent_id, agent in graph.get_agents()}


def interview(agent):
    """The scripts' interview path, without a platform to record the answer on."""

    async def run():
        async def no_platform(*args, **kwargs):
            return {"success": True}

        agent.env.action.perform_action = no_platform
        return await agent.perform_interview("Which model are you?")

    return asyncio.run(run())


def test_each_agent_runs_on_its_own_single_model(upstream, tmp_path, monkeypatch):
    from openai.resources.chat.completions import AsyncCompletions, Completions

    monkeypatch.setattr(Completions, "create", Completions.create)
    monkeypatch.setattr(AsyncCompletions, "create", AsyncCompletions.create)
    monkeypatch.setattr(ct, "_installed", False)
    log = tmp_path / "cost_log.jsonl"
    ct.install_sdk_cost_capture(CostContext(Phase.SIMULATION, simulation_id=SID, log_path=str(log)))

    graph, _ = make_graph(4)
    picks = {"0": CLAUDE, "1": HAIKU, "2": PLAN, "3": CLAUDE}

    applied = apply_agent_models(graph, {"model_mix": {"assignments": picks}})
    bound_agent_memory(graph)

    assert applied == {int(k): v["model"] for k, v in picks.items()}
    by_agent = backends(graph)
    for agent_id, backend in by_agent.items():
        assert backend.num_models == 1
        assert backend.scheduling_strategy.__name__ != "random_model"
        assert str(backend.model_type) == picks[str(agent_id)]["model"]
    assert by_agent[0].models[0] is by_agent[3].models[0]
    for agent_id, agent in graph.get_agents():
        assert agent.memory.get_context_creator().token_counter is by_agent[agent_id].token_counter

    for agent_id, agent in graph.get_agents():
        interview(agent)
        interview(agent)

    assert upstream.calls == [
        call
        for call in (
            {"path": "/llm/v1/chat/completions", "key": "Bearer key-llm", "model": CLAUDE["model"]},
            {"path": "/boost/v1/chat/completions", "key": "Bearer key-boost", "model": HAIKU["model"]},
            {"path": "/plan/v1/chat/completions", "key": "Bearer chatgpt-plan", "model": PLAN["model"]},
            {"path": "/llm/v1/chat/completions", "key": "Bearer key-llm", "model": CLAUDE["model"]},
        )
        for _ in range(2)
    ]

    events = read_records(str(log))
    assert [e["model"] for e in events] == [call["model"] for call in upstream.calls]
    sonnet, _, haiku, _, plan, *_ = events
    assert (sonnet["cost_source"], round(sonnet["cost_usd"], 6)) == ("price_table", 0.0003)
    assert (haiku["cost_source"], round(haiku["cost_usd"], 6)) == ("price_table", 0.000015)
    assert (plan["cost_source"], plan["cost_usd"]) == ("chatgpt_plan", 0.0)


def test_without_a_mix_agents_keep_the_env_model(upstream):
    graph, default = make_graph(3)
    before = backends(graph)

    assert apply_agent_models(graph, {"agent_configs": []}) == {}
    assert apply_agent_models(graph, {"model_mix": {"assignments": {}}}) == {}

    assert backends(graph) == before
    assert all(backend.models == [default] for backend in before.values())


def test_a_mix_naming_an_unconfigured_provider_stops_the_run(upstream, monkeypatch):
    monkeypatch.delenv("LLM_BOOST_API_KEY")
    graph, _ = make_graph(1)

    with pytest.raises(ValueError, match="boost.*not configured"):
        apply_agent_models(graph, {"model_mix": {"assignments": {"0": HAIKU}}})
