import asyncio
import threading
from types import SimpleNamespace

import pytest

from app.models.project import ProjectManager
from app.utils import cost_tracker as ct
from app.utils.cost_tracker import (
    CostContext,
    Phase,
    aggregate,
    cost_context,
    read_records,
    resolve_cost,
)
from app.utils.openai_chat_compat import create_chat_completion

PID = "proj_0123456789ab"
SID = "sim_0123456789ab"


@pytest.fixture
def project_log(tmp_path, monkeypatch):
    monkeypatch.setattr(ProjectManager, "PROJECTS_DIR", str(tmp_path))
    return tmp_path / PID / "cost_log.jsonl"


def fake_client(usage):
    response = SimpleNamespace(usage=usage, choices=[])
    completions = SimpleNamespace(create=lambda **kw: response)
    return SimpleNamespace(chat=SimpleNamespace(completions=completions))


def usage(prompt=1000, completion=100, cost=None):
    return SimpleNamespace(prompt_tokens=prompt, completion_tokens=completion, cost=cost)


def test_price_table_accepts_bare_and_routed_ids():
    expected = 1000 * 0.000002 + 100 * 0.00001
    for model in ("claude-sonnet-5-5", "anthropic/claude-sonnet-5.5"):
        cost, source = resolve_cost(model, 1000, 100)
        assert cost == pytest.approx(expected)
        assert source == "price_table"


def test_unknown_model_has_no_cost():
    assert resolve_cost("mystery-1", 10, 10) == (None, "unknown")


def test_provider_cost_beats_price_table():
    assert resolve_cost("claude-sonnet-5-5", 1000, 100, 0.123) == (0.123, "provider")


def test_event_is_tagged_with_context_ids(project_log):
    with cost_context(Phase.PREPARE, project_id=PID, simulation_id=SID):
        create_chat_completion(fake_client(usage()), model="claude-sonnet-5-5", messages=[])

    event, span = read_records(str(project_log))
    assert (event["phase"], event["project_id"], event["simulation_id"]) == ("prepare", PID, SID)
    assert (event["prompt_tokens"], event["completion_tokens"]) == (1000, 100)
    assert event["cost_source"] == "price_table"
    assert span["kind"] == "phase" and span["status"] == "ok" and span["phase"] == "prepare"


def test_context_set_inside_thread_target_tags_events(project_log):
    def target():
        with cost_context(Phase.REPORT, project_id=PID, simulation_id=SID, report_id="report_x"):
            create_chat_completion(fake_client(usage()), model="claude-haiku-5-5", messages=[])

    t = threading.Thread(target=target)
    t.start()
    t.join()
    events = [r for r in read_records(str(project_log)) if r.get("kind") != "phase"]
    assert [(e["phase"], e["report_id"]) for e in events] == [("report", "report_x")]


def test_calls_without_context_record_nothing(project_log):
    create_chat_completion(fake_client(usage()), model="claude-sonnet-5-5", messages=[])
    assert not project_log.exists()


def test_failed_phase_span_is_marked_failed(project_log):
    with pytest.raises(RuntimeError):
        with cost_context(Phase.GRAPH_BUILD, project_id=PID):
            raise RuntimeError("boom")
    assert read_records(str(project_log))[0]["status"] == "failed"


def test_recorder_failure_does_not_break_the_call(project_log, monkeypatch):
    monkeypatch.setattr(ct, "_log_path", lambda ctx: (_ for _ in ()).throw(OSError("disk")))
    with cost_context(Phase.ONTOLOGY, project_id=PID):
        response = create_chat_completion(fake_client(usage()), model="claude-sonnet-5-5", messages=[])
    assert response.usage.prompt_tokens == 1000


def test_sdk_wrapper_records_sync_and_async_usage(tmp_path, monkeypatch):
    from openai.resources.chat.completions import AsyncCompletions, Completions

    log = tmp_path / "cost_log.jsonl"
    response = SimpleNamespace(usage=usage(50, 5, cost=0.01), model="m")
    seen = {}

    def fake_sync(self, *a, **kw):
        seen["kw"] = kw
        return response

    async def fake_async(self, *a, **kw):
        return response

    monkeypatch.setattr(Completions, "create", fake_sync)
    monkeypatch.setattr(AsyncCompletions, "create", fake_async)
    monkeypatch.setattr(ct, "_installed", False)
    ct.install_sdk_cost_capture(CostContext(Phase.SIMULATION, simulation_id=SID, log_path=str(log)))

    openrouter = SimpleNamespace(_client=SimpleNamespace(base_url="https://openrouter.ai/api/v1/"))
    anthropic = SimpleNamespace(_client=SimpleNamespace(base_url="https://api.anthropic.com/v1/"))
    Completions.create(openrouter, model="anthropic/claude-haiku-5.5", messages=[])
    assert seen["kw"]["extra_body"] == {"usage": {"include": True}}
    Completions.create(anthropic, model="claude-sonnet-5-5", messages=[])
    assert "extra_body" not in seen["kw"]
    asyncio.run(AsyncCompletions.create(anthropic, model="claude-sonnet-5-5", messages=[]))

    events = read_records(str(log))
    assert [e["model"] for e in events] == [
        "anthropic/claude-haiku-5.5",
        "claude-sonnet-5-5",
        "claude-sonnet-5-5",
    ]
    assert all(e["phase"] == "simulation" and e["simulation_id"] == SID for e in events)
    assert all(e["cost_usd"] == 0.01 and e["cost_source"] == "provider" for e in events)


def _event(phase, sim=None, cost=0.5, model="claude-sonnet-5-5"):
    return {
        "phase": phase, "simulation_id": sim, "model": model,
        "prompt_tokens": 100, "completion_tokens": 10, "cost_usd": cost,
    }


def _span(phase, start, end, sim=None):
    return {
        "kind": "phase", "phase": phase, "simulation_id": sim, "report_id": None,
        "started_at": f"2026-01-01T00:00:{start:02d}", "ended_at": f"2026-01-01T00:00:{end:02d}",
    }


def test_aggregate_merges_backend_and_simulation_records_per_phase():
    records = [
        _event("ontology"), _span("ontology", 0, 10),
        _event("prepare", SID, 0.25), _span("prepare", 10, 40, SID),
        _event("simulation", SID, 1.0), _event("simulation", SID, None),
        _span("simulation", 40, 50, SID), _span("simulation", 40, 50, SID),  # duplicate span
        {"kind": "phase", "phase": "bogus"},
    ]
    result = aggregate(records)
    rows = {(r["phase"], r["simulation_id"]): r for r in result["phases"]}

    assert rows[("ontology", None)]["duration_s"] == 10
    assert rows[("prepare", SID)]["cost_usd"] == pytest.approx(0.25)
    sim = rows[("simulation", SID)]
    assert (sim["calls"], sim["cost_usd"], sim["cost_complete"], sim["duration_s"]) == (2, 1.0, False, 10)
    assert result["totals"]["cost_usd"] == pytest.approx(1.75)
    assert result["totals"]["cost_complete"] is False
    assert result["totals"]["duration_s"] == 50
    assert result["totals"]["calls"] == 4


def test_parallel_profile_generation_keeps_phase_tags(project_log):
    from app.services.oasis_profile_generator import OasisAgentProfile, OasisProfileGenerator

    generator = OasisProfileGenerator.__new__(OasisProfileGenerator)

    def fake_profile(entity, user_id, use_llm=True, **kwargs):
        create_chat_completion(fake_client(usage()), model="claude-sonnet-5-5", messages=[])
        return OasisAgentProfile(user_id, f"u{user_id}", f"u{user_id}", "bio", "persona")

    generator.generate_profile_from_entity = fake_profile
    entities = [
        SimpleNamespace(name=f"e{i}", uuid=str(i), summary="", get_entity_type=lambda: "Person")
        for i in range(4)
    ]

    with cost_context(Phase.PREPARE, project_id=PID, simulation_id=SID):
        generator.generate_profiles_from_entities(entities, parallel_count=3)

    calls = [r for r in read_records(str(project_log)) if r.get("model")]
    assert len(calls) == 4
    assert {r["phase"] for r in calls} == {"prepare"}


def test_chatgpt_plan_calls_cost_nothing_and_are_marked(project_log):
    usage = SimpleNamespace(prompt_tokens=1000, completion_tokens=100, billing="chatgpt_plan")
    with cost_context(Phase.PREPARE, project_id=PID):
        create_chat_completion(fake_client(usage), model="gpt-plan-model", messages=[])

    event = next(r for r in read_records(str(project_log)) if r.get("kind") != "phase")
    assert (event["prompt_tokens"], event["completion_tokens"]) == (1000, 100)
    assert (event["cost_usd"], event["cost_source"]) == (0.0, "chatgpt_plan")

    result = aggregate([event, _event("prepare", cost=0.5)])
    assert result["totals"]["cost_usd"] == pytest.approx(0.5)
    assert result["totals"]["cost_complete"] is True
    assert (result["totals"]["calls"], result["totals"]["plan_calls"]) == (2, 1)
    assert result["phases"][0]["plan_calls"] == 1
