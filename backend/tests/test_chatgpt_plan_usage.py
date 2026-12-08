import json

import pytest

from app.chatgpt_plan import usage
from app.utils.cost_tracker import aggregate, read_records

SID = "sim_0123456789ab"
LIMITS = {
    "rateLimits": {
        "primary": {"usedPercent": 27, "windowDurationMins": 300, "resetsAt": 1796700000},
        "secondary": {"usedPercent": 43, "windowDurationMins": 10080, "resetsAt": 1797000000},
        "planType": "plus",
        "rateLimitReachedType": None,
    }
}
ACCOUNT = {"account": {"type": "chatgpt", "email": "Me@Example.com", "planType": "plus"}}


class FakeCodex:
    """Stands in for `codex app-server`: canned stdout lines, records what was written."""

    spawned = 0

    def __init__(self, replies):
        type(self).spawned += 1
        self.stdout = iter(json.dumps(r) + "\n" for r in replies)
        self.sent = []
        self.stdin = self
        self.closed = self.killed = False

    def write(self, text):
        self.sent.append(json.loads(text))

    def flush(self):
        pass

    def close(self):
        self.closed = True

    def wait(self, timeout=None):
        return 0

    def kill(self):
        self.killed = True


@pytest.fixture
def codex(monkeypatch, tmp_path):
    """Install a fake Codex CLI; returns a function that sets its replies and collects the processes."""
    processes = []
    replies = []

    def spawn(cmd, **kwargs):
        assert cmd[1:] == ["app-server"]
        processes.append(FakeCodex(replies))
        return processes[-1]

    def set_replies(*messages):
        replies[:] = messages
        return processes

    FakeCodex.spawned = 0
    monkeypatch.setattr(usage, "_cached", None)
    monkeypatch.setattr(usage.shutil, "which", lambda name: "codex")
    monkeypatch.setattr(usage.subprocess, "Popen", spawn)
    monkeypatch.setattr(usage, "PlanAuth", lambda: type("A", (), {"load": lambda self: {"email": "me@example.com"}})())
    return set_replies


def ok_replies(limits=LIMITS):
    return (
        {"id": 1, "result": {"userAgent": "codex"}},
        {"method": "account/rateLimits/updated", "params": {"rateLimits": {"primary": {"usedPercent": 99}}}},
        {"id": 2, "result": limits},
        {"id": 3, "result": ACCOUNT},
    )


def test_read_usage_runs_the_handshake_and_maps_the_windows(codex):
    processes = codex(*ok_replies())

    snapshot, reason, same_account = usage.read_usage()

    assert reason is None and same_account is True
    assert {k: snapshot[k] for k in snapshot if k != "read_at"} == {
        "five_hour_pct": 27,
        "five_hour_resets_at": 1796700000,
        "weekly_pct": 43,
        "weekly_resets_at": 1797000000,
        "plan_type": "plus",
        "limit_reached": False,
    }
    sent = processes[0].sent
    assert [m.get("method") for m in sent] == ["initialize", "initialized", "account/rateLimits/read", "account/read"]
    assert "id" not in sent[1]
    assert processes[0].closed


def test_read_usage_is_cached_until_max_age(codex):
    codex(*ok_replies())

    first = usage.read_usage()
    assert usage.read_usage() == first
    assert FakeCodex.spawned == 1
    usage.read_usage(max_age=0)
    assert FakeCodex.spawned == 2


def test_read_usage_without_codex_cli_gives_a_reason(codex, monkeypatch, tmp_path):
    codex()
    monkeypatch.setattr(usage.shutil, "which", lambda name: None)
    monkeypatch.setenv("APPDATA", str(tmp_path))

    snapshot, reason, _ = usage.read_usage()

    assert snapshot is None and "Codex CLI not found" in reason
    assert FakeCodex.spawned == 0


def test_read_usage_finds_codex_in_npm_folder_when_not_on_path(codex, monkeypatch, tmp_path):
    codex(*ok_replies())
    monkeypatch.setattr(usage.shutil, "which", lambda name: None)
    monkeypatch.setenv("APPDATA", str(tmp_path))
    (tmp_path / "npm").mkdir()
    (tmp_path / "npm" / "codex.cmd").write_text("")

    snapshot, reason, _ = usage.read_usage()

    assert snapshot is not None and reason is None
    assert FakeCodex.spawned == 1


def test_read_usage_reports_codex_errors_and_early_exit(codex):
    codex({"id": 1, "result": {}}, {"id": 2, "error": {"code": -32600, "message": "not logged in"}})
    snapshot, reason, _ = usage.read_usage()
    assert snapshot is None and "not logged in" in reason

    processes = codex({"id": 1, "result": {}})
    snapshot, reason, _ = usage.read_usage(max_age=0)
    assert snapshot is None and "exited before answering" in reason
    assert processes[-1].closed


def test_different_accounts_are_flagged(codex, monkeypatch):
    codex(*ok_replies())
    monkeypatch.setattr(usage, "PlanAuth", lambda: type("A", (), {"load": lambda self: {"email": "other@example.com"}})())

    assert usage.read_usage()[2] is False


def test_uses_plan_for_a_plan_agent_or_a_shim_base_url(monkeypatch):
    for name in ("LLM_BASE_URL", "LLM_BOOST_BASE_URL", "CHATGPT_PLAN_BASE_URL"):
        monkeypatch.delenv(name, raising=False)
    plan_mix = {"model_mix": {"assignments": {"0": {"provider": "llm"}, "1": {"provider": "chatgpt_plan"}}}}
    assert usage.uses_plan(plan_mix)
    assert not usage.uses_plan({"model_mix": {"assignments": {"0": {"provider": "llm"}}}})
    assert not usage.uses_plan({})

    monkeypatch.setenv("LLM_BOOST_BASE_URL", "http://localhost:8787/v1")
    assert usage.uses_plan({})


def snap(stage, five, weekly, five_reset=1000, weekly_reset=9000, sid=SID):
    return {
        "kind": "plan_usage", "phase": "simulation", "simulation_id": sid, "stage": stage,
        "five_hour_pct": five, "five_hour_resets_at": five_reset,
        "weekly_pct": weekly, "weekly_resets_at": weekly_reset,
    }


def test_run_usage_deltas_follow_a_window_reset_and_only_the_latest_run():
    records = [
        snap("start", 1, 1),
        snap("end", 50, 50),  # an earlier run of the same simulation
        snap("start", 90, 41),
        snap("during", 98, 42),
        snap("during", 4, 43, five_reset=19000),  # the 5-hour window rolled over
        snap("end", 10, 43, five_reset=19000),
        {"phase": "simulation", "simulation_id": SID, "prompt_tokens": 5},
    ]

    [run] = usage.run_usage(records)

    assert run["simulation_id"] == SID
    assert run["start"]["five_hour_pct"] == 90 and run["latest"]["five_hour_pct"] == 10
    assert run["five_hour_delta"] == 8 + 4 + 6
    assert run["weekly_delta"] == 2


def test_tracker_records_snapshots_that_aggregate_ignores_and_warns_once(codex, tmp_path):
    sim_dir = tmp_path / SID
    warnings = []
    tracker = usage.UsageTracker(str(sim_dir), warnings.append, interval_s=0)

    codex(*ok_replies())
    tracker.record("start")
    high = json.loads(json.dumps(LIMITS))
    high["rateLimits"]["primary"]["usedPercent"] = 96
    codex(*ok_replies(high))
    tracker.tick()
    tracker.record("end")

    records = read_records(str(sim_dir / "cost_log.jsonl"))
    assert [r["stage"] for r in records] == ["start", "during", "end"]
    assert all(r["simulation_id"] == SID for r in records)
    assert len(warnings) == 2 and "80%" in warnings[0] and "95%" in warnings[1]
    assert usage.run_usage(records)[0]["five_hour_delta"] == 69

    call = {"phase": "simulation", "simulation_id": SID, "prompt_tokens": 5, "completion_tokens": 1, "cost_usd": 0.0}
    assert aggregate(records + [call]) == aggregate([call])
    assert aggregate(records) == aggregate([])


def test_tracker_never_raises_and_says_why_usage_is_not_tracked(codex, monkeypatch, tmp_path):
    codex()
    monkeypatch.setattr(usage.shutil, "which", lambda name: None)
    monkeypatch.setenv("APPDATA", str(tmp_path))
    warnings = []

    usage.UsageTracker(str(tmp_path / SID), warnings.append).record("start")

    assert len(warnings) == 1 and "not tracked" in warnings[0]
    assert not (tmp_path / SID / "cost_log.jsonl").exists()


def test_runner_tracks_only_plan_runs_and_warns_into_the_simulation_log(codex, tmp_path, monkeypatch):
    import io

    from app.services.simulation_runner import SimulationRunner

    for name in ("LLM_BASE_URL", "LLM_BOOST_BASE_URL", "CHATGPT_PLAN_BASE_URL"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(SimulationRunner, "RUN_STATE_DIR", str(tmp_path))
    (tmp_path / SID).mkdir()
    config = tmp_path / SID / "simulation_config.json"

    config.write_text(json.dumps({"agent_configs": []}), encoding="utf-8")
    assert SimulationRunner._plan_usage_tracker(SID) is None

    config.write_text(json.dumps({"model_mix": {"assignments": {"0": {"provider": "chatgpt_plan"}}}}), encoding="utf-8")
    log = io.StringIO()
    monkeypatch.setitem(SimulationRunner._stdout_files, SID, log)
    high = json.loads(json.dumps(LIMITS))
    high["rateLimits"]["primary"]["usedPercent"] = 85
    codex(*ok_replies(high))

    SimulationRunner._plan_usage_tracker(SID).record("start")

    assert "5-hour ChatGPT plan usage is at 85% (crossed 80%)" in log.getvalue()
    assert log.getvalue().endswith("\n")
