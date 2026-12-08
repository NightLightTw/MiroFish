import json

from app import create_app
from app.models.project import ProjectManager
from app.services.simulation_manager import SimulationManager

SPAN = {
    "kind": "phase", "phase": "simulation", "report_id": None,
    "started_at": "2026-01-01T00:00:00", "ended_at": "2026-01-01T00:01:00",
}


def _write_jsonl(path, records):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(json.dumps(r) for r in records) + "\n", encoding="utf-8")


def _client(tmp_path, monkeypatch):
    monkeypatch.setattr(ProjectManager, "PROJECTS_DIR", str(tmp_path / "projects"))
    monkeypatch.setattr(SimulationManager, "SIMULATION_DATA_DIR", str(tmp_path / "sims"))
    app = create_app()
    app.config.update(TESTING=True)
    return app.test_client()


def test_cost_api_merges_project_and_simulation_logs(tmp_path, monkeypatch):
    client = _client(tmp_path, monkeypatch)
    project = ProjectManager.create_project("p")
    pid = project.project_id
    sid = "sim_0123456789ab"
    _write_jsonl(
        tmp_path / "projects" / pid / "cost_log.jsonl",
        [{"phase": "ontology", "simulation_id": None, "prompt_tokens": 10,
          "completion_tokens": 1, "cost_usd": 0.5}],
    )
    sim_dir = tmp_path / "sims" / sid
    sim_dir.mkdir(parents=True)
    (sim_dir / "state.json").write_text(json.dumps({"project_id": pid}), encoding="utf-8")
    _write_jsonl(
        sim_dir / "cost_log.jsonl",
        [{"phase": "simulation", "simulation_id": sid, "prompt_tokens": 100,
          "completion_tokens": 10, "cost_usd": None}, {**SPAN, "simulation_id": sid}],
    )

    response = client.get(f"/api/cost/project/{pid}")

    assert response.status_code == 200
    data = response.json["data"]
    rows = {(r["phase"], r["simulation_id"]): r for r in data["phases"]}
    assert rows[("ontology", None)]["cost_usd"] == 0.5
    assert rows[("simulation", sid)]["duration_s"] == 60
    assert rows[("simulation", sid)]["cost_complete"] is False
    assert data["totals"]["calls"] == 2


def test_cost_api_rejects_path_traversal_ids(tmp_path, monkeypatch):
    client = _client(tmp_path, monkeypatch)
    for bad in ("..%5C..%5Csecret", "proj_x", "proj_0123456789ab%00"):
        assert client.get(f"/api/cost/project/{bad}").status_code == 400, bad
    assert client.get("/api/cost/project/..%5C..%5Csecret").status_code == 400


def test_cost_api_unknown_project_is_404(tmp_path, monkeypatch):
    client = _client(tmp_path, monkeypatch)
    assert client.get("/api/cost/project/proj_0123456789ab").status_code == 404


def test_plan_usage_api_returns_current_snapshot_and_run_deltas(tmp_path, monkeypatch):
    from app.api import cost as cost_api

    client = _client(tmp_path, monkeypatch)
    pid = ProjectManager.create_project("p").project_id
    sid = "sim_0123456789ab"
    sim_dir = tmp_path / "sims" / sid
    sim_dir.mkdir(parents=True)
    (sim_dir / "state.json").write_text(json.dumps({"project_id": pid}), encoding="utf-8")
    sample = {"kind": "plan_usage", "phase": "simulation", "simulation_id": sid,
              "five_hour_resets_at": 1000, "weekly_resets_at": 9000}
    _write_jsonl(
        sim_dir / "cost_log.jsonl",
        [{**sample, "stage": "start", "five_hour_pct": 17, "weekly_pct": 41},
         {**sample, "stage": "end", "five_hour_pct": 27, "weekly_pct": 43}],
    )
    current = {"five_hour_pct": 27, "weekly_pct": 43}
    monkeypatch.setattr(cost_api, "read_usage", lambda: (current, None, True))

    data = client.get(f"/api/cost/project/{pid}/plan-usage").json["data"]

    assert data["current"] == current and data["same_account"] is True
    [run] = data["runs"]
    assert (run["simulation_id"], run["five_hour_delta"], run["weekly_delta"]) == (sid, 10, 2)
    assert client.get(f"/api/cost/project/{pid}").json["data"]["totals"]["calls"] == 0
    assert client.get("/api/cost/project/proj_x/plan-usage").status_code == 400
