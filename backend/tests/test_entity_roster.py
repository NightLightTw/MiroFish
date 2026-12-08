"""The roster a user reviews before prepare, and what prepare builds from it."""
import json
import threading
import time

from app import create_app
from app.api import simulation as simulation_api
from app.config import Config
from app.services import oasis_profile_generator as generator_module
from app.services import simulation_manager as simulation_manager_module
from app.services.entity_roster import build_roster, likely_duplicates
from app.services.simulation_manager import SimulationManager, SimulationState, SimulationStatus
from app.services.zep_entity_reader import EntityNode, FilteredEntities


def _entity(name, label="Person"):
    return EntityNode(
        uuid=f"uuid::{label}::{name}",
        name=name,
        labels=["Entity", label],
        summary=f"Summary of {name}",
        attributes={},
    )


def _reader_for(entities):
    class Reader:
        def __init__(self, *args, **kwargs):
            pass

        def filter_defined_entities(self, **kwargs):
            return FilteredEntities(
                entities=list(entities),
                entity_types={"Person"},
                total_count=len(entities),
                filtered_count=len(entities),
            )

    return Reader


def _flagged(entities):
    names = {entity.uuid: entity.name for entity in entities}
    return {names[uuid]: sorted(others) for uuid, others in likely_duplicates(entities).items()}


def test_a_short_name_is_flagged_against_the_full_name():
    entities = [
        _entity("Laura"),
        _entity("Laura Djalo"),
        _entity("Hatice"),
        _entity("Hatice Sultan"),
        _entity("hatice."),
        _entity("Marco"),
    ]

    assert _flagged(entities) == {
        "Laura": ["Laura Djalo"],
        "Laura Djalo": ["Laura"],
        "Hatice": ["Hatice Sultan", "hatice."],
        "Hatice Sultan": ["Hatice", "hatice."],
        "hatice.": ["Hatice", "Hatice Sultan"],
    }


def test_near_identical_spellings_and_cjk_containment_are_flagged():
    assert _flagged([_entity("Katherine Hale"), _entity("Katharine Hale")]) == {
        "Katherine Hale": ["Katharine Hale"],
        "Katharine Hale": ["Katherine Hale"],
    }
    assert _flagged([_entity("蘿拉"), _entity("蘿拉賈洛")]) == {
        "蘿拉": ["蘿拉賈洛"],
        "蘿拉賈洛": ["蘿拉"],
    }


def test_different_people_and_different_types_are_not_flagged():
    entities = [
        _entity("Laura"),
        _entity("Laura", label="Organization"),
        _entity("Lauren"),
        _entity("Al"),
        _entity("Alan Reyes"),
        _entity("王"),
        _entity("王小明"),
    ]

    assert _flagged(entities) == {}


def test_roster_rows_keep_graph_order_and_mark_unticked_entities():
    entities = [_entity("Laura"), _entity("Laura Djalo"), _entity("Marco")]

    rows = build_roster(entities, [entities[1].uuid])

    assert [row["name"] for row in rows] == ["Laura", "Laura Djalo", "Marco"]
    assert [row["excluded"] for row in rows] == [False, True, False]
    assert rows[0] == {
        "uuid": entities[0].uuid,
        "name": "Laura",
        "type": "Person",
        "summary": "Summary of Laura",
        "duplicate_of": ["Laura Djalo"],
        "excluded": False,
    }


def _stub_generators(monkeypatch, seen):
    class ProfileGenerator:
        def __init__(self, *args, **kwargs):
            pass

        def generate_profiles_from_entities(self, entities, **kwargs):
            seen["profiles"] = [entity.name for entity in entities]
            return [
                generator_module.OasisAgentProfile(
                    user_id=idx, user_name=f"user_{idx}", name=entity.name, bio="", persona="",
                )
                for idx, entity in enumerate(entities)
            ]

        def save_profiles(self, **kwargs):
            pass

    class Parameters:
        generation_reasoning = ""

        def to_json(self):
            return "{}"

    class ConfigGenerator:
        def __init__(self, *args, **kwargs):
            pass

        def generate_config(self, entities, **kwargs):
            seen["configs"] = [entity.name for entity in entities]
            return Parameters()

    monkeypatch.setattr(simulation_manager_module, "OasisProfileGenerator", ProfileGenerator)
    monkeypatch.setattr(simulation_manager_module, "SimulationConfigGenerator", ConfigGenerator)


def test_prepare_builds_only_ticked_entities_and_a_reprepare_keeps_the_choice(tmp_path, monkeypatch):
    entities = [_entity("Laura"), _entity("Laura Djalo"), _entity("None"), _entity("Marco")]
    seen = {}
    _stub_generators(monkeypatch, seen)
    monkeypatch.setattr(simulation_manager_module, "ZepEntityReader", _reader_for(entities))
    monkeypatch.setattr(SimulationManager, "SIMULATION_DATA_DIR", str(tmp_path))
    SimulationManager()._save_simulation_state(SimulationState(
        simulation_id="sim_roster", project_id="project", graph_id="graph",
        excluded_entity_uuids=[entities[0].uuid],
    ))

    for _ in range(2):
        seen.clear()
        state = SimulationManager().prepare_simulation(
            simulation_id="sim_roster", simulation_requirement="r", document_text="d",
        )
        assert seen["profiles"] == seen["configs"] == ["Laura Djalo", "Marco"]
        assert state.entities_count == state.profiles_count == 2

    saved = json.loads((tmp_path / "sim_roster" / "state.json").read_text(encoding="utf-8"))
    assert saved["excluded_entity_uuids"] == [entities[0].uuid]


def _client(tmp_path, monkeypatch, entities):
    monkeypatch.setattr(SimulationManager, "SIMULATION_DATA_DIR", str(tmp_path))
    monkeypatch.setattr(Config, "OASIS_SIMULATION_DATA_DIR", str(tmp_path))
    monkeypatch.setattr(simulation_api, "ZepEntityReader", _reader_for(entities))
    SimulationManager()._save_simulation_state(SimulationState(
        simulation_id="sim_api", project_id="project", graph_id="graph",
        excluded_entity_uuids=[entities[-1].uuid],
    ))
    app = create_app()
    app.config.update(TESTING=True)
    return app.test_client()


def test_roster_endpoint_lists_candidates_flags_and_earlier_choices(tmp_path, monkeypatch):
    entities = [_entity("Laura"), _entity("None"), _entity("Laura Djalo"), _entity("Marco")]
    client = _client(tmp_path, monkeypatch, entities)

    response = client.get("/api/simulation/sim_api/roster?entity_types=Person")

    assert response.status_code == 200
    data = response.json["data"]
    assert [(row["name"], row["duplicate_of"], row["excluded"]) for row in data["entities"]] == [
        ("Laura", ["Laura Djalo"], False),
        ("Laura Djalo", ["Laura"], False),
        ("Marco", [], True),
    ]
    assert data["skipped"] == [{"name": "None", "reason": "placeholder"}]
    assert client.get("/api/simulation/sim_missing_roster/roster").status_code == 404


def test_prepare_rejects_an_excluded_set_that_is_not_a_list_of_uuids(tmp_path, monkeypatch):
    entities = [_entity("Laura")]
    client = _client(tmp_path, monkeypatch, entities)
    project = type("Project", (), {"simulation_requirement": "r"})()
    monkeypatch.setattr(simulation_api.ProjectManager, "get_project", lambda _id: project)
    monkeypatch.setattr(simulation_api.ProjectManager, "get_extracted_text", lambda _id: "d")

    response = client.post("/api/simulation/prepare", json={
        "simulation_id": "sim_api", "excluded_entity_uuids": "uuid::Person::Laura",
    })

    assert response.status_code == 400
    saved = json.loads((tmp_path / "sim_api" / "state.json").read_text(encoding="utf-8"))
    assert saved["excluded_entity_uuids"] == [entities[-1].uuid]
    assert saved["status"] == "created"


def _prepare_client(tmp_path, monkeypatch, entities):
    client = _client(tmp_path, monkeypatch, entities)
    monkeypatch.setattr(simulation_manager_module, "ZepEntityReader", _reader_for(entities))
    project = type("Project", (), {"simulation_requirement": "r"})()
    monkeypatch.setattr(simulation_api.ProjectManager, "get_project", lambda _id: project)
    monkeypatch.setattr(simulation_api.ProjectManager, "get_extracted_text", lambda _id: "d")
    return client


def _wait_for_prepare(client, task_id):
    for _ in range(200):
        task = client.post("/api/simulation/prepare/status", json={"task_id": task_id}).json["data"]
        if task["status"] in ("completed", "failed"):
            return task
        time.sleep(0.05)
    raise AssertionError("prepare did not finish")


def test_a_second_prepare_joins_the_running_one_instead_of_generating_again(tmp_path, monkeypatch):
    entities = [_entity("Laura"), _entity("Marco")]
    seen = {}
    _stub_generators(monkeypatch, seen)
    stubbed = simulation_manager_module.OasisProfileGenerator
    generating = threading.Event()
    release = threading.Event()
    runs = []

    class SlowProfileGenerator(stubbed):
        def generate_profiles_from_entities(self, entities, **kwargs):
            runs.append(1)
            generating.set()
            assert release.wait(10)
            return super().generate_profiles_from_entities(entities, **kwargs)

    monkeypatch.setattr(simulation_manager_module, "OasisProfileGenerator", SlowProfileGenerator)
    client = _prepare_client(tmp_path, monkeypatch, entities)

    first = client.post("/api/simulation/prepare", json={"simulation_id": "sim_api"}).json["data"]
    try:
        assert generating.wait(10)
        second = client.post("/api/simulation/prepare", json={"simulation_id": "sim_api"}).json["data"]
        resumed = client.post("/api/simulation/prepare/status", json={"simulation_id": "sim_api"}).json["data"]
    finally:
        release.set()

    assert second["task_id"] == first["task_id"]
    assert second["already_running"] is True
    assert second["already_prepared"] is False
    assert (resumed["task_id"], resumed["status"]) == (first["task_id"], "processing")
    assert _wait_for_prepare(client, first["task_id"])["status"] == "completed"
    assert len(runs) == 1


def test_prepare_status_without_a_running_task_does_not_start_one(tmp_path, monkeypatch):
    entities = [_entity("Laura")]
    seen = {}
    _stub_generators(monkeypatch, seen)
    client = _prepare_client(tmp_path, monkeypatch, entities)

    status = client.post("/api/simulation/prepare/status", json={"simulation_id": "sim_api"}).json["data"]

    assert status["status"] == "not_started"
    assert seen == {}


def _mark_prepared(tmp_path, excluded, status):
    """A simulation whose personas and config were built for `excluded`."""
    SimulationManager()._save_simulation_state(SimulationState(
        simulation_id="sim_api", project_id="project", graph_id="graph", status=status,
        profiles_generated=True, config_generated=True, excluded_entity_uuids=excluded,
    ))
    sim_dir = tmp_path / "sim_api"
    (sim_dir / "reddit_profiles.json").write_text("[]", encoding="utf-8")
    (sim_dir / "twitter_profiles.csv").write_text("", encoding="utf-8")
    (sim_dir / "simulation_config.json").write_text(json.dumps({
        "agent_configs": [{"agent_id": 0}],
        "model_mix": {"choices": [], "overrides": {}, "assignments": {"0": {"provider": "p", "model": "m"}}},
    }), encoding="utf-8")


def test_confirming_a_different_roster_rebuilds_a_prepared_simulation(tmp_path, monkeypatch):
    laura, ana, marco = entities = [_entity("Laura"), _entity("Ana"), _entity("Marco")]
    seen = {}
    _stub_generators(monkeypatch, seen)
    client = _prepare_client(tmp_path, monkeypatch, entities)
    _mark_prepared(tmp_path, [marco.uuid], SimulationStatus.FAILED)

    started = client.post("/api/simulation/prepare", json={
        "simulation_id": "sim_api", "excluded_entity_uuids": [laura.uuid],
    }).json["data"]

    assert started["already_prepared"] is False
    assert started["model_mix_cleared"] is True
    assert _wait_for_prepare(client, started["task_id"])["status"] == "completed"
    assert seen["profiles"] == seen["configs"] == ["Ana", "Marco"]
    saved = json.loads((tmp_path / "sim_api" / "state.json").read_text(encoding="utf-8"))
    assert saved["excluded_entity_uuids"] == [laura.uuid]
    config = json.loads((tmp_path / "sim_api" / "simulation_config.json").read_text(encoding="utf-8"))
    assert "model_mix" not in config

    seen.clear()
    again = client.post("/api/simulation/prepare", json={
        "simulation_id": "sim_api", "excluded_entity_uuids": [laura.uuid],
    }).json["data"]

    assert again["already_prepared"] is True
    assert seen == {}


def test_a_different_roster_is_refused_while_the_simulation_runs(tmp_path, monkeypatch):
    laura, marco = entities = [_entity("Laura"), _entity("Marco")]
    seen = {}
    _stub_generators(monkeypatch, seen)
    client = _prepare_client(tmp_path, monkeypatch, entities)
    _mark_prepared(tmp_path, [marco.uuid], SimulationStatus.RUNNING)

    response = client.post("/api/simulation/prepare", json={
        "simulation_id": "sim_api", "excluded_entity_uuids": [laura.uuid],
    })

    assert response.status_code == 409
    assert seen == {}
    saved = json.loads((tmp_path / "sim_api" / "state.json").read_text(encoding="utf-8"))
    assert saved["excluded_entity_uuids"] == [marco.uuid]
    assert saved["status"] == "running"
