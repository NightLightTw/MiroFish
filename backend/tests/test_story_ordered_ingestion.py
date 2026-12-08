from datetime import datetime
from types import SimpleNamespace

import pytest
from flask import Flask

from app.api import graph as graph_api
from app.models.project import Project, ProjectStatus
from app.models.task import TaskManager, TaskStatus
from app.services import graph_builder as graph_builder_module
from app.services.graph_builder import GraphBuilderService
from app.services.text_processor import TextProcessor


MARKED_SEED = (
    "# Title\n\n"
    "<!-- episode: YS1E1 reference_time: 2025-10-03 -->\n"
    "## Episode one\n\nArman dives.\n\n"
    "<!-- episode: ITNS1E1 reference_time: 2025-10-04T06:30:00+02:00 -->\n"
    "## Episode two\n\nSylvie boards the plane.\n\n"
    "<!-- episode: ITNS1E2 -->\n"
    "## Episode three\n\nThe plane lands.\n"
)


def test_markers_split_the_seed_into_ordered_sections_with_story_time():
    sections = TextProcessor.split_sections(MARKED_SEED, chunk_size=500, overlap=50)

    assert [(s.episode_id, s.reference_time) for s in sections] == [
        (None, None),
        ("YS1E1", "2025-10-03T00:00:00Z"),
        ("ITNS1E1", "2025-10-04T04:30:00Z"),
        ("ITNS1E2", None),
    ]
    assert [s.chunks for s in sections] == [
        ["# Title"],
        ["## Episode one\n\nArman dives."],
        ["## Episode two\n\nSylvie boards the plane."],
        ["## Episode three\n\nThe plane lands."],
    ]


def test_a_long_section_is_chunked_without_crossing_into_the_next_one():
    text = (
        "<!-- episode: A reference_time: 2025-01-01 -->\n"
        + "a" * 120
        + "\n<!-- episode: B reference_time: 2025-01-02 -->\n"
        + "b" * 30
    )

    first, second = TextProcessor.split_sections(text, chunk_size=50, overlap=10)

    assert len(first.chunks) > 1
    assert set("".join(first.chunks)) == {"a"}
    assert second.chunks == ["b" * 30]


def test_a_seed_without_markers_keeps_the_plain_chunks():
    text = "plain text. " * 200

    sections = TextProcessor.split_sections(text, chunk_size=500, overlap=50)

    assert len(sections) == 1
    assert (sections[0].episode_id, sections[0].reference_time) == (None, None)
    assert sections[0].chunks == TextProcessor.split_text(text, 500, 50)


def test_an_unreadable_story_time_names_the_episode():
    with pytest.raises(ValueError, match="E9"):
        TextProcessor.split_sections(
            "<!-- episode: E9 reference_time: next-week -->\nbody"
        )


class FakeZepBatches:
    """Zep Batch API double that finishes a batch on its second poll."""

    def __init__(self):
        self.events = []
        self.items = {}
        self.polls = {}

    def create(self, *, metadata):
        batch_id = f"batch-{len(self.items) + 1}"
        self.items[batch_id] = []
        self.events.append(("create", batch_id))
        return SimpleNamespace(batch_id=batch_id)

    def add(self, *, batch_id, items):
        start = len(self.items[batch_id])
        self.items[batch_id].extend(items)
        self.events.append(("add", batch_id))
        return [
            SimpleNamespace(sequence_index=start + offset, episode_uuid=f"{batch_id}-ep-{start + offset}")
            for offset in range(len(items))
        ]

    def process(self, *, batch_id):
        self.events.append(("process", batch_id))

    def get(self, *, batch_id):
        self.polls[batch_id] = self.polls.get(batch_id, 0) + 1
        done = self.polls[batch_id] >= 2
        total = len(self.items.get(batch_id, [])) or 1
        if done:
            self.events.append(("finished", batch_id))
        return SimpleNamespace(
            status="succeeded" if done else "processing",
            progress=SimpleNamespace(
                percent_complete=100.0 if done else 0.0,
                succeeded_items=total if done else 0,
                processing_items=0 if done else total,
                failed_items=0,
            ),
        )

    def list_items(self, *, batch_id, limit, cursor):
        count = len(self.items.get(batch_id, [])) or 1
        return SimpleNamespace(
            items=[
                SimpleNamespace(
                    sequence_index=index,
                    status="succeeded",
                    episode_uuid=f"{batch_id}-ep-{index}",
                    source_uuid=f"{batch_id}-ep-{index}",
                )
                for index in range(count)
            ],
            next_cursor=None,
        )


def _run_build(monkeypatch, project, text):
    """Run POST /api/graph/build and its background task to completion."""
    batches = FakeZepBatches()
    targets = []

    class Thread:
        def __init__(self, *, target, daemon):
            targets.append(target)

        def start(self):
            pass

    monkeypatch.setattr(graph_api.Config, "ZEP_API_KEY", "test-key")
    monkeypatch.setattr(
        graph_builder_module,
        "get_zep_client",
        lambda _key: SimpleNamespace(batch=batches),
    )
    monkeypatch.setattr(graph_builder_module.time, "sleep", lambda _seconds: None)
    monkeypatch.setattr(
        GraphBuilderService,
        "create_graph",
        lambda self, name, graph_id_callback=None: graph_id_callback("graph-1") or "graph-1",
    )
    monkeypatch.setattr(GraphBuilderService, "set_ontology", lambda self, *_args: None)
    monkeypatch.setattr(
        GraphBuilderService,
        "get_graph_data",
        lambda self, _graph_id: {"node_count": 1, "edge_count": 1},
    )
    monkeypatch.setattr(graph_api.threading, "Thread", Thread)
    for name, value in {
        "get_project": lambda _cls, _project_id: project,
        "get_extracted_text": lambda _cls, _project_id: text,
        "save_project": lambda _cls, _project: None,
    }.items():
        monkeypatch.setattr(graph_api.ProjectManager, name, classmethod(value))

    with Flask(__name__).test_request_context(
        "/api/graph/build",
        method="POST",
        json={"project_id": project.project_id},
    ):
        result = graph_api.build_graph()
    response = result[0] if isinstance(result, tuple) else result
    task_id = response.get_json()["data"]["task_id"]
    targets[0]()
    return batches, TaskManager().get_task(task_id)


def _project(status, **overrides):
    now = datetime.now().isoformat()
    fields = dict(
        project_id="proj-story",
        name="Project",
        status=status,
        created_at=now,
        updated_at=now,
        ontology={"entity_types": [], "edge_types": []},
    )
    fields.update(overrides)
    return Project(**fields)


def test_marked_seed_is_sent_one_section_at_a_time_with_its_story_time(monkeypatch):
    project = _project(ProjectStatus.ONTOLOGY_GENERATED)

    batches, task = _run_build(monkeypatch, project, MARKED_SEED)

    assert task.status == TaskStatus.COMPLETED
    assert project.status == ProjectStatus.GRAPH_COMPLETED
    assert batches.events == [
        step
        for batch_id in ("batch-1", "batch-2", "batch-3", "batch-4")
        for step in (
            ("create", batch_id),
            ("add", batch_id),
            ("process", batch_id),
            ("finished", batch_id),
        )
    ]
    sent = [
        [(item.data, item.created_at) for item in batches.items[batch_id]]
        for batch_id in ("batch-1", "batch-2", "batch-3", "batch-4")
    ]
    assert sent == [
        [("# Title", None)],
        [("## Episode one\n\nArman dives.", "2025-10-03T00:00:00Z")],
        [("## Episode two\n\nSylvie boards the plane.", "2025-10-04T04:30:00Z")],
        [("## Episode three\n\nThe plane lands.", None)],
    ]


def test_unmarked_seed_still_goes_out_as_one_batch(monkeypatch):
    project = _project(ProjectStatus.ONTOLOGY_GENERATED)
    text = "plain text. " * 200

    batches, task = _run_build(monkeypatch, project, text)

    assert task.status == TaskStatus.COMPLETED
    assert [event for event in batches.events if event[0] == "create"] == [
        ("create", "batch-1")
    ]
    assert [item.data for item in batches.items["batch-1"]] == TextProcessor.split_text(
        text, 500, 50
    )
    assert project.zep_batch_operation_id == GraphBuilderService.build_operation_id(
        "graph-1", TextProcessor.split_text(text, 500, 50)
    )


def test_restart_resumes_at_the_section_whose_batch_was_in_flight(monkeypatch):
    sections = TextProcessor.split_sections(MARKED_SEED, 500, 50)
    in_flight = 2
    project = _project(
        ProjectStatus.GRAPH_BUILDING,
        graph_id="graph-1",
        graph_build_task_id="task-lost-in-restart",
        zep_batch_id="batch-in-flight",
        zep_batch_operation_id=GraphBuilderService.build_operation_id(
            "graph-1",
            sections[in_flight].chunks,
            f"{in_flight}:{sections[in_flight].episode_id}:{sections[in_flight].reference_time}",
        ),
    )

    batches, task = _run_build(monkeypatch, project, MARKED_SEED)

    assert task.status == TaskStatus.COMPLETED
    assert batches.events[0] == ("finished", "batch-in-flight")
    assert [event for event in batches.events if event[0] == "create"] == [
        ("create", "batch-1")
    ]
    assert [item.data for item in batches.items["batch-1"]] == sections[3].chunks
