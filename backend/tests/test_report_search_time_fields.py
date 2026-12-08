from types import SimpleNamespace

import pytest

from app.services.zep_tools import ZepToolsService


def _edge(fact, **times):
    fields = dict(
        uuid_="edge-" + fact,
        name="REL",
        fact=fact,
        source_node_uuid="a",
        target_node_uuid="b",
        valid_at=None,
        invalid_at=None,
        expired_at=None,
    )
    fields.update(times)
    return SimpleNamespace(**fields)


def _service(edges=(), nodes=()):
    calls = []

    def search(**kwargs):
        calls.append(kwargs)
        if kwargs["scope"] == "edges":
            return SimpleNamespace(edges=list(edges), nodes=[])
        return SimpleNamespace(edges=[], nodes=list(nodes))

    service = object.__new__(ZepToolsService)
    service.client = SimpleNamespace(graph=SimpleNamespace(search=search))
    return service, calls


@pytest.fixture(autouse=True)
def _traditional_chinese_reports(monkeypatch):
    monkeypatch.setenv("MIROFISH_LLM_LANGUAGE", "zh-TW")


def test_report_text_shows_when_a_fact_held_and_that_it_was_replaced():
    service, _calls = _service(edges=[
        _edge(
            "Arman 是潛水教練",
            valid_at="2025-10-03T00:00:00Z",
            invalid_at="2025-10-11T08:30:00Z",
            expired_at="2026-12-08T07:50:00Z",
        ),
        _edge("Arman 加入 S-245", valid_at="2025-10-11T00:00:00Z"),
        _edge("舊事實", expired_at="2026-12-08T07:50:00Z"),
        _edge("沒有時間的事實"),
    ])

    result = service.quick_search("graph-id", "Arman")

    text = result.to_text()
    assert "Arman 是潛水教練（生效：2025-10-03；已失效：2025-10-11 08:30）" in text
    assert "Arman 加入 S-245（生效：2025-10-11）" in text
    assert "舊事實（已失效）" in text
    assert "4. 沒有時間的事實" in text.splitlines()
    assert result.edges[0]["fact"] == "Arman 是潛水教練"
    assert result.edges[0]["valid_at"] == "2025-10-03T00:00:00Z"
    assert result.edges[0]["invalid_at"] == "2025-10-11T08:30:00Z"
    assert result.edges[0]["expired_at"] == "2026-12-08T07:50:00Z"


def test_quick_search_adds_a_few_entity_summaries_to_the_edge_facts():
    service, calls = _service(
        edges=[_edge("Arman 加入 S-245")],
        nodes=[SimpleNamespace(uuid_="n1", name="Arman Kaya", labels=["Person"], summary="潛水教練")],
    )

    result = service.quick_search("graph-id", "Arman", limit=10)

    assert [(call["scope"], call["limit"]) for call in calls] == [("edges", 10), ("nodes", 3)]
    assert "[Arman Kaya]: 潛水教練" in result.to_text()
    assert result.nodes[0]["name"] == "Arman Kaya"


def test_a_long_entity_summary_is_cut_short_in_the_report_text():
    service, _calls = _service(
        nodes=[SimpleNamespace(uuid_="n1", name="Arman Kaya", labels=["Person"], summary="潛" * 301)],
    )

    result = service.quick_search("graph-id", "Arman")

    assert result.facts == ["[Arman Kaya]: " + "潛" * 300 + "…"]
    assert result.nodes[0]["summary"] == "潛" * 301


def test_entity_search_never_asks_for_more_than_the_edge_limit():
    service, calls = _service()

    service.quick_search("graph-id", "Arman", limit=2)

    assert [(call["scope"], call["limit"]) for call in calls] == [("edges", 2), ("nodes", 2)]


def test_insight_forge_reports_fact_times_and_entity_summaries(monkeypatch):
    service, calls = _service(
        edges=[_edge("Arman 是潛水教練", valid_at="2025-10-03T00:00:00Z", invalid_at="2025-10-11T00:00:00Z")],
        nodes=[SimpleNamespace(uuid_="n1", name="Arman Kaya", labels=["Person"], summary="潛水教練")],
    )
    monkeypatch.setattr(service, "_generate_sub_queries", lambda **_kwargs: ["子問題"])
    monkeypatch.setattr(service, "get_node_detail", lambda _uuid: None)

    result = service.insight_forge("graph-id", "Arman 的身分", "模擬需求")

    assert [(call["query"], call["scope"]) for call in calls] == [
        ("子問題", "edges"),
        ("Arman 的身分", "edges"),
        ("Arman 的身分", "nodes"),
    ]
    text = result.to_text()
    assert "Arman 是潛水教練（生效：2025-10-03；已失效：2025-10-11）" in text
    assert "[Arman Kaya]: 潛水教練" in text
