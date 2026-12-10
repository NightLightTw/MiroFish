from scripts.scheduled_events import build_post_actions, group_events_by_round


def _event(content="内容", poster_agent_id=0, **extra):
    return {"content": content, "poster_agent_id": poster_agent_id, **extra}


def _contents(by_round):
    return {r: [e["content"] for e in events] for r, events in by_round.items()}


def test_events_are_spread_evenly_across_the_run_in_list_order():
    events = [_event(c) for c in "甲乙丙丁戊己庚"]

    by_round, warnings = group_events_by_round(events, total_rounds=40)

    assert warnings == []
    assert _contents(by_round) == {5: ["甲"], 10: ["乙"], 15: ["丙"], 20: ["丁"], 25: ["戊"], 30: ["己"], 35: ["庚"]}


def test_round_written_in_the_event_is_ignored():
    events = [_event("晚", round=99), _event("缺"), _event("早", round=1)]

    by_round, warnings = group_events_by_round(events, total_rounds=8)

    assert warnings == []
    assert _contents(by_round) == {2: ["晚"], 4: ["缺"], 6: ["早"]}


def test_more_events_than_rounds_share_rounds_and_all_fire():
    events = [_event(str(i)) for i in range(5)]

    by_round, warnings = group_events_by_round(events, total_rounds=3)

    assert warnings == []
    assert _contents(by_round) == {1: ["0", "1"], 2: ["2", "3"], 3: ["4"]}


def test_a_single_round_run_fires_every_event_in_round_one():
    by_round, warnings = group_events_by_round([_event("甲"), _event("乙")], total_rounds=1)

    assert warnings == []
    assert _contents(by_round) == {1: ["甲", "乙"]}


def test_empty_or_missing_list_is_a_no_op():
    for value in ([], None):
        by_round, warnings = group_events_by_round(value, total_rounds=3)
        assert by_round == {}
        assert warnings == []


def test_malformed_events_are_skipped_with_a_warning_and_valid_ones_survive():
    events = [
        "不是对象",
        _event(""),
        _event("   "),
        {"content": None},
        {"round": 1},
        _event("有效"),
    ]

    by_round, warnings = group_events_by_round(events, total_rounds=4)

    assert _contents(by_round) == {2: ["有效"]}
    assert len(warnings) == 5


def test_non_list_value_is_ignored_with_a_warning():
    by_round, warnings = group_events_by_round({"content": "x"}, total_rounds=3)

    assert by_round == {}
    assert len(warnings) == 1


def test_a_run_with_no_rounds_warns_that_events_will_not_fire():
    for total_rounds in (0, -1):
        by_round, warnings = group_events_by_round([_event("甲"), _event("乙")], total_rounds=total_rounds)

        assert by_round == {}
        assert len(warnings) == 1
        assert "2 条" in warnings[0]


class _Agent:
    def __init__(self, agent_id):
        self.agent_id = agent_id


def _get_agent_from(agents):
    def get_agent(agent_id):
        return agents[agent_id]
    return get_agent


def test_same_agent_posts_in_one_round_are_kept_as_a_list_in_order():
    agents = {0: _Agent(0), 1: _Agent(1)}
    posts = [
        {"poster_agent_id": 1, "content": "第一条"},
        {"poster_agent_id": 0, "content": "其他"},
        {"poster_agent_id": 1, "content": "第二条"},
        {"poster_agent_id": 1, "content": "第三条"},
    ]

    actions, posted, warnings = build_post_actions(posts, _get_agent_from(agents), lambda c: c)

    assert warnings == []
    assert actions[agents[1]] == ["第一条", "第二条", "第三条"]
    assert actions[agents[0]] == "其他"
    assert posted == [(1, "第一条"), (0, "其他"), (1, "第二条"), (1, "第三条")]


def test_unknown_agent_is_skipped_with_a_warning():
    agents = {0: _Agent(0)}
    posts = [{"poster_agent_id": 99, "content": "幽灵"}, {"poster_agent_id": 0, "content": "正常"}]

    actions, posted, warnings = build_post_actions(posts, _get_agent_from(agents), lambda c: c)

    assert actions == {agents[0]: "正常"}
    assert posted == [(0, "正常")]
    assert len(warnings) == 1
    assert "99" in warnings[0]


def test_missing_poster_agent_id_defaults_to_agent_zero():
    agents = {0: _Agent(0)}

    actions, posted, _ = build_post_actions([{"content": "默认"}], _get_agent_from(agents), lambda c: c)

    assert actions == {agents[0]: "默认"}
    assert posted == [(0, "默认")]
