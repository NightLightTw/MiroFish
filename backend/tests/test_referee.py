import asyncio
import json

from scripts import referee as rf

STATUSES = ["alive", "dead", "unknown"]
TABLE = [
    {"name": "Alice", "aliases": ["小愛"], "status": "alive", "location": "城堡"},
    {"name": "Bob", "aliases": [], "status": "alive", "location": "港口"},
]


def _write_actions(sim_dir, platform, rows):
    d = sim_dir / platform
    d.mkdir(exist_ok=True)
    (d / "actions.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows), encoding="utf-8")


def _row(rnd, action_type, text, name="Bob"):
    return {"round": rnd, "agent_id": 1, "agent_name": name, "action_type": action_type, "action_args": {"content": text}}


def test_window_lines_filters_by_round_and_action_type(tmp_path):
    _write_actions(tmp_path, "twitter", [
        _row(0, "CREATE_POST", "初始"),
        _row(1, "CREATE_POST", "一"),
        _row(2, "LIKE_POST", "x"),
        _row(2, "CREATE_COMMENT", "二"),
        _row(3, "CREATE_POST", "三"),
    ])
    _write_actions(tmp_path, "reddit", [_row(2, "QUOTE_POST", "引用")])

    assert rf.window_lines(str(tmp_path), 0, 2) == [
        "R01 t [Bob] CREATE_POST: 一",
        "R02 t [Bob] CREATE_COMMENT: 二",
        "R02 r [Bob] QUOTE_POST: 引用",
    ]
    assert rf.window_lines(str(tmp_path), -1, 0) == ["R00 t [Bob] CREATE_POST: 初始"]


def test_settle_drops_noop_and_unknown_name_changes():
    seen = {}

    def call(messages, schema):
        seen["schema"] = schema
        return {"changes": [
            {"name": "Alice", "status": "dead", "location": "城堡", "evidence": "R01"},
            {"name": "Bob", "status": "alive", "location": "港口", "evidence": "R01"},
            {"name": "Nobody", "status": "dead", "location": "", "evidence": "R01"},
            {"name": "Bob", "status": "zombie", "location": "", "evidence": "R01"},
        ]}, {"cost": 0.5}

    changes, usage = rf.settle(TABLE, ["R01 t [Bob] CREATE_POST: x"], STATUSES, call)

    assert [(c["name"], c["status"]) for c in changes] == [("Alice", "dead")]
    assert usage == {"cost": 0.5}
    item = seen["schema"]["schema"]["properties"]["changes"]["items"]["properties"]
    assert item["name"]["enum"] == ["Alice", "Bob"] and item["status"]["enum"] == STATUSES


def test_settle_without_lines_skips_the_llm():
    def call(*a):
        raise AssertionError("must not be called")

    assert rf.settle(TABLE, [], STATUSES, call) == ([], {})


def test_apply_updates_rows_and_keeps_aliases():
    new = rf.apply(TABLE, [{"name": "Alice", "status": "dead", "location": "墓園", "evidence": "e"}])

    assert new[0] == {"name": "Alice", "aliases": ["小愛"], "status": "dead", "location": "墓園"}
    assert new[1] == TABLE[1]
    assert TABLE[0]["status"] == "alive"


def test_narration_text():
    assert rf.narration({"name": "A", "status": "dead", "location": "x"}) == "【旁白】A已死亡。"
    assert rf.narration({"name": "A", "status": "alive", "location": "港口"}) == "【旁白】A現在在港口。"


def _referee(tmp_path, call, platforms=2, timeout=5):
    config = {"every": 2, "model": "m", "statuses": STATUSES, "table": TABLE}
    return rf.Referee(config, str(tmp_path), platforms, call=call, timeout=timeout)


def _kill_alice(calls):
    def call(messages, schema):
        calls.append(1)
        return {"changes": [{"name": "Alice", "status": "dead", "location": "城堡", "evidence": "R01"}]}, {"cost": 1}
    return call


def test_barrier_gives_both_platforms_one_settlement(tmp_path):
    _write_actions(tmp_path, "twitter", [_row(1, "CREATE_POST", "Alice 倒下了")])
    calls = []
    ref = _referee(tmp_path, _kill_alice(calls))

    async def run():
        async def late():
            await asyncio.sleep(0.05)
            return await ref.checkpoint(2)
        return await asyncio.gather(ref.checkpoint(2), late())

    a, b = asyncio.run(run())

    assert a is b and a.dead_names == {"Alice"}
    assert a.narrations == [("Alice", "【旁白】Alice已死亡。")]
    assert len(calls) == 1
    state = json.loads((tmp_path / "referee_state.json").read_text(encoding="utf-8"))
    assert state["table"][0]["status"] == "dead"
    assert state["checkpoints"][0]["round"] == 2
    assert state["checkpoints"][0]["usage"] == {"cost": 1}


def test_checkpoint_skips_non_multiples_but_settles_final_round(tmp_path):
    _write_actions(tmp_path, "twitter", [_row(1, "CREATE_POST", "x")])
    ref = _referee(tmp_path, _kill_alice([]), platforms=1)

    async def run():
        return await ref.checkpoint(1, 3), await ref.checkpoint(3, 3)

    first, last = asyncio.run(run())

    assert first is None and last.dead_names == {"Alice"}


def test_timeout_settles_with_one_platform(tmp_path):
    _write_actions(tmp_path, "twitter", [_row(1, "CREATE_POST", "x")])
    calls = []
    ref = _referee(tmp_path, _kill_alice(calls), platforms=2, timeout=0.1)

    result = asyncio.run(ref.checkpoint(2))

    assert result.dead_names == {"Alice"} and len(calls) == 1


def test_llm_failure_keeps_table_and_records_error(tmp_path):
    _write_actions(tmp_path, "twitter", [_row(1, "CREATE_POST", "x")])

    def boom(messages, schema):
        raise RuntimeError("503")

    ref = _referee(tmp_path, boom, platforms=1)

    result = asyncio.run(ref.checkpoint(2))

    assert result.narrations == [] and result.dead_names == set()
    state = json.loads((tmp_path / "referee_state.json").read_text(encoding="utf-8"))
    assert state["table"] == TABLE
    assert state["checkpoints"][0]["error"] == "503" and state["checkpoints"][0]["changes"] == []


def test_agent_ids_match_name_or_alias(tmp_path):
    ref = _referee(tmp_path, None)

    assert ref.agent_ids("Alice", {3: "小愛", 5: "alice", 7: "Bob"}) == [3, 5]
    assert ref.agent_ids("Ghost", {1: "Ghost"}) == []
