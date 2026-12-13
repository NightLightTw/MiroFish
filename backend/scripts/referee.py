"""
Settle-only referee: every N rounds it reads the actions agents actually took,
settles their explicit consequences (death, moves) into a state table, and
hands back narrations plus the set of people who are now dead.

The referee never invents plot. A change is accepted only when the model cites
the action line that shows it. Off unless <sim_dir>/referee.json exists.

No OASIS dependency: the LLM is injected as `call(messages, json_schema) ->
(dict, usage)`.
"""

import asyncio
import json
import logging
import os
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Set, Tuple

logger = logging.getLogger(__name__)

CONFIG_FILE = "referee.json"
STATE_FILE = "referee_state.json"
CONTENT_ACTIONS = {"CREATE_POST", "CREATE_COMMENT", "QUOTE_POST"}
PLATFORM_TAGS = (("twitter", "t"), ("reddit", "r"))
BARRIER_TIMEOUT = 1800.0

SYSTEM_PROMPT = (
    "你是只負責結算的裁判（settle-only referee）。你會拿到一份人物狀態表，以及這段期間內"
    "所有角色實際做出的發文、留言與引用。\n"
    "規則：\n"
    "1. 只有當給定的行動明確顯示某人發生了死亡（含傷重致死）、或抵達／移動到某處時，才更新該人物。\n"
    "2. 沒有證據就不要改。絕對不可自行編造事件、替劇情加料或推測。\n"
    "3. 每一筆變更的 evidence 必須引用對應的輪次與那一行內容（例如 R03 t [某人] ...）。\n"
    "4. 只輸出有變更的人物，沒有變更就輸出空的 changes 陣列。"
)


def load_config(sim_dir: str) -> Optional[Dict[str, Any]]:
    path = os.path.join(sim_dir, CONFIG_FILE)
    if not os.path.exists(path):
        return None
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def window_lines(sim_dir: str, lo: int, hi: int) -> List[str]:
    rows: List[Tuple[int, str]] = []
    for platform, tag in PLATFORM_TAGS:
        path = os.path.join(sim_dir, platform, "actions.jsonl")
        if not os.path.exists(path):
            continue
        with open(path, encoding="utf-8") as f:
            for raw in f:
                try:
                    row = json.loads(raw)
                except json.JSONDecodeError:
                    continue
                rnd = row.get("round")
                action_type = row.get("action_type")
                if not isinstance(rnd, int) or not lo < rnd <= hi:
                    continue
                if action_type not in CONTENT_ACTIONS:
                    continue
                args = row.get("action_args") or {}
                text = " ".join(str(args.get("content") or args.get("quote_content") or "").split())
                if not text:
                    continue
                rows.append((rnd, f"R{rnd:02d} {tag} [{row.get('agent_name', '')}] {action_type}: {text}"))
    rows.sort(key=lambda r: r[0])
    return [line for _, line in rows]


def _schema(table: List[Dict[str, Any]], statuses: List[str]) -> Dict[str, Any]:
    return {
        "name": "referee_changes",
        "strict": True,
        "schema": {
            "type": "object",
            "properties": {
                "changes": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "name": {"type": "string", "enum": [r["name"] for r in table]},
                            "status": {"type": "string", "enum": list(statuses)},
                            "location": {"type": "string"},
                            "evidence": {"type": "string"},
                        },
                        "required": ["name", "status", "location", "evidence"],
                        "additionalProperties": False,
                    },
                }
            },
            "required": ["changes"],
            "additionalProperties": False,
        },
    }


def settle(
    table: List[Dict[str, Any]],
    lines: List[str],
    statuses: List[str],
    call: Callable[[List[Dict[str, str]], Dict[str, Any]], Tuple[Dict[str, Any], Any]],
) -> Tuple[List[Dict[str, str]], Dict[str, Any]]:
    if not lines:
        return [], {}
    current = {r["name"]: r for r in table}
    rows = "\n".join(
        f"- {r['name']}（別名：{'、'.join(r.get('aliases') or []) or '無'}）"
        f"狀態：{r['status']}，位置：{r.get('location') or '未知'}"
        for r in table
    )
    user = (
        f"可用狀態：{'、'.join(statuses)}\n\n目前狀態表：\n{rows}\n\n"
        "這段期間的行動：\n" + "\n".join(lines)
    )
    messages = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user}]
    data, usage = call(messages, _schema(table, statuses))

    latest: Dict[str, Dict[str, str]] = {}
    for c in data.get("changes", []):
        name, status = c.get("name"), c.get("status")
        if name not in current or status not in statuses:
            continue
        row = current[name]
        location = c.get("location") or row.get("location", "")
        if status == row["status"] and location == row.get("location", ""):
            continue
        latest[name] = {
            "name": name,
            "status": status,
            "location": location,
            "evidence": c.get("evidence", ""),
        }
    return list(latest.values()), usage or {}


def apply(table: List[Dict[str, Any]], changes: List[Dict[str, str]]) -> List[Dict[str, Any]]:
    by_name = {c["name"]: c for c in changes}
    out = []
    for row in table:
        c = by_name.get(row["name"])
        out.append({**row, "status": c["status"], "location": c["location"]} if c else dict(row))
    return out


def narration(change: Dict[str, str]) -> str:
    name = change["name"]
    if change["status"] == "dead":
        return f"【旁白】{name}已死亡。"
    if change.get("location"):
        return f"【旁白】{name}現在在{change['location']}。"
    return f"【旁白】{name}的狀態為{change['status']}。"


def openrouter_call(model: str, attempts: int = 3):
    import openai

    def call(messages, json_schema):
        client = openai.OpenAI(
            base_url=os.environ.get("LLM_BOOST_BASE_URL"),
            api_key=os.environ.get("LLM_BOOST_API_KEY"),
        )
        for attempt in range(attempts):
            try:
                resp = client.chat.completions.create(
                    model=model,
                    messages=messages,
                    response_format={"type": "json_schema", "json_schema": json_schema},
                )
                usage = resp.usage.model_dump() if resp.usage else {}
                return json.loads(resp.choices[0].message.content), usage
            except (openai.APITimeoutError, openai.APIConnectionError):
                retryable = True
            except openai.APIStatusError as e:
                retryable = e.status_code >= 500
                if not retryable:
                    raise
            if attempt == attempts - 1:
                raise
            time.sleep(2 ** attempt)

    return call


@dataclass
class Settlement:
    narrations: List[Tuple[str, str]] = field(default_factory=list)
    dead_names: Set[str] = field(default_factory=set)


@dataclass
class _Round:
    fut: asyncio.Future
    arrived: int = 0
    started: bool = False


class Referee:
    def __init__(
        self,
        config: Dict[str, Any],
        sim_dir: str,
        platforms: int,
        call: Optional[Callable] = None,
        timeout: float = BARRIER_TIMEOUT,
    ):
        self.every = int(config["every"])
        self.statuses = config.get("statuses") or ["alive", "dead", "unknown"]
        self.table: List[Dict[str, Any]] = [dict(r) for r in config["table"]]
        self.sim_dir = sim_dir
        self.platforms = platforms
        self.call = call or openrouter_call(config["model"])
        self.timeout = timeout
        self.checkpoints: List[Dict[str, Any]] = []
        self._last_round = -1  # round 0 holds the initial posts
        self._rounds: Dict[int, _Round] = {}

    def agent_ids(self, name: str, agent_names: Dict[int, str]) -> List[int]:
        row = next((r for r in self.table if r["name"] == name), None)
        if row is None:
            return []
        wanted = {n.casefold() for n in [row["name"], *(row.get("aliases") or [])]}
        return sorted(i for i, n in agent_names.items() if str(n).casefold() in wanted)

    def _due(self, round_num: int, total_rounds: Optional[int]) -> bool:
        return round_num % self.every == 0 or round_num == total_rounds

    async def checkpoint(self, round_num: int, total_rounds: Optional[int] = None) -> Optional[Settlement]:
        if not self._due(round_num, total_rounds):
            return None
        entry = self._rounds.get(round_num)
        if entry is None:
            entry = self._rounds[round_num] = _Round(asyncio.get_running_loop().create_future())
        entry.arrived += 1
        if entry.arrived >= self.platforms:
            self._start(round_num, entry)
        try:
            return await asyncio.wait_for(asyncio.shield(entry.fut), self.timeout)
        except asyncio.TimeoutError:
            logger.warning("referee barrier timed out at round %s, settling alone", round_num)
            self._start(round_num, entry)
            return await entry.fut

    def _start(self, round_num: int, entry: _Round) -> None:
        if entry.started:
            return
        entry.started = True

        async def run():
            entry.fut.set_result(await asyncio.to_thread(self._settle, round_num))

        asyncio.get_running_loop().create_task(run())

    def _settle(self, round_num: int) -> Settlement:
        lo, self._last_round = self._last_round, round_num
        record: Dict[str, Any] = {"round": round_num, "changes": [], "narrations": [], "usage": {}}
        try:
            changes, usage = settle(
                self.table, window_lines(self.sim_dir, lo, round_num), self.statuses, self.call
            )
            record["usage"] = usage
        except Exception as e:
            logger.error("referee settle failed at round %s: %s", round_num, e)
            record["error"] = str(e)
            changes = []
        self.table = apply(self.table, changes)
        narrations = [(c["name"], narration(c)) for c in changes]
        record["changes"] = changes
        record["narrations"] = [text for _, text in narrations]
        self.checkpoints.append(record)
        self._write_state()
        return Settlement(narrations, {c["name"] for c in changes if c["status"] == "dead"})

    def _write_state(self) -> None:
        path = os.path.join(self.sim_dir, STATE_FILE)
        tmp = path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump({"table": self.table, "checkpoints": self.checkpoints}, f, ensure_ascii=False, indent=2)
        os.replace(tmp, path)
