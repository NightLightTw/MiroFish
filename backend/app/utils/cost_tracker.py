"""
Cost and time tracking for LLM calls.

Every call is appended as one JSONL line (CostEvent); every phase run adds one
PhaseSpan line. Backend records go to ``<project dir>/cost_log.jsonl``; the
simulation subprocess writes ``cost_log.jsonl`` in its own simulation dir.
Recording never raises: a recorder failure must not break or slow a phase.
"""

from __future__ import annotations

import json
import logging
import re
import threading
import time
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import asdict, dataclass
from datetime import datetime
from enum import Enum
from typing import Any, Dict, Iterable, Iterator, List, Optional, Tuple

logger = logging.getLogger(__name__)

COST_LOG_NAME = "cost_log.jsonl"
# usage.billing value the ChatGPT plan shim sends: the call drew on plan allowance, not dollars.
PLAN_BILLING = "chatgpt_plan"
# Record kind for a ChatGPT plan usage snapshot (chatgpt_plan/usage.py). Not a call: aggregate() skips it.
PLAN_USAGE_KIND = "plan_usage"
PROJECT_ID_RE = re.compile(r"^proj_[0-9a-f]{12}$")


class Phase(str, Enum):
    ONTOLOGY = "ontology"
    GRAPH_BUILD = "graph_build"
    PREPARE = "prepare"
    SIMULATION = "simulation"
    REPORT = "report"
    REPORT_CHAT = "report_chat"


# USD per token as (prompt, completion). Keys are normalized model ids, see _price_key.
PRICES: Dict[str, Tuple[float, float]] = {
    "claude-sonnet-5-5": (0.000002, 0.00001),
    "claude-haiku-5-5": (0.0000001, 0.0000005),
}


def _price_key(model: str) -> str:
    """'anthropic/claude-sonnet-5.5' and 'claude-sonnet-5-5' share one key."""
    return model.strip().lower().rsplit("/", 1)[-1].replace(".", "-")


def resolve_cost(
    model: str,
    prompt_tokens: int,
    completion_tokens: int,
    provider_cost: Optional[float] = None,
) -> Tuple[Optional[float], str]:
    """Return (cost_usd, source). Provider-reported cost wins over the price table."""
    if provider_cost is not None:
        return float(provider_cost), "provider"
    price = PRICES.get(_price_key(model or ""))
    if price is None:
        return None, "unknown"
    return prompt_tokens * price[0] + completion_tokens * price[1], "price_table"


@dataclass(frozen=True)
class CostContext:
    phase: Phase
    project_id: Optional[str] = None
    simulation_id: Optional[str] = None
    report_id: Optional[str] = None
    log_path: Optional[str] = None  # explicit file, used by the simulation subprocess


_PHASE_VALUES = {p.value for p in Phase}
_current: ContextVar[Optional[CostContext]] = ContextVar("cost_context", default=None)
_write_lock = threading.Lock()


def _log_path(ctx: CostContext) -> Optional[str]:
    if ctx.log_path:
        return ctx.log_path
    if ctx.project_id and PROJECT_ID_RE.match(ctx.project_id):
        import os
        from ..models.project import ProjectManager

        return os.path.join(ProjectManager._get_project_dir(ctx.project_id), COST_LOG_NAME)
    return None


def _append(path: Optional[str], record: Dict[str, Any]) -> None:
    if not path:
        return
    try:
        import os

        line = json.dumps(record, ensure_ascii=False) + "\n"
        with _write_lock:
            os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
            with open(path, "a", encoding="utf-8") as f:
                f.write(line)
    except Exception as e:
        logger.warning("cost log write failed: %s", e)


def _ids(ctx: CostContext) -> Dict[str, Any]:
    return {
        "phase": ctx.phase.value,
        "project_id": ctx.project_id,
        "simulation_id": ctx.simulation_id,
        "report_id": ctx.report_id,
    }


def record_span(
    ctx: CostContext, started_at: str, ended_at: str, status: str
) -> None:
    try:
        _append(
            _log_path(ctx),
            {"kind": "phase", **_ids(ctx), "started_at": started_at, "ended_at": ended_at, "status": status},
        )
    except Exception as e:
        logger.warning("cost span record failed: %s", e)


def record_plan_usage(ctx: CostContext, stage: str, snapshot: Dict[str, Any]) -> None:
    """Append one plan usage snapshot; ``stage`` is start, during or end."""
    _append(
        _log_path(ctx),
        {"kind": PLAN_USAGE_KIND, "ts": datetime.now().isoformat(), **_ids(ctx), "stage": stage, **snapshot},
    )


@contextmanager
def cost_context(
    phase: Phase,
    project_id: Optional[str] = None,
    simulation_id: Optional[str] = None,
    report_id: Optional[str] = None,
) -> Iterator[CostContext]:
    """Tag LLM calls made inside with the phase and ids, and record the phase's duration."""
    ctx = CostContext(Phase(phase), project_id, simulation_id, report_id)
    token = _current.set(ctx)
    started = datetime.now().isoformat()
    status = "failed"
    try:
        yield ctx
        status = "ok"
    finally:
        _current.reset(token)
        record_span(ctx, started, datetime.now().isoformat(), status)


def _field(obj: Any, name: str) -> Any:
    if obj is None:
        return None
    if isinstance(obj, dict):
        return obj.get(name)
    return getattr(obj, name, None)


def record_usage(
    model: str,
    usage: Any,
    duration_s: float,
    ctx: Optional[CostContext] = None,
) -> None:
    """Append a CostEvent for one response's usage. Silent no-op without a context."""
    try:
        ctx = ctx or _current.get()
        if ctx is None:
            return
        prompt = int(_field(usage, "prompt_tokens") or 0)
        completion = int(_field(usage, "completion_tokens") or 0)
        if usage is None:  # provider sent no usage: tokens unknown, never a made-up zero cost
            cost, source = None, "unknown"
        elif _field(usage, "billing") == PLAN_BILLING:
            cost, source = 0.0, PLAN_BILLING
        else:
            cost, source = resolve_cost(model, prompt, completion, _field(usage, "cost"))
        _append(
            _log_path(ctx),
            {
                "ts": datetime.now().isoformat(),
                **_ids(ctx),
                "model": model,
                "prompt_tokens": prompt,
                "completion_tokens": completion,
                "cost_usd": cost,
                "cost_source": source,
                "duration_s": round(duration_s, 3),
            },
        )
    except Exception as e:
        logger.warning("cost record failed: %s", e)


# ---------- simulation subprocess: capture the OpenAI SDK's calls ----------

_installed = False


def install_sdk_cost_capture(ctx: CostContext) -> None:
    """Wrap the OpenAI SDK's chat.completions.create (sync and async) to record usage.

    Call before camel builds its models. For openrouter.ai base URLs the request
    also asks the provider to report cost. Streaming responses are not recorded
    (shortcut: camel/oasis does not stream today; revisit if that changes).
    """
    global _installed
    if _installed:
        return
    from openai.resources.chat.completions import AsyncCompletions, Completions

    def prepare(self: Any, kwargs: Dict[str, Any]) -> None:
        if "openrouter.ai" in str(getattr(self._client, "base_url", "")):
            extra = dict(kwargs.get("extra_body") or {})
            extra.setdefault("usage", {"include": True})
            kwargs["extra_body"] = extra

    def record(kwargs: Dict[str, Any], response: Any, start: float) -> None:
        if kwargs.get("stream"):
            return
        model = kwargs.get("model") or _field(response, "model") or ""
        record_usage(model, _field(response, "usage"), time.monotonic() - start, ctx)

    sync_create = Completions.create
    async_create = AsyncCompletions.create

    def create(self, *args, **kwargs):
        prepare(self, kwargs)
        start = time.monotonic()
        response = sync_create(self, *args, **kwargs)
        record(kwargs, response, start)
        return response

    async def acreate(self, *args, **kwargs):
        prepare(self, kwargs)
        start = time.monotonic()
        response = await async_create(self, *args, **kwargs)
        record(kwargs, response, start)
        return response

    Completions.create = create
    AsyncCompletions.create = acreate
    _installed = True


def install_for_simulation(simulation_dir: str) -> None:
    """Entry point for the simulation scripts; the dir name is the simulation id."""
    import os

    sim_dir = os.path.abspath(simulation_dir)
    ctx = CostContext(
        Phase.SIMULATION,
        simulation_id=os.path.basename(sim_dir),
        log_path=os.path.join(sim_dir, COST_LOG_NAME),
    )
    try:
        install_sdk_cost_capture(ctx)
    except Exception as e:  # cost capture must never stop a simulation from starting
        logger.warning("cost capture not installed: %s", e)


# ---------- aggregation ----------


def read_records(path: str) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    try:
        with open(path, encoding="utf-8") as f:
            for line in f:
                try:
                    out.append(json.loads(line))
                except ValueError:
                    continue  # a torn or partial line must not hide the rest
    except OSError:
        pass
    return out


def _seconds(span: Dict[str, Any]) -> float:
    try:
        return max(
            0.0,
            (datetime.fromisoformat(span["ended_at"]) - datetime.fromisoformat(span["started_at"])).total_seconds(),
        )
    except (KeyError, ValueError, TypeError):
        return 0.0


def _blank(phase: str, simulation_id: Optional[str]) -> Dict[str, Any]:
    return {
        "phase": phase,
        "simulation_id": simulation_id,
        "calls": 0,
        "plan_calls": 0,
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "cost_usd": 0.0,
        "cost_complete": True,
        "duration_s": 0.0,
    }


def aggregate(records: Iterable[Dict[str, Any]]) -> Dict[str, Any]:
    """Per (phase, simulation) rows plus totals. A row is incomplete if any call lacks a cost.

    ``plan_calls`` counts calls paid by ChatGPT plan allowance, which add tokens but no dollars.
    """
    rows: Dict[Tuple[str, Optional[str]], Dict[str, Any]] = {}
    seen_spans = set()
    for rec in records:
        phase = rec.get("phase")
        if phase not in _PHASE_VALUES or rec.get("kind") == PLAN_USAGE_KIND:
            continue
        row = rows.setdefault((phase, rec.get("simulation_id")), _blank(phase, rec.get("simulation_id")))
        if rec.get("kind") == "phase":
            key = (phase, rec.get("simulation_id"), rec.get("report_id"), rec.get("started_at"))
            if key not in seen_spans:
                seen_spans.add(key)
                row["duration_s"] += _seconds(rec)
            continue
        row["calls"] += 1
        row["plan_calls"] += rec.get("cost_source") == PLAN_BILLING
        row["prompt_tokens"] += rec.get("prompt_tokens") or 0
        row["completion_tokens"] += rec.get("completion_tokens") or 0
        if rec.get("cost_usd") is None:
            row["cost_complete"] = False
        else:
            row["cost_usd"] += rec["cost_usd"]

    order = {p.value: i for i, p in enumerate(Phase)}
    ordered = sorted(rows.values(), key=lambda r: (r["simulation_id"] or "", order[r["phase"]]))
    total = _blank("total", None)
    for r in ordered:
        r["duration_s"] = round(r["duration_s"], 3)
        total["calls"] += r["calls"]
        total["plan_calls"] += r["plan_calls"]
        total["prompt_tokens"] += r["prompt_tokens"]
        total["completion_tokens"] += r["completion_tokens"]
        total["cost_usd"] += r["cost_usd"]
        total["duration_s"] += r["duration_s"]
        total["cost_complete"] = total["cost_complete"] and r["cost_complete"]
    del total["phase"], total["simulation_id"]
    return {"phases": ordered, "totals": total}
