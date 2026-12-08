"""How much of the ChatGPT plan is used, read through the installed Codex CLI.

The Sign in with ChatGPT route reports no usage, but plan calls draw on the same
5-hour and weekly windows Codex shows. ``codex app-server`` answers
``account/rateLimits/read`` with Codex's own login, so no credential is handled
here. The numbers are only meaningful when Codex and ``chatgpt_plan login`` use
the same ChatGPT account; ``same_account`` reports that by comparing emails.
The per-app weekly cap set in ChatGPT settings is not readable anywhere.

A snapshot::

    {five_hour_pct, five_hour_resets_at, weekly_pct, weekly_resets_at,
     plan_type, limit_reached, read_at}

Percentages are 0-100, reset times are Unix seconds, ``read_at`` is ISO local time.
"""

from __future__ import annotations

import json
import logging
import os
import queue
import shutil
import subprocess
import threading
import time
from datetime import datetime
from typing import Any, Callable, Dict, Iterable, List, Optional, Tuple
from urllib.parse import urlparse

from ..utils.cost_tracker import COST_LOG_NAME, PLAN_USAGE_KIND, CostContext, Phase, record_plan_usage
from ..utils.model_mix import CONFIG_KEY, providers
from .auth import PlanAuth

logger = logging.getLogger(__name__)

Snapshot = Dict[str, Any]

READ_TIMEOUT_S = 20.0
CACHE_S = 60.0
SAMPLE_INTERVAL_S = 300.0
WARN_AT = (80, 95)
INSTALL_HINT = "Codex CLI not found; install it and run `codex login` with the same ChatGPT account"

_cache_lock = threading.Lock()
_cached: Optional[Tuple[float, Optional[Snapshot], Optional[str], Optional[bool]]] = None


def _ask_codex(exe: str, timeout: float) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """One app-server session: (rate limit result, account result). Raises on any failure."""
    process = subprocess.Popen(
        [exe, "app-server"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        text=True,
        encoding="utf-8",
    )
    lines: "queue.Queue[Optional[str]]" = queue.Queue()

    def pump() -> None:
        try:
            for line in process.stdout:
                lines.put(line)
        finally:
            lines.put(None)

    threading.Thread(target=pump, daemon=True).start()
    deadline = time.monotonic() + timeout

    def send(message: Dict[str, Any]) -> None:
        process.stdin.write(json.dumps(message) + "\n")
        process.stdin.flush()

    def reply(request_id: int) -> Dict[str, Any]:
        while True:
            try:
                line = lines.get(timeout=max(0.0, deadline - time.monotonic()))
            except queue.Empty:
                raise TimeoutError("Codex did not answer in time") from None
            if line is None:
                raise RuntimeError("Codex app-server exited before answering")
            try:
                message = json.loads(line)
            except ValueError:
                continue
            if isinstance(message, dict) and message.get("id") == request_id:  # notifications carry no id
                if "result" not in message:
                    raise RuntimeError(str((message.get("error") or {}).get("message") or "Codex returned an error"))
                return message["result"] or {}

    try:
        send({"id": 1, "method": "initialize", "params": {"clientInfo": {"name": "mirofish", "version": "1"}}})
        reply(1)
        send({"method": "initialized"})
        send({"id": 2, "method": "account/rateLimits/read", "params": None})
        limits = reply(2)
        send({"id": 3, "method": "account/read", "params": {"refreshToken": False}})
        try:
            account = reply(3)
        except RuntimeError:
            account = {}
        return limits, account
    finally:
        try:
            process.stdin.close()  # EOF lets app-server exit on its own
            process.wait(timeout=3)
        except Exception:
            process.kill()
            try:
                process.wait(timeout=3)
            except Exception:
                pass


def _snapshot(limits: Dict[str, Any]) -> Snapshot:
    rate = limits.get("rateLimits") or {}
    primary = rate.get("primary") or {}
    secondary = rate.get("secondary") or {}
    return {
        "five_hour_pct": primary.get("usedPercent"),
        "five_hour_resets_at": primary.get("resetsAt"),
        "weekly_pct": secondary.get("usedPercent"),
        "weekly_resets_at": secondary.get("resetsAt"),
        "plan_type": rate.get("planType") or limits.get("planType"),
        "limit_reached": bool(rate.get("rateLimitReachedType") or limits.get("rateLimitReachedType")),
        "read_at": datetime.now().isoformat(timespec="seconds"),
    }


def _same_account(account: Dict[str, Any]) -> Optional[bool]:
    """Whether Codex and the plan sign-in share an email; None when either is unknown."""
    codex_email = ((account.get("account") or {}).get("email") or "").strip().lower()
    plan_email = (PlanAuth().load().get("email") or "").strip().lower()
    if not codex_email or not plan_email:
        return None
    return codex_email == plan_email


def _find_codex() -> Optional[str]:
    """Codex on PATH, else npm's global folder, which a backend started from some shells does not inherit."""
    exe = shutil.which("codex")
    if exe:
        return exe
    npm_dir = os.path.join(os.environ.get("APPDATA") or "", "npm")
    for name in ("codex.cmd", "codex.exe"):
        path = os.path.join(npm_dir, name)
        if os.path.isfile(path):
            return path
    return None


def read_usage(max_age: float = CACHE_S) -> Tuple[Optional[Snapshot], Optional[str], Optional[bool]]:
    """(snapshot, reason, same_account). The snapshot is None, with a reason, when Codex cannot say.

    Results younger than ``max_age`` seconds are reused, so polling does not spawn a process each time.
    """
    global _cached
    with _cache_lock:
        if _cached and time.monotonic() - _cached[0] < max_age:
            return _cached[1:]
        exe = _find_codex()
        if not exe:
            result: Tuple[Optional[Snapshot], Optional[str], Optional[bool]] = (None, INSTALL_HINT, None)
        else:
            try:
                limits, account = _ask_codex(exe, READ_TIMEOUT_S)
                snapshot = _snapshot(limits)
                if snapshot["five_hour_pct"] is None and snapshot["weekly_pct"] is None:
                    result = (None, "Codex reported no plan usage windows; run `codex login` with ChatGPT", None)
                else:
                    result = (snapshot, None, _same_account(account))
            except Exception as e:
                result = (None, f"Codex could not report plan usage: {e}", None)
        _cached = (time.monotonic(), *result)
        return result


# ---------- run tracking ----------


def _endpoint(url: str) -> Tuple[Optional[str], Optional[int]]:
    parsed = urlparse(url)
    host = "127.0.0.1" if parsed.hostname == "localhost" else parsed.hostname
    return host, parsed.port


def uses_plan(config: Dict[str, Any]) -> bool:
    """Whether a run with this simulation config sends any agent's calls to the ChatGPT plan shim."""
    assignments = ((config.get(CONFIG_KEY) or {}).get("assignments") or {}).values()
    if any(a.get("provider") == "chatgpt_plan" for a in assignments):
        return True
    shim = _endpoint(providers()["chatgpt_plan"].base_url)
    return any(
        _endpoint(os.environ.get(name, "")) == shim for name in ("LLM_BASE_URL", "LLM_BOOST_BASE_URL")
    )


class UsageTracker:
    """Samples plan usage into one run's cost log: at start, every few minutes, and when the rounds finish."""

    def __init__(self, simulation_dir: str, warn: Callable[[str], None], interval_s: float = SAMPLE_INTERVAL_S):
        self._ctx = CostContext(
            Phase.SIMULATION,
            simulation_id=os.path.basename(simulation_dir),
            log_path=os.path.join(simulation_dir, COST_LOG_NAME),
        )
        self._warn = warn
        self._interval_s = interval_s
        self._last = time.monotonic()
        self._warned: set = set()

    def record(self, stage: str) -> None:
        """Never raises: usage tracking must not disturb a run."""
        try:
            self._last = time.monotonic()
            snapshot, reason, _ = read_usage(max_age=0)
            if snapshot is None:
                if stage == "start":
                    self._warn(f"[plan usage] not tracked: {reason}")
                return
            record_plan_usage(self._ctx, stage, snapshot)
            used = snapshot["five_hour_pct"] or 0
            for threshold in WARN_AT:
                if used >= threshold and threshold not in self._warned:
                    self._warned.add(threshold)
                    self._warn(
                        f"[plan usage] WARNING: 5-hour ChatGPT plan usage is at {used}% "
                        f"(crossed {threshold}%), weekly at {snapshot['weekly_pct']}%"
                    )
        except Exception as e:
            logger.warning("plan usage sample failed: %s", e)

    def tick(self) -> None:
        if time.monotonic() - self._last >= self._interval_s:
            self.record("during")


def _used(samples: List[Snapshot], pct: str, resets_at: str) -> Optional[int]:
    """Percentage points consumed across the samples, following the window through a reset."""
    samples = [s for s in samples if s.get(pct) is not None]
    if not samples:
        return None
    total = 0
    for before, after in zip(samples, samples[1:]):
        rolled = after[pct] < before[pct] or (after.get(resets_at) or 0) - (before.get(resets_at) or 0) > 600
        total += after[pct] if rolled else after[pct] - before[pct]
    return total


def run_usage(records: Iterable[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Per simulation, the latest run's first and last snapshot and what was used between them.

    The windows are plan-wide, so the deltas include anything else the account did meanwhile.
    """
    runs: Dict[str, List[Snapshot]] = {}
    for rec in records:
        if rec.get("kind") != PLAN_USAGE_KIND:
            continue
        samples = runs.setdefault(rec.get("simulation_id") or "", [])
        if rec.get("stage") == "start":
            samples.clear()
        samples.append(rec)
    return [
        {
            "simulation_id": simulation_id,
            "start": samples[0],
            "latest": samples[-1],
            "five_hour_delta": _used(samples, "five_hour_pct", "five_hour_resets_at"),
            "weekly_delta": _used(samples, "weekly_pct", "weekly_resets_at"),
        }
        for simulation_id, samples in runs.items()
    ]
