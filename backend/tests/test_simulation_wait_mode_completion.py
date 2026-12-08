"""The simulation script stays alive after ``simulation_end`` to serve
interviews. Finished rounds must still publish a terminal status, without
waiting for that process to exit."""

import pytest

from app.services import simulation_runner as runner_module
from app.services.simulation_runner import (
    RunnerStatus,
    SimulationRunState,
    SimulationRunner,
)


class _IdleInterviewProcess:
    """A simulation process idling in wait-for-commands mode."""

    pid = 4242

    def __init__(self):
        self.exit_code = None

    def poll(self):
        return self.exit_code

    @property
    def returncode(self):
        return self.exit_code


def _write_simulation_end(tmp_path, simulation_id, platforms):
    for platform in platforms:
        platform_dir = tmp_path / simulation_id / platform
        platform_dir.mkdir(parents=True)
        (platform_dir / "actions.jsonl").write_text(
            '{"event_type":"simulation_end","total_rounds":3,"total_actions":7}\n',
            encoding="utf-8",
        )


def _patch_state_io(monkeypatch, tmp_path, state, synced):
    monkeypatch.setattr(SimulationRunner, "RUN_STATE_DIR", str(tmp_path))
    monkeypatch.setattr(
        SimulationRunner,
        "get_run_state",
        classmethod(lambda _cls, _simulation_id: state),
    )
    monkeypatch.setattr(
        SimulationRunner,
        "_save_run_state",
        classmethod(lambda _cls, _state: None),
    )
    monkeypatch.setattr(
        SimulationRunner,
        "_sync_simulation_status",
        classmethod(lambda _cls, _sim_id, status, *_args: synced.append(status)),
    )


def _run_monitor_until_completed(
    monkeypatch, simulation_id, process, state, log_offsets=(0, 0)
):
    """Drive the monitor loop, then close the interview environment.

    The process exits on the first tick after a terminal status, or after a
    few idle ticks otherwise, as a user closing the environment would.
    """
    ticks = []

    def fake_sleep(_seconds):
        ticks.append(state.runner_status)
        terminal = state.runner_status in {
            RunnerStatus.COMPLETED,
            RunnerStatus.FAILED,
        }
        if terminal or len(ticks) >= 3:
            process.exit_code = 0

    monkeypatch.setattr(runner_module.time, "sleep", fake_sleep)
    SimulationRunner._processes[simulation_id] = process
    try:
        SimulationRunner._monitor_simulation(simulation_id, log_offsets=log_offsets)
    finally:
        SimulationRunner._processes.pop(simulation_id, None)
        SimulationRunner._graph_memory_enabled.pop(simulation_id, None)
        SimulationRunner._manual_stop_requests.discard(simulation_id)


def test_should_complete_while_process_still_serves_interviews(
    monkeypatch, tmp_path
):
    simulation_id = "sim-wait-mode"
    _write_simulation_end(tmp_path, simulation_id, ["twitter", "reddit"])
    state = SimulationRunState(
        simulation_id=simulation_id,
        runner_status=RunnerStatus.RUNNING,
        twitter_running=True,
        reddit_running=True,
    )
    synced = []
    _patch_state_io(monkeypatch, tmp_path, state, synced)
    process = _IdleInterviewProcess()

    statuses_while_alive = []
    original = SimulationRunner._publish_terminal_status.__func__

    def recording_publish(cls, *args, **kwargs):
        original(cls, *args, **kwargs)
        statuses_while_alive.append((state.runner_status, process.poll()))

    monkeypatch.setattr(
        SimulationRunner, "_publish_terminal_status", classmethod(recording_publish)
    )

    _run_monitor_until_completed(monkeypatch, simulation_id, process, state)

    # COMPLETED was published while the process was still alive (poll None),
    # and the later clean exit did not rewrite it.
    assert statuses_while_alive == [(RunnerStatus.COMPLETED, None)]
    assert state.runner_status == RunnerStatus.COMPLETED
    assert state.completed_at is not None
    assert synced == [RunnerStatus.COMPLETED]


def test_should_drain_graph_ingestion_before_completing(monkeypatch, tmp_path):
    simulation_id = "sim-wait-mode-zep"
    _write_simulation_end(tmp_path, simulation_id, ["twitter"])
    state = SimulationRunState(
        simulation_id=simulation_id,
        runner_status=RunnerStatus.RUNNING,
        twitter_running=True,
    )
    synced = []
    _patch_state_io(monkeypatch, tmp_path, state, synced)
    drained = []
    monkeypatch.setattr(
        runner_module.ZepGraphMemoryManager,
        "get_updater",
        classmethod(lambda _cls, _simulation_id: None),
    )
    process = _IdleInterviewProcess()
    monkeypatch.setattr(
        runner_module.ZepGraphMemoryManager,
        "stop_updater",
        classmethod(lambda _cls, sim_id: drained.append((sim_id, process.poll()))),
    )
    SimulationRunner._graph_memory_enabled[simulation_id] = True

    _run_monitor_until_completed(monkeypatch, simulation_id, process, state)

    assert drained == [(simulation_id, None)]
    assert synced == [RunnerStatus.STOPPING, RunnerStatus.COMPLETED]
    assert state.runner_status == RunnerStatus.COMPLETED


def test_should_fail_when_graph_drain_fails_after_rounds(monkeypatch, tmp_path):
    simulation_id = "sim-wait-mode-drain-fail"
    _write_simulation_end(tmp_path, simulation_id, ["reddit"])
    state = SimulationRunState(
        simulation_id=simulation_id,
        runner_status=RunnerStatus.RUNNING,
        reddit_running=True,
    )
    synced = []
    _patch_state_io(monkeypatch, tmp_path, state, synced)
    process = _IdleInterviewProcess()
    drained_while = []

    def failing_drain(_cls, _sim_id):
        drained_while.append(process.poll())
        raise RuntimeError("drain broke")

    monkeypatch.setattr(
        runner_module.ZepGraphMemoryManager,
        "get_updater",
        classmethod(lambda _cls, _simulation_id: None),
    )
    monkeypatch.setattr(
        runner_module.ZepGraphMemoryManager,
        "stop_updater",
        classmethod(failing_drain),
    )
    SimulationRunner._graph_memory_enabled[simulation_id] = True

    _run_monitor_until_completed(monkeypatch, simulation_id, process, state)

    # The drain ran once, while the interview process was still alive.
    assert drained_while == [None]
    assert state.runner_status == RunnerStatus.FAILED
    assert "drain broke" in state.error


def test_should_not_complete_until_every_enabled_platform_ends(
    monkeypatch, tmp_path
):
    simulation_id = "sim-wait-mode-partial"
    _write_simulation_end(tmp_path, simulation_id, ["twitter"])
    reddit_dir = tmp_path / simulation_id / "reddit"
    reddit_dir.mkdir(parents=True)
    (reddit_dir / "actions.jsonl").write_text(
        '{"event_type":"round_end","round":1}\n', encoding="utf-8"
    )
    state = SimulationRunState(
        simulation_id=simulation_id,
        runner_status=RunnerStatus.RUNNING,
        twitter_running=True,
        reddit_running=True,
    )
    synced = []
    _patch_state_io(monkeypatch, tmp_path, state, synced)
    state.twitter_completed = True

    returned = SimulationRunner._complete_if_rounds_finished(simulation_id, state)

    assert returned.runner_status == RunnerStatus.RUNNING
    assert synced == []


def test_should_not_complete_when_manual_stop_is_pending(monkeypatch, tmp_path):
    simulation_id = "sim-wait-mode-stopping"
    _write_simulation_end(tmp_path, simulation_id, ["twitter"])
    state = SimulationRunState(
        simulation_id=simulation_id,
        runner_status=RunnerStatus.RUNNING,
        twitter_completed=True,
    )
    synced = []
    _patch_state_io(monkeypatch, tmp_path, state, synced)
    SimulationRunner._manual_stop_requests.add(simulation_id)
    try:
        SimulationRunner._complete_if_rounds_finished(simulation_id, state)
    finally:
        SimulationRunner._manual_stop_requests.discard(simulation_id)

    assert state.runner_status == RunnerStatus.RUNNING
    assert synced == []


def _patch_restart_state(monkeypatch, status):
    state = SimulationRunState(
        simulation_id="sim-restart",
        runner_status=status,
        process_pid=_IdleInterviewProcess.pid,
    )
    monkeypatch.setattr(
        SimulationRunner,
        "get_run_state",
        classmethod(lambda _cls, _simulation_id: state),
    )
    return state


def test_should_close_interview_process_of_finished_run_before_restart(
    monkeypatch,
):
    _patch_restart_state(monkeypatch, RunnerStatus.COMPLETED)
    process = _IdleInterviewProcess()
    events = []

    class Monitor:
        alive = True

        def join(self, timeout):
            events.append(("join", process.poll()))
            self.alive = False

        def is_alive(self):
            return self.alive

    def terminate(_cls, proc, _simulation_id, **_kwargs):
        events.append("terminate")
        proc.exit_code = 0

    monkeypatch.setattr(SimulationRunner, "_terminate_process", classmethod(terminate))
    SimulationRunner._processes["sim-restart"] = process
    SimulationRunner._monitor_threads["sim-restart"] = Monitor()
    try:
        SimulationRunner._close_finished_interview_process("sim-restart")
    finally:
        SimulationRunner._processes.pop("sim-restart", None)
        SimulationRunner._monitor_threads.pop("sim-restart", None)

    # The old process is gone before its monitor is awaited.
    assert events == ["terminate", ("join", 0)]


def test_should_refuse_restart_while_old_monitor_is_still_alive(monkeypatch):
    _patch_restart_state(monkeypatch, RunnerStatus.COMPLETED)

    class StuckMonitor:
        def join(self, timeout):
            pass

        def is_alive(self):
            return True

    SimulationRunner._processes.pop("sim-restart", None)
    SimulationRunner._monitor_threads["sim-restart"] = StuckMonitor()
    try:
        with pytest.raises(ValueError, match="still shutting down"):
            SimulationRunner._close_finished_interview_process("sim-restart")
    finally:
        SimulationRunner._monitor_threads.pop("sim-restart", None)


def test_should_leave_active_runs_to_the_start_guard(monkeypatch):
    _patch_restart_state(monkeypatch, RunnerStatus.RUNNING)
    process = _IdleInterviewProcess()
    monkeypatch.setattr(
        SimulationRunner,
        "_terminate_process",
        classmethod(lambda *_args, **_kwargs: pytest.fail("terminated a live run")),
    )
    SimulationRunner._processes["sim-restart"] = process
    try:
        SimulationRunner._close_finished_interview_process("sim-restart")
    finally:
        SimulationRunner._processes.pop("sim-restart", None)

    assert process.poll() is None


def _completed_run(monkeypatch, tmp_path, simulation_id):
    _write_simulation_end(tmp_path, simulation_id, ["twitter"])
    state = SimulationRunState(
        simulation_id=simulation_id,
        runner_status=RunnerStatus.RUNNING,
        twitter_running=True,
    )
    _patch_state_io(monkeypatch, tmp_path, state, [])
    return state


def test_should_end_plan_usage_and_cost_span_when_rounds_finish(
    monkeypatch, tmp_path
):
    simulation_id = "sim-wait-mode-usage"
    state = _completed_run(monkeypatch, tmp_path, simulation_id)
    process = _IdleInterviewProcess()
    stages = []
    usage = type(
        "Usage",
        (),
        {
            "record": lambda _self, stage: stages.append((stage, process.poll())),
            "tick": lambda _self: stages.append(("during", process.poll())),
        },
    )()
    monkeypatch.setattr(
        SimulationRunner, "_plan_usage_tracker", classmethod(lambda _cls, _id: usage)
    )
    spans = []
    monkeypatch.setattr(
        SimulationRunner,
        "_record_cost_span",
        classmethod(lambda _cls, s: spans.append(s.runner_status)),
    )

    _run_monitor_until_completed(monkeypatch, simulation_id, process, state)

    # "end" is sampled once, while the process still serves interviews.
    assert stages == [("start", None), ("end", None)]
    assert spans == [RunnerStatus.COMPLETED]


def test_should_serve_interviews_after_completion_until_env_closes(
    monkeypatch, tmp_path
):
    simulation_id = "sim-wait-mode-interview"
    state = _completed_run(monkeypatch, tmp_path, simulation_id)
    (tmp_path / simulation_id / "env_status.json").write_text(
        '{"status": "alive"}', encoding="utf-8"
    )
    sent = []

    def answer(_self, interviews, platform=None, timeout=None):
        sent.append(interviews)
        return type(
            "Response",
            (),
            {
                "status": type("Status", (), {"value": "completed"})(),
                "result": {"results": {}},
                "timestamp": "now",
                "error": None,
            },
        )()

    monkeypatch.setattr(
        runner_module.SimulationIPCClient, "send_batch_interview", answer
    )
    process = _IdleInterviewProcess()
    interviews = [{"agent_id": 0, "prompt": "what happened?"}]
    during = []
    ticks = []

    def fake_sleep(_seconds):
        ticks.append(state.runner_status)
        if state.runner_status == RunnerStatus.COMPLETED:
            during.append(
                SimulationRunner.interview_agents_batch(simulation_id, interviews)
            )
        if during or len(ticks) >= 3:
            # The process dies without rewriting env_status.json, as a kill does.
            process.exit_code = 0

    monkeypatch.setattr(runner_module.time, "sleep", fake_sleep)
    SimulationRunner._processes[simulation_id] = process
    try:
        SimulationRunner._monitor_simulation(simulation_id)
    finally:
        SimulationRunner._processes.pop(simulation_id, None)

    assert [r["success"] for r in during] == [True]
    assert sent == [interviews]
    assert SimulationRunner.check_env_alive(simulation_id) is False
    with pytest.raises(ValueError, match="Interview"):
        SimulationRunner.interview_agents_batch(simulation_id, interviews)
    assert state.runner_status == RunnerStatus.COMPLETED


def test_close_env_kills_a_finished_process_that_does_not_answer(
    monkeypatch, tmp_path
):
    simulation_id = "sim-restart"
    monkeypatch.setattr(SimulationRunner, "RUN_STATE_DIR", str(tmp_path))
    (tmp_path / simulation_id).mkdir()
    (tmp_path / simulation_id / "env_status.json").write_text(
        '{"status": "alive"}', encoding="utf-8"
    )
    _patch_restart_state(monkeypatch, RunnerStatus.COMPLETED)

    def no_answer(_self, timeout=None):
        raise TimeoutError

    monkeypatch.setattr(runner_module.SimulationIPCClient, "send_close_env", no_answer)
    process = _IdleInterviewProcess()
    monkeypatch.setattr(
        SimulationRunner,
        "_terminate_process",
        classmethod(lambda _cls, proc, _id, **_kw: setattr(proc, "exit_code", 1)),
    )
    SimulationRunner._processes[simulation_id] = process
    try:
        result = SimulationRunner.close_simulation_env(simulation_id, timeout=0.1)
    finally:
        SimulationRunner._processes.pop(simulation_id, None)

    assert result["success"] is True
    assert process.poll() == 1


def test_stop_refuses_a_completed_run_and_leaves_its_env_alone(monkeypatch):
    state = _patch_restart_state(monkeypatch, RunnerStatus.COMPLETED)
    monkeypatch.setattr(
        runner_module.ZepGraphMemoryManager,
        "get_updater",
        classmethod(lambda _cls, _simulation_id: None),
    )
    process = _IdleInterviewProcess()
    SimulationRunner._processes["sim-restart"] = process
    try:
        with pytest.raises(ValueError):
            SimulationRunner.stop_simulation("sim-restart")
    finally:
        SimulationRunner._processes.pop("sim-restart", None)

    assert state.runner_status == RunnerStatus.COMPLETED
    assert process.poll() is None


def _json_result(result):
    if isinstance(result, tuple):
        return result[0].get_json(), result[1]
    return result.get_json(), result.status_code


def test_run_status_reports_a_completed_run_with_a_live_env(monkeypatch, tmp_path):
    from flask import Flask

    from app.api import simulation as simulation_api

    simulation_id = "sim-status"
    monkeypatch.setattr(SimulationRunner, "RUN_STATE_DIR", str(tmp_path))
    (tmp_path / simulation_id).mkdir()
    env_status = tmp_path / simulation_id / "env_status.json"
    env_status.write_text('{"status": "alive"}', encoding="utf-8")
    state = SimulationRunState(
        simulation_id=simulation_id, runner_status=RunnerStatus.COMPLETED
    )
    monkeypatch.setattr(
        SimulationRunner, "get_run_state", classmethod(lambda _cls, _id: state)
    )

    def run_status():
        with Flask(__name__).test_request_context():
            return _json_result(simulation_api.get_run_status(simulation_id))[0]["data"]

    data = run_status()
    assert (data["runner_status"], data["env_alive"]) == ("completed", True)

    env_status.write_text('{"status": "stopped"}', encoding="utf-8")
    assert run_status()["env_alive"] is False


def test_report_gate_accepts_a_completed_run_with_a_live_env(monkeypatch):
    from types import SimpleNamespace

    from flask import Flask

    from app.api import report as report_api

    monkeypatch.setattr(
        report_api,
        "SimulationManager",
        lambda: SimpleNamespace(
            get_simulation=lambda _id: SimpleNamespace(
                project_id="proj-1", graph_id="graph-1"
            )
        ),
    )
    monkeypatch.setattr(
        report_api.SimulationRunner,
        "get_run_state",
        classmethod(
            lambda _cls, _id: SimpleNamespace(runner_status=RunnerStatus.COMPLETED)
        ),
    )
    monkeypatch.setattr(
        report_api.ZepGraphMemoryManager,
        "get_updater",
        classmethod(lambda _cls, _id: None),
    )
    process = _IdleInterviewProcess()
    SimulationRunner._processes["sim-1"] = process
    # The first lookup past the run-state gate; a 404 here means the gate let the run through.
    monkeypatch.setattr(
        report_api.ProjectManager, "get_project", classmethod(lambda _cls, _id: None)
    )
    try:
        with Flask(__name__).test_request_context(
            "/api/report/generate", method="POST", json={"simulation_id": "sim-1"}
        ):
            _body, status = _json_result(report_api.generate_report())
    finally:
        SimulationRunner._processes.pop("sim-1", None)

    assert status == 404
    assert process.poll() is None


def test_restart_does_not_complete_on_the_previous_runs_simulation_end(
    monkeypatch, tmp_path
):
    simulation_id = "sim-wait-mode-stale-log"
    state = _completed_run(monkeypatch, tmp_path, simulation_id)
    log = tmp_path / simulation_id / "twitter" / "actions.jsonl"
    process = _IdleInterviewProcess()

    _run_monitor_until_completed(
        monkeypatch, simulation_id, process, state, log_offsets=(log.stat().st_size, 0)
    )

    # The process exited cleanly after idle ticks; the stale line was never read.
    assert state.twitter_completed is False
    assert state.completed_at is not None


def test_cleanup_racing_a_restart_never_terminates_the_new_process(
    monkeypatch, tmp_path
):
    import json
    import threading

    simulation_id = "sim-race"
    monkeypatch.setattr(SimulationRunner, "RUN_STATE_DIR", str(tmp_path))
    (tmp_path / simulation_id).mkdir()
    (tmp_path / simulation_id / "simulation_config.json").write_text(
        json.dumps({"time_config": {}}), encoding="utf-8"
    )
    monkeypatch.setattr(
        SimulationRunner, "_sync_simulation_status", classmethod(lambda *_a: None)
    )
    monkeypatch.setattr(
        SimulationRunner, "_monitor_simulation", classmethod(lambda *_a: None)
    )

    old_process = _IdleInterviewProcess()
    new_process = _IdleInterviewProcess()
    new_process.pid = 4343
    monkeypatch.setattr(
        runner_module.subprocess, "Popen", lambda *_a, **_kw: new_process
    )
    terminated = []

    def terminate(_cls, proc, _simulation_id, **_kwargs):
        terminated.append(proc)
        proc.exit_code = 0

    monkeypatch.setattr(SimulationRunner, "_terminate_process", classmethod(terminate))

    cleanup_read_state = threading.Event()
    restarted = threading.Event()
    errors = []

    def guarded(action):
        try:
            action()
        except Exception as error:
            errors.append(error)

    cleanup = threading.Thread(
        target=guarded,
        args=(lambda: SimulationRunner._close_finished_interview_process(simulation_id),),
    )
    real_get_run_state = SimulationRunner.get_run_state.__func__

    def get_run_state(cls, sim_id):
        state = real_get_run_state(cls, sim_id)
        if threading.current_thread() is cleanup:
            # Hold the cleanup between its state check and its process lookup.
            cleanup_read_state.set()
            restarted.wait(0.5)
        return state

    monkeypatch.setattr(SimulationRunner, "get_run_state", classmethod(get_run_state))

    def restart():
        SimulationRunner.start_simulation(simulation_id, platform="twitter")
        restarted.set()

    SimulationRunner._run_states[simulation_id] = SimulationRunState(
        simulation_id=simulation_id,
        runner_status=RunnerStatus.COMPLETED,
        process_pid=old_process.pid,
    )
    SimulationRunner._processes[simulation_id] = old_process
    restarter = threading.Thread(target=guarded, args=(restart,))
    try:
        cleanup.start()
        assert cleanup_read_state.wait(5)
        restarter.start()
        cleanup.join(10)
        restarter.join(10)

        assert errors == []
        assert terminated == [old_process]
        assert SimulationRunner._processes[simulation_id] is new_process
        assert new_process.poll() is None
    finally:
        log_file = SimulationRunner._stdout_files.pop(simulation_id, None)
        if log_file:
            log_file.close()
        for registry in (
            SimulationRunner._run_states,
            SimulationRunner._processes,
            SimulationRunner._monitor_threads,
            SimulationRunner._action_queues,
            SimulationRunner._stderr_files,
            SimulationRunner._graph_memory_enabled,
        ):
            registry.pop(simulation_id, None)
