from types import SimpleNamespace

import pytest

from app.services import graph_builder as graph_builder_module
from app.services.graph_builder import BatchSubmission, GraphBuilderService


def _builder_polling(statuses, monkeypatch, seconds_per_poll):
    """Builder whose clock advances a fixed step on every poll."""
    clock = {"now": 0.0}
    remaining = list(statuses)

    def get(**_kwargs):
        clock["now"] += seconds_per_poll
        return remaining.pop(0) if len(remaining) > 1 else remaining[0]

    builder = object.__new__(GraphBuilderService)
    builder.client = SimpleNamespace(
        batch=SimpleNamespace(
            get=get,
            list_items=lambda **_kwargs: SimpleNamespace(
                items=[
                    SimpleNamespace(
                        sequence_index=index,
                        status="succeeded",
                        episode_uuid=f"ep-{index}",
                        source_uuid=f"ep-{index}",
                    )
                    for index in range(4)
                ],
                next_cursor=None,
            ),
        )
    )
    monkeypatch.setattr(graph_builder_module.time, "time", lambda: clock["now"])
    monkeypatch.setattr(graph_builder_module.time, "sleep", lambda _seconds: None)
    return builder, clock


def _status(status, done):
    return SimpleNamespace(
        status=status,
        progress=SimpleNamespace(
            percent_complete=done * 25.0,
            succeeded_items=done,
            processing_items=4 - done,
            failed_items=0,
        ),
    )


def test_a_batch_that_keeps_progressing_outlives_the_old_ten_minute_wait(monkeypatch):
    statuses = [_status("processing", done) for done in (0, 1, 2, 3)]
    statuses.append(_status("succeeded", 4))
    builder, clock = _builder_polling(statuses, monkeypatch, seconds_per_poll=500)
    messages = []

    episode_uuids = builder._wait_for_batch(
        BatchSubmission("batch-1", "operation", [], 4),
        lambda message, ratio: messages.append(ratio),
        timeout=14400,
        stall_timeout=900,
    )

    assert clock["now"] > 600
    assert episode_uuids == ["ep-0", "ep-1", "ep-2", "ep-3"]
    assert messages[:5] == [0.0, 0.25, 0.5, 0.75, 1.0]


def test_a_batch_that_stops_progressing_fails_after_the_stall_window(monkeypatch):
    builder, clock = _builder_polling(
        [_status("processing", 1)], monkeypatch, seconds_per_poll=100
    )

    with pytest.raises(TimeoutError, match="no progress for 900s .1/4 done"):
        builder._wait_for_batch(
            BatchSubmission("batch-1", "operation", [], 4),
            timeout=14400,
            stall_timeout=900,
        )

    assert clock["now"] < 1200


def test_a_slowly_progressing_batch_fails_at_the_overall_cap(monkeypatch):
    statuses = [_status("processing", done) for done in (0, 1, 2, 3)]
    builder, _clock = _builder_polling(statuses, monkeypatch, seconds_per_poll=500)

    with pytest.raises(TimeoutError, match="did not finish within 1200s"):
        builder._wait_for_batch(
            BatchSubmission("batch-1", "operation", [], 4),
            timeout=1200,
            stall_timeout=900,
        )
