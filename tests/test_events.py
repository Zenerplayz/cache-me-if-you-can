import json

from engine.events import EventLog


def _read_jsonl(path):
    lines = path.read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines if line.strip()]


def test_event_and_tick_records_are_written_and_sequenced(tmp_path):
    events_path = tmp_path / "events.jsonl"
    telemetry_path = tmp_path / "telemetry.jsonl"
    with EventLog(start_time=100.0, events_path=events_path, telemetry_path=telemetry_path) as log:
        first = log.event("ARRIVE", "req-0", "U1", {"arrival_s": 0.0}, t=0.0)
        second = log.event("ADMIT", "req-0", "U1", t=0.25)
        tick = log.tick(
            {"step": 1, "ran": [{"request_id": "req-0", "user_id": "U1", "phase": "prefill", "tokens": 5}], "step_ms": 12.5},
            t=0.3,
        )

    assert first["seq"] == 1
    assert second["seq"] == 2
    assert tick["seq"] == 1
    assert first["t"] == 0.0
    assert second["t"] == 0.25
    assert "request_id" not in tick

    stored_events = _read_jsonl(events_path)
    stored_ticks = _read_jsonl(telemetry_path)
    assert [e["type"] for e in stored_events] == ["ARRIVE", "ADMIT"]
    assert stored_events[0]["data"] == {"arrival_s": 0.0}
    assert stored_ticks[0]["step"] == 1
    assert stored_ticks[0]["step_ms"] == 12.5


def test_snapshot_returns_only_records_after_sequence():
    log = EventLog(start_time=0.0)
    try:
        log.event("ARRIVE", "req-0", "U1", t=0.0)
        log.event("ARRIVE", "req-1", "U2", t=0.1)
        log.tick({"step": 1}, t=0.2)
        log.tick({"step": 2}, t=0.3)

        everything = log.snapshot()
        assert [e["seq"] for e in everything["events"]] == [1, 2]
        assert [tk["seq"] for tk in everything["ticks"]] == [1, 2]
        assert everything["closed"] is False
        assert everything["elapsed"] >= 0.0

        partial = log.snapshot(after_event=1, after_tick=1)
        assert [e["seq"] for e in partial["events"]] == [2]
        assert [tk["seq"] for tk in partial["ticks"]] == [2]

        empty = log.snapshot(after_event=2, after_tick=2)
        assert empty["events"] == []
        assert empty["ticks"] == []
    finally:
        log.close()


def test_subscribers_receive_events_and_ticks_and_close_is_idempotent():
    log = EventLog(start_time=0.0)
    seen = []
    log.subscribe(lambda kind, record: seen.append((kind, record["seq"])))
    log.event("ARRIVE", "req-0", "U1", t=0.0)
    log.tick({"step": 1}, t=0.1)
    log.close()
    log.close()
    assert seen == [("event", 1), ("tick", 1)]
    assert log.snapshot()["closed"] is True
