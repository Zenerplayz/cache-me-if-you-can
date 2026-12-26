import json
import threading
import time
from collections import deque
from pathlib import Path


class EventLog:
    """In-memory + JSONL event and telemetry recorder for the dashboard.

    Events are emitted by the engine as discrete state changes; telemetry records are
    emitted once per model forward pass (tick). Both streams are ordered by ``seq`` and
    timestamped as seconds since ``start_time``.
    """

    def __init__(
        self,
        start_time: float | None = None,
        events_path: str | Path | None = None,
        telemetry_path: str | Path | None = None,
        max_events: int = 20000,
        max_ticks: int = 20000,
    ):
        self.start_time = time.perf_counter() if start_time is None else start_time
        self.events: deque[dict] = deque(maxlen=max_events)
        self.ticks: deque[dict] = deque(maxlen=max_ticks)
        self.closed = False
        self._lock = threading.Lock()
        self._seq_event = 0
        self._seq_tick = 0
        self._subscribers: list = []
        self._events_fh = self._open(events_path)
        self._ticks_fh = self._open(telemetry_path)

    @staticmethod
    def _open(path: str | Path | None):
        if path is None:
            return None
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        return target.open("w", encoding="utf-8")

    def elapsed(self) -> float:
        return time.perf_counter() - self.start_time

    def subscribe(self, callback) -> None:
        with self._lock:
            self._subscribers.append(callback)

    @staticmethod
    def _notify(subscribers, kind: str, record: dict) -> None:
        for callback in subscribers:
            try:
                callback(kind, record)
            except Exception:
                pass

    def event(
        self,
        type_: str,
        request_id: str | None = None,
        user_id: str | None = None,
        data: dict | None = None,
        t: float | None = None,
        step: int | None = None,
    ) -> dict:
        with self._lock:
            self._seq_event += 1
            record: dict = {
                "seq": self._seq_event,
                "t": round(self.elapsed() if t is None else float(t), 6),
                "type": type_,
            }
            if step is not None:
                record["step"] = int(step)
            if request_id is not None:
                record["request_id"] = request_id
            if user_id is not None:
                record["user_id"] = user_id
            if data:
                record["data"] = data
            self.events.append(record)
            if self._events_fh is not None:
                self._events_fh.write(json.dumps(record, ensure_ascii=False) + "\n")
                self._events_fh.flush()
            subscribers = list(self._subscribers)
        self._notify(subscribers, "event", record)
        return record

    def tick(self, payload: dict, t: float | None = None) -> dict:
        with self._lock:
            self._seq_tick += 1
            record = {
                "seq": self._seq_tick,
                "t": round(self.elapsed() if t is None else float(t), 6),
                **payload,
            }
            self.ticks.append(record)
            if self._ticks_fh is not None:
                self._ticks_fh.write(json.dumps(record, ensure_ascii=False) + "\n")
                self._ticks_fh.flush()
            subscribers = list(self._subscribers)
        self._notify(subscribers, "tick", record)
        return record

    def snapshot(self, after_event: int = 0, after_tick: int = 0) -> dict:
        with self._lock:
            events = [e for e in self.events if e["seq"] > after_event]
            ticks = [tk for tk in self.ticks if tk["seq"] > after_tick]
            return {
                "events": events,
                "ticks": ticks,
                "elapsed": self.elapsed(),
                "closed": self.closed,
            }

    def close(self) -> None:
        with self._lock:
            if self.closed:
                return
            self.closed = True
            for fh in (self._events_fh, self._ticks_fh):
                if fh is not None:
                    fh.flush()
                    fh.close()
            self._events_fh = None
            self._ticks_fh = None

    def __enter__(self) -> "EventLog":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()
