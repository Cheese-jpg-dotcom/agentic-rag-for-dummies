from __future__ import annotations

import threading
import time
import uuid
from contextvars import ContextVar
from datetime import datetime
from typing import Any

# Carries the active request's metrics across nodes/tools without changing
# every function signature. Each concurrent request gets its own context.
_current: ContextVar["RequestContext | None"] = ContextVar("rag_request_context", default=None)


def _new_request_id() -> str:
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    return f"REQ-{stamp}-{uuid.uuid4().hex[:8].upper()}"


class RequestContext:
    """Per-request identity and timing collector."""

    def __init__(self, request_id: str | None = None) -> None:
        self.request_id = request_id or _new_request_id()
        self.start_perf = time.perf_counter()
        self.start_wall = datetime.now()
        self._lock = threading.Lock()
        self._node_durations: dict[str, list[float]] = {}
        self._tool_durations: dict[str, list[float]] = {}
        self._tool_starts: dict[str, list[float]] = {}

    def record_node(self, name: str, seconds: float) -> None:
        with self._lock:
            self._node_durations.setdefault(name, []).append(seconds)

    def tool_start(self, name: str) -> None:
        with self._lock:
            self._tool_starts.setdefault(name, []).append(time.perf_counter())

    def tool_end(self, name: str) -> float | None:
        with self._lock:
            starts = self._tool_starts.get(name)
            if not starts:
                return None
            elapsed = time.perf_counter() - starts.pop()
            self._tool_durations.setdefault(name, []).append(elapsed)
            return elapsed

    @property
    def elapsed(self) -> float:
        return time.perf_counter() - self.start_perf

    @staticmethod
    def _aggregate(items: dict[str, list[float]]) -> dict[str, dict[str, float | int]]:
        return {
            name: {
                "calls": len(values),
                "total_s": round(sum(values), 3),
                "avg_s": round(sum(values) / len(values), 3),
            }
            for name, values in items.items()
        }

    def summary(self) -> dict[str, Any]:
        return {
            "request_id": self.request_id,
            "started_at": self.start_wall.strftime("%Y-%m-%d %H:%M:%S"),
            "total_elapsed_s": round(self.elapsed, 3),
            "node_timings": self._aggregate(self._node_durations),
            "tool_timings": self._aggregate(self._tool_durations),
        }


def start_request(request_id: str | None = None) -> RequestContext:
    ctx = RequestContext(request_id)
    _current.set(ctx)
    return ctx


def get_request() -> RequestContext | None:
    return _current.get()


def finish_request() -> dict[str, Any] | None:
    ctx = _current.get()
    if ctx is None:
        return None
    summary = ctx.summary()
    _current.set(None)
    return summary
