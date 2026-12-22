"""Write and read traces as JSONL (one episode per line). Every trace is validated."""

from __future__ import annotations

import threading
from collections.abc import Iterator
from pathlib import Path

from tracelab.traces.schema import Trace


class TraceWriter:
    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()  # episodes can run in parallel

    def write(self, trace: Trace) -> None:
        Trace.model_validate(trace.model_dump())  # fail loudly on schema drift
        with self._lock, self.path.open("a", encoding="utf-8") as f:
            f.write(trace.model_dump_json() + "\n")


def read_traces(path: str | Path) -> Iterator[Trace]:
    with Path(path).open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield Trace.model_validate_json(line)
