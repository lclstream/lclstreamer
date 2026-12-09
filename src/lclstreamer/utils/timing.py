"""
Optional pipeline timing for benchmarks.  Off unless a target is given.

Records are JSON lines, one per window (default 0.1 s) per rank:

    {"ts", "host", "src": "producer", "ev": "tx", "rank", "handler",
     "t0", "bytes", "n", "src_s", "ser_s", "send_s", "cpu_s", "rss_kb"}

bytes and n are increments since the previous record.  src_s is time spent
in the event source and processing pipeline, ser_s time in the serializer,
send_s time in the data handler's send; all are increments, in seconds.
cpu_s and rss_kb are the process's cumulative CPU seconds and peak RSS.
Also written: "start" (before initialization), "ready" (first event
arrives), "stop" (the stream ended), "exit".

Target: a file path, "-" for stderr, or tcp://HOST:PORT/RUN to send the
lines to benchmarks/scripts/collector.py.  Timestamps are this host's
time.time(); clock offsets are measured separately.
"""

import json
import resource
import socket
import sys
import time
from collections.abc import Callable, Iterator
from typing import Any, Optional
from urllib.parse import urlparse

from .logging import log_error


def open_timing(target: Optional[str], src: str) -> Callable[..., None]:
    """Return emit(ev, **fields) writing one JSON line per call.

    Does nothing if target is None.  If the collector can't be reached,
    records go to timing.SRC.HOST.jsonl.  A failing sink is dropped so it
    never interrupts the stream.
    """
    if not target:
        return lambda ev, **kw: None
    host = socket.gethostname()
    f: Any
    if target == "-":
        f = sys.stderr
    elif target.startswith("tcp://"):
        u = urlparse(target)
        try:
            sock = socket.create_connection((u.hostname, u.port), timeout=5)
            sock.settimeout(None)
            f = sock.makefile("w", buffering=1)
            f.write(
                json.dumps(
                    {"op": "log", "run": u.path.strip("/"), "src": src, "host": host}
                )
                + "\n"
            )
        except OSError as e:
            fallback = f"timing.{src}.{host}.jsonl"
            log_error(f"Timing collector unavailable ({e}); writing {fallback}")
            f = open(fallback, "a")
    else:
        f = open(target, "a")

    def emit(ev: str, **kw: Any) -> None:
        nonlocal f
        if f is None:
            return
        rec = {"ts": time.time(), "host": host, "src": src, "ev": ev, **kw}
        try:
            f.write(json.dumps(rec) + "\n")
            f.flush()
        except OSError:
            f = None

    return emit


class Timing:
    """Stage timers for one rank.  Use source(), serialized() and handler()
    to wrap the stream at the matching points, and finish() at the end."""

    def __init__(
        self, target: Optional[str], rank: int, window: float = 0.1
    ) -> None:
        self.enabled = bool(target)
        self._emit = open_timing(target, "producer")
        self._rank = rank
        self._window = window
        self._src_s = 0.0  # cumulative time inside next() of the source
        self._out_s = 0.0  # cumulative time inside next() of the serializer
        self._sent_src = 0.0
        self._sent_out = 0.0
        self._first = True
        self._acc: dict[int, dict[str, float]] = {}
        self._emit("start", rank=rank)

    def source(self, it: Iterator[Any]) -> Iterator[Any]:
        if not self.enabled:
            return it
        return self._timed(it, "_src_s", ready=True)

    def serialized(self, it: Iterator[Any]) -> Iterator[Any]:
        if not self.enabled:
            return it
        return self._timed(it, "_out_s")

    def _timed(self, it: Iterator[Any], attr: str, ready: bool = False) -> Iterator[Any]:
        it = iter(it)
        while True:
            t = time.perf_counter()
            try:
                x = next(it)
            except StopIteration:
                setattr(self, attr, getattr(self, attr) + time.perf_counter() - t)
                return
            setattr(self, attr, getattr(self, attr) + time.perf_counter() - t)
            if ready and self._first:
                self._first = False
                self._emit("ready", rank=self._rank)
            yield x

    def handler(
        self, fn: Callable[[bytes], None], index: int = 0
    ) -> Callable[[bytes], None]:
        if not self.enabled:
            return fn
        acc = self._acc[index] = {"t0": 0.0, "bytes": 0.0, "n": 0.0, "send_s": 0.0}

        def call(data: bytes) -> None:
            t = time.perf_counter()
            fn(data)
            now = time.time()
            acc["send_s"] += time.perf_counter() - t
            if acc["n"] == 0:
                acc["t0"] = now
            acc["n"] += 1
            acc["bytes"] += len(data)
            if now - acc["t0"] >= self._window:
                self._flush(index, now)

        return call

    def _flush(self, index: int, ts: float) -> None:
        acc = self._acc[index]
        if acc["n"] == 0:
            return
        extra: dict[str, float] = {}
        if index == 0:  # stage times are attributed to the first handler
            src = self._src_s - self._sent_src
            out = self._out_s - self._sent_out
            self._sent_src, self._sent_out = self._src_s, self._out_s
            extra = {"src_s": src, "ser_s": max(out - src, 0.0)}
        ru = resource.getrusage(resource.RUSAGE_SELF)
        self._emit(
            "tx",
            ts=ts,
            rank=self._rank,
            handler=index,
            t0=acc["t0"],
            bytes=int(acc["bytes"]),
            n=int(acc["n"]),
            send_s=acc["send_s"],
            cpu_s=ru.ru_utime + ru.ru_stime,
            rss_kb=ru.ru_maxrss,
            **extra,
        )
        acc.update(n=0.0, bytes=0.0, send_s=0.0)

    def finish(self, status: str = "ok") -> None:
        if not self.enabled:
            return
        for i in self._acc:
            self._flush(i, time.time())
        self._emit("stop", rank=self._rank, status=status)
        self._emit("exit", rank=self._rank, status=status)
