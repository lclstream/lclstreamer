import json
import threading
from pathlib import Path

from typer.testing import CliRunner
from zmq import PULL, RCVTIMEO, Again, Context

from lclstreamer.cmd.lclstreamer import app

runner: CliRunner = CliRunner()

PORT = 50405
EVENTS = 1009
BATCH = 10

config: str = f"""
source_identifier: "none"
skip_incomplete_events: false

data_sources:
    random:
        type: GenericRandomNumpyArray
        array_shape: 200,20
        array_dtype: float32

event_source:
    type: InternalEventSource
    number_of_events_to_generate: {EVENTS}

processing_pipeline:
    type: BatchProcessingPipeline
    batch_size: {BATCH}

data_serializer:
    type: HDF5BinarySerializer
    compression_level: 3
    compression: zfp
    fields:
        random: /data/random

data_handlers:
  - type: BinaryDataStreamingDataHandler
    urls:
        - "tcp://127.0.0.1:{PORT}"
    distribute: False
    buffer: 0
    role: client
    library: zmq
    socket_type: push
"""


def test_timing_records(tmp_path: Path) -> None:
    """--timing writes per-window tx records whose totals match the stream."""
    cfg = tmp_path / "lclstreamer.yaml"
    cfg.write_text(config, "utf-8")
    out = tmp_path / "timing.jsonl"
    expected = -(-EVENTS // BATCH)  # batches, rounding up

    received: list[int] = []
    ready = threading.Event()

    def pull() -> None:
        with Context() as ctx, ctx.socket(PULL) as sock:
            sock.setsockopt(RCVTIMEO, 10000)
            sock.bind(f"tcp://127.0.0.1:{PORT}")
            ready.set()
            while len(received) < expected:
                try:
                    received.append(len(sock.recv()))
                except Again:
                    break

    t = threading.Thread(target=pull)
    t.start()
    assert ready.wait(10)
    result = runner.invoke(app, ["--config", str(cfg), "--timing", str(out)])
    t.join(timeout=20)
    assert result.exit_code == 0, result.output
    assert len(received) == expected

    recs = [json.loads(x) for x in out.read_text().splitlines()]
    evs = [r["ev"] for r in recs]
    assert evs[0] == "start" and evs[-2:] == ["stop", "exit"]
    assert "ready" in evs
    assert [r for r in recs if r["ev"] == "stop"][0]["status"] == "ok"

    tx = [r for r in recs if r["ev"] == "tx"]
    assert sum(r["n"] for r in tx) == expected
    assert sum(r["bytes"] for r in tx) == sum(received)
    for r in tx:
        assert r["src_s"] >= 0 and r["ser_s"] >= 0 and r["send_s"] >= 0
        assert r["cpu_s"] > 0 and r["rss_kb"] > 0
    ts = [r["ts"] for r in recs]
    assert ts == sorted(ts)
