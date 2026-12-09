import json
import time
from pathlib import Path
from queue import Empty

from typer.testing import CliRunner

from lclstreamer.cmd.lclstreamer import app
from test_stream import child_process, configuration, run_pull

runner: CliRunner = CliRunner()

# test_stream's configuration predates the required distribute/buffer keys
config = configuration.replace(
    "    role: client", "    distribute: False\n    buffer: 0\n    role: client"
)

def test_timing_records(tmp_path: Path) -> None:
    """--timing writes per-window tx records whose totals match the stream."""
    cfg = tmp_path / "lclstreamer.yaml"
    cfg.write_text(config, "utf-8")
    out = tmp_path / "timing.jsonl"

    with child_process(run_pull, "tcp://127.0.0.1:50101") as (queue, _):
        try:
            assert queue.get(timeout=15.0).get("ready")
        except Empty:
            assert False, "pull side did not start"
        time.sleep(1.0)
        result = runner.invoke(app, ["--config", str(cfg), "--timing", str(out)])
        assert result.exit_code == 0, result.output
        queue.get(timeout=15.0)

    recs = [json.loads(x) for x in out.read_text().splitlines()]
    evs = [r["ev"] for r in recs]
    assert evs[0] == "start" and evs[-2:] == ["stop", "exit"]
    assert "ready" in evs
    assert [r for r in recs if r["ev"] == "stop"][0]["status"] == "ok"

    tx = [r for r in recs if r["ev"] == "tx"]
    # 1009 events, batch_size 10: 101 messages (see test_stream)
    assert sum(r["n"] for r in tx) == 101
    assert sum(r["bytes"] for r in tx) > 0
    for r in tx:
        assert r["src_s"] >= 0 and r["ser_s"] >= 0 and r["send_s"] >= 0
        assert r["cpu_s"] > 0 and r["rss_kb"] > 0
    ts = [r["ts"] for r in recs]
    assert ts == sorted(ts)
