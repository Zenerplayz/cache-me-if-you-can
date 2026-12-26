import csv
import json

import pytest

from engine.metrics import MetricsCollector
from engine.request import Request, RequestResult


def _make_result(request, submitted_at, ttft_s, token_gaps_s):
    first_token_at = submitted_at + ttft_s
    token_times = [first_token_at]
    for gap in token_gaps_s:
        token_times.append(token_times[-1] + gap)
    return RequestResult(
        request=request,
        submitted_at=submitted_at,
        first_token_at=first_token_at,
        finished_at=token_times[-1],
        prompt_tokens=10,
        output_tokens=len(token_times),
        token_times=token_times,
        finish_reason="max_tokens",
        text="hello",
        peak_allocated_bytes=2 * 2**20,
        peak_reserved_bytes=3 * 2**20,
    )


def test_record_computes_metrics():
    request = Request("r1", "U1", "prompt", max_tokens=3, arrival_s=0.2)
    collector = MetricsCollector(run_start=100.0)

    result = _make_result(request, submitted_at=101.0, ttft_s=1.0, token_gaps_s=[0.5, 0.5])
    record = collector.record(result)
    assert record.queue_wait_s == pytest.approx(0.8)
    assert record.ttft_s == pytest.approx(1.0)
    assert record.tpot_s == pytest.approx(0.5)
    assert record.latency_s == pytest.approx(2.0)
    assert record.output_tokens_per_s == pytest.approx(1.5)
    assert record.peak_allocated_mb == 2.0
    assert record.peak_reserved_mb == 3.0


def test_single_token_request_has_no_tpot():
    request = Request("r1", "U1", "prompt", max_tokens=1, arrival_s=0.0)
    collector = MetricsCollector(run_start=0.0)
    result = _make_result(request, submitted_at=1.0, ttft_s=0.25, token_gaps_s=[])
    record = collector.record(result)
    assert record.output_tokens == 1
    assert record.tpot_s is None


def test_summary_and_writes(tmp_path):
    run_start = 100.0
    collector = MetricsCollector(run_start=run_start)
    collector.record(
        _make_result(
            Request("a", "U1", "p", max_tokens=3, arrival_s=0.0),
            submitted_at=100.0,
            ttft_s=1.0,
            token_gaps_s=[1.0],
        )
    )
    collector.record(
        _make_result(
            Request("b", "U2", "p", max_tokens=3, arrival_s=0.5),
            submitted_at=100.5,
            ttft_s=2.0,
            token_gaps_s=[0.0],
        )
    )
    summary = collector.summary(wall_s=4.0)
    assert summary["requests"] == 2
    assert summary["total_output_tokens"] == 4
    assert summary["output_tokens_per_s"] == 1.0
    assert summary["mean_ttft_s"] == 1.5
    assert summary["p50_ttft_s"] == 1.5
    assert abs(summary["p95_ttft_s"] - 1.95) < 1e-9
    assert summary["mean_tpot_s"] == 0.5
    assert summary["peak_reserved_mb"] == 3.0

    collector.write_run(tmp_path, summary)
    with (tmp_path / "results.csv").open(encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 2
    assert rows[0]["request_id"] == "a"
    assert json.loads((tmp_path / "summary.json").read_text(encoding="utf-8")) == summary
