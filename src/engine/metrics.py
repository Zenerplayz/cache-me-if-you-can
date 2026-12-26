import csv
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path

from engine.request import RequestResult


@dataclass
class RequestRecord:
    request_id: str
    user_id: str
    prompt_tokens: int
    output_tokens: int
    arrival_s: float
    submitted_s: float
    queue_wait_s: float
    ttft_s: float
    tpot_s: float | None
    latency_s: float
    output_tokens_per_s: float
    finish_reason: str
    peak_allocated_mb: float
    peak_reserved_mb: float


FIELDS = list(RequestRecord.__dataclass_fields__)


def percentile(values: list[float], p: float) -> float | None:
    if not values:
        return None
    xs = sorted(values)
    if len(xs) == 1:
        return xs[0]
    k = (len(xs) - 1) * p / 100.0
    lo = math.floor(k)
    hi = math.ceil(k)
    return xs[lo] + (xs[hi] - xs[lo]) * (k - lo)


def _mean(values: list[float]) -> float | None:
    return sum(values) / len(values) if values else None


class MetricsCollector:
    def __init__(self, run_start: float):
        self.run_start = run_start
        self.records: list[RequestRecord] = []

    def record(self, result: RequestResult) -> RequestRecord:
        request = result.request
        arrival_at = self.run_start + request.arrival_s
        ttft_s = result.first_token_at - result.submitted_at
        latency_s = result.finished_at - result.submitted_at
        tpot_s = None
        if result.output_tokens > 1:
            tpot_s = (result.token_times[-1] - result.first_token_at) / (
                result.output_tokens - 1
            )
        record = RequestRecord(
            request_id=request.request_id,
            user_id=request.user_id,
            prompt_tokens=result.prompt_tokens,
            output_tokens=result.output_tokens,
            arrival_s=request.arrival_s,
            submitted_s=result.submitted_at - self.run_start,
            queue_wait_s=max(0.0, result.submitted_at - arrival_at),
            ttft_s=ttft_s,
            tpot_s=tpot_s,
            latency_s=latency_s,
            output_tokens_per_s=result.output_tokens / latency_s if latency_s > 0 else 0.0,
            finish_reason=result.finish_reason,
            peak_allocated_mb=result.peak_allocated_bytes / 2**20,
            peak_reserved_mb=result.peak_reserved_bytes / 2**20,
        )
        self.records.append(record)
        return record

    def summary(self, wall_s: float) -> dict:
        ttfts = [r.ttft_s for r in self.records]
        tpots = [r.tpot_s for r in self.records if r.tpot_s is not None]
        latencies = [r.latency_s for r in self.records]
        waits = [r.queue_wait_s for r in self.records]
        total_output = sum(r.output_tokens for r in self.records)
        return {
            "requests": len(self.records),
            "total_prompt_tokens": sum(r.prompt_tokens for r in self.records),
            "total_output_tokens": total_output,
            "wall_s": wall_s,
            "output_tokens_per_s": total_output / wall_s if wall_s > 0 else 0.0,
            "mean_ttft_s": _mean(ttfts),
            "p50_ttft_s": percentile(ttfts, 50),
            "p95_ttft_s": percentile(ttfts, 95),
            "mean_tpot_s": _mean(tpots),
            "p50_tpot_s": percentile(tpots, 50),
            "p95_tpot_s": percentile(tpots, 95),
            "mean_latency_s": _mean(latencies),
            "p50_latency_s": percentile(latencies, 50),
            "p95_latency_s": percentile(latencies, 95),
            "mean_queue_wait_s": _mean(waits),
            "max_queue_wait_s": max(waits) if waits else None,
            "peak_allocated_mb": max((r.peak_allocated_mb for r in self.records), default=0.0),
            "peak_reserved_mb": max((r.peak_reserved_mb for r in self.records), default=0.0),
        }

    def write_run(self, out_dir: str | Path, summary: dict) -> None:
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        with (out / "results.csv").open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=FIELDS)
            writer.writeheader()
            for record in self.records:
                row = asdict(record)
                writer.writerow({k: ("" if v is None else v) for k, v in row.items()})
        (out / "summary.json").write_text(
            json.dumps(summary, indent=2) + "\n", encoding="utf-8"
        )
