"""100-User Showcase Demo for LinkedIn — UnifiedServer + fused Triton PagedAttention.

Runs a mixed crowd of 100 requests on the RTX 4050:
  - 65 short chats (U1 / U7)
  - 15 shared-prefix twins (U8) -> PREFIX_HIT!
  -  5 long prompt bombs (U3)   -> PREFILL_CHUNK!
  -  5 rage quitters (U9)       -> CANCEL + KV_FREE!
  - 10 retry storms (U12)       -> fast REJECT!
"""

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from engine.config import EngineConfig
from engine.events import EventLog
from engine.kv import mib
from engine.metrics import MetricsCollector
from engine.request import Request, RequestResult
from engine.unified_server import UnifiedServer
from sim.users import build_prompt, build_u3_bomb_prompt


def build_demo_100(seed: int = 0) -> list[Request]:
    reqs: list[Request] = []
    idx = 0

    def add(uid: str, prompt: str, max_tokens: int, arrival_s: float, cancel_after: int | None = None):
        nonlocal idx
        reqs.append(
            Request(
                request_id=f"u-{idx:03d}-{uid}",
                user_id=uid,
                prompt=prompt,
                max_tokens=max_tokens,
                arrival_s=arrival_s,
                cancel_after_tokens=cancel_after,
            )
        )
        idx += 1

    # 65 short chats with distinct user IDs so they all get admitted together!
    for i in range(65):
        prompt_type = "U1" if i % 2 == 0 else "U7"
        add(f"C{i + 1:02d}", build_prompt(prompt_type, seed + i, index=i), max_tokens=20, arrival_s=(i % 10) * 0.02)

    # 15 shared-prefix twins (distinct user IDs -> all hit the radix prefix cache!)
    for i in range(15):
        add(f"T{i + 1:02d}", build_prompt("U8", seed, index=i), max_tokens=18, arrival_s=0.05 + i * 0.01)

    # 5 long prompt bombs (U3) -> chunked prefill slices!
    for i in range(5):
        add(f"B{i + 1}", build_u3_bomb_prompt(seed=seed + i, doc_count=48), max_tokens=16, arrival_s=0.10 + i * 0.03)

    # 5 rage quitters (U9) -> cancel after 4 tokens and free KV blocks!
    for i in range(5):
        add(f"Q{i + 1}", build_prompt("U9", seed), max_tokens=48, arrival_s=0.08 + i * 0.02, cancel_after=4)

    # 10 retry storms (all sharing U12 -> excess rejected fast by per-user rate limit!)
    for i in range(10):
        add("U12", build_prompt("U12", seed, index=i), max_tokens=20, arrival_s=0.15 + i * 0.01)

    return reqs


def main() -> int:
    parser = argparse.ArgumentParser(description="100-user LinkedIn showcase demo")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--total-blocks", type=int, default=2048)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    out_dir = args.out if args.out is not None else ROOT / "runs" / "demo_100"
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg = EngineConfig(seed=args.seed)
    reqs = build_demo_100(seed=args.seed)

    server = UnifiedServer(
        cfg,
        block_size=16,
        total_blocks=args.total_blocks,
        chunk_size=512,
        max_active=100,
        max_queue_depth=120,
        max_per_user_queue=4,
        use_triton=True,
    )
    print(
        f"100-User Demo | Triton={'ON' if server.use_triton else 'OFF'} | "
        f"Pool={args.total_blocks}x16 ({mib(server.pool.pool_bytes):.1f} MiB)"
    )
    server.warmup()

    run_start = time.perf_counter()
    collector = MetricsCollector(run_start=run_start)
    emitter = EventLog(
        start_time=run_start,
        events_path=out_dir / "events.jsonl",
        telemetry_path=out_dir / "telemetry.jsonl",
    )
    for r in reqs:
        emitter.event(
            "ARRIVE",
            r.request_id,
            r.user_id,
            {
                "arrival_s": r.arrival_s,
                "max_tokens": r.max_tokens,
                "prompt_preview": r.prompt[:280],
                "prompt_chars": len(r.prompt),
            },
            t=r.arrival_s,
        )
    server.attach_emitter(emitter)

    results: list[RequestResult] = []
    server.run(reqs, on_result=lambda r: (collector.record(r), results.append(r)))
    wall_s = time.perf_counter() - run_start
    emitter.close()

    summary = collector.summary(wall_s)
    stats = server.stats()
    summary["wall_s"] = wall_s
    summary.update(stats)
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    print()
    print(f"Total requests .................. {len(reqs)}")
    print(f"Admitted / Completed / Cancel / Reject: {stats['admitted_count']} / {stats['completed_count']} / {stats['cancelled_count']} / {stats['rejected_count']}")
    print(f"Peak batch ...................... {stats['max_batch']} concurrent users")
    print(f"Peak used KV blocks ............. {stats['peak_used_blocks']} / {args.total_blocks}")
    print(f"Prefix hits / compute saved ..... {stats['hits']} hits / {stats['prefill_saved_ratio']*100:.1f}%")
    print(f"Peak VRAM alloc / reserved ...... {summary['peak_allocated_mb']:.1f} / {summary['peak_reserved_mb']:.1f} MiB")
    print(f"Wall time / Output tok/s ........ {wall_s:.2f} s / {summary['output_tokens_per_s']:.1f} tok/s")
    print(f"Saved to {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
