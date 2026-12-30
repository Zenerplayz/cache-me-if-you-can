"""Live Interactive Chaos Sandbox — inject user scenarios in real time from the browser.

Starts UnifiedServer (Triton PagedAttention + chunked prefill + radix cache +
CPU swap + guarded fair admission) and keeps it running on http://127.0.0.1:8765/.
Click any Inject button in the Serving Inspector to throw traffic at your GPU live!
"""

import argparse
import queue
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from dashboard.server import start_live_server
from engine.config import EngineConfig
from engine.events import EventLog
from engine.kv import mib
from engine.request import Request
from engine.unified_server import UnifiedServer
from sim.users import build_prompt, build_u3_bomb_prompt


def main() -> int:
    parser = argparse.ArgumentParser(description="Live interactive chaos sandbox")
    parser.add_argument("--model-id", default=EngineConfig.model_id)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--block-size", type=int, default=16)
    parser.add_argument("--total-blocks", type=int, default=320)
    parser.add_argument("--chunk-size", type=int, default=256)
    parser.add_argument("--max-active", type=int, default=8)
    parser.add_argument("--max-queue-depth", type=int, default=8)
    parser.add_argument("--max-per-user-queue", type=int, default=2)
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--no-open", action="store_true")
    parser.add_argument("--no-triton", action="store_true")
    args = parser.parse_args()

    out_dir = ROOT / "runs" / "sandbox"
    out_dir.mkdir(parents=True, exist_ok=True)
    config = EngineConfig(model_id=args.model_id, seed=args.seed)

    print("Starting Live Chaos Sandbox ...")
    server = UnifiedServer(
        config,
        block_size=args.block_size,
        total_blocks=args.total_blocks,
        chunk_size=args.chunk_size,
        max_active=args.max_active,
        max_queue_depth=args.max_queue_depth,
        max_per_user_queue=args.max_per_user_queue,
        use_triton=not args.no_triton,
    )
    print(
        f"Triton: {'ENABLED' if server.use_triton else 'CPU/PyTorch'} | "
        f"Weights: {mib(server.weights_bytes):.1f} MiB | "
        f"KV Pool: {args.total_blocks}x{args.block_size} ({mib(server.pool.pool_bytes):.1f} MiB)"
    )
    server.warmup()

    run_start = time.perf_counter()
    emitter = EventLog(
        start_time=run_start,
        events_path=out_dir / "events.jsonl",
        telemetry_path=out_dir / "telemetry.jsonl",
    )
    server.attach_emitter(emitter)

    live_q: queue.Queue[Request] = queue.Queue()
    stop_event = threading.Event()
    reset_event = threading.Event()
    counter = {"n": 0}
    lock = threading.Lock()
    state = {"run_start": run_start, "emitter": emitter}

    def make_reqs(scenario: str) -> list[Request]:
        now = time.perf_counter() - state["run_start"]
        reqs: list[Request] = []
        with lock:
            def next_id(uid: str) -> str:
                i = counter["n"]
                counter["n"] += 1
                return f"live-{i:03d}-{uid}"

            if scenario == "short":
                reqs.append(Request(next_id("U1"), "U1", build_prompt("U1", counter["n"]), max_tokens=24, arrival_s=now))
            elif scenario == "burst":
                for j in range(5):
                    reqs.append(Request(next_id("U7"), "U7", build_prompt("U7", args.seed, index=counter["n"] + j), max_tokens=20, arrival_s=now))
            elif scenario == "bomb":
                reqs.append(Request(next_id("U3"), "U3", build_u3_bomb_prompt(seed=args.seed, doc_count=72), max_tokens=20, arrival_s=now))
            elif scenario == "prefix":
                reqs.append(Request(next_id("U8"), "U8", build_prompt("U8", args.seed, index=counter["n"]), max_tokens=20, arrival_s=now))
            elif scenario == "cancel":
                reqs.append(Request(next_id("U9"), "U9", build_prompt("U9", args.seed), max_tokens=48, arrival_s=now, cancel_after_tokens=4))
            elif scenario == "storm":
                for j in range(6):
                    reqs.append(Request(next_id("U12"), "U12", build_prompt("U12", args.seed, index=counter["n"] + j), max_tokens=20, arrival_s=now + j * 0.02))
            elif scenario == "hog":
                reqs.append(Request(next_id("U10"), "U10", build_u3_bomb_prompt(seed=args.seed, doc_count=120), max_tokens=16, arrival_s=now))
            else:
                raise ValueError(f"Unknown scenario: {scenario}")
        return reqs

    def on_inject(body: dict) -> dict:
        scenario = str(body.get("scenario", "short"))
        reqs = make_reqs(scenario)
        for r in reqs:
            state["emitter"].event(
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
            live_q.put(r)
        print(f"[inject] +{len(reqs)} ({scenario})", flush=True)
        return {"ok": True, "scenario": scenario, "added": len(reqs)}

    def on_reset() -> dict:
        with lock:
            while not live_q.empty():
                try:
                    live_q.get_nowait()
                except queue.Empty:
                    break
            counter["n"] = 0
            old_em = state["emitter"]
            new_start = time.perf_counter()
            new_em = EventLog(
                start_time=new_start,
                events_path=out_dir / "events.jsonl",
                telemetry_path=out_dir / "telemetry.jsonl",
            )
            state["run_start"] = new_start
            state["emitter"] = new_em
            server.attach_emitter(new_em)
            httpd.emitter = new_em
            httpd.reset_gen += 1
            reset_event.set()
            try:
                old_em.close()
            except Exception:
                pass
        print("[reset] cleared to 0 users", flush=True)
        return {"ok": True, "reset_gen": httpd.reset_gen}

    meta = {
        "act": "sandbox",
        "name": "live_chaos_sandbox",
        "model_id": config.model_id,
        "dtype": config.dtype,
        "device": config.device,
        "seed": args.seed,
        "unified": True,
        "block_size": args.block_size,
        "total_blocks": args.total_blocks,
        "chunk_size": args.chunk_size,
    }
    httpd, url = start_live_server(
        emitter,
        port=args.port,
        meta=meta,
        open_browser=not args.no_open,
        on_inject=on_inject,
        on_reset=on_reset,
    )
    print(f"Live Chaos Sandbox ready at {url}  (Ctrl+C to stop)", flush=True)

    # Start with 1 friendly request so the dashboard looks alive immediately.
    on_inject({"scenario": "short"})

    try:
        server.run([], live_queue=live_q, stop_event=stop_event, reset_event=reset_event)
    except KeyboardInterrupt:
        print("\nStopping sandbox ...")
    finally:
        stop_event.set()
        state["emitter"].close()
        httpd.shutdown()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
