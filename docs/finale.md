# Finale — Unified Serving Engine (`Acts 2–7` Combined)

`src/engine/unified_server.py` (`UnifiedServer`) drops every naive "before" baseline and combines the **single winning mechanism from each act** into one serving loop:

- **Act 2 — Continuous Batching:** dynamic per-tick join/leave with zero idle slot gaps.
- **Act 3 — Chunked Prefill:** `256`-token prefill chunks interleaved with batched decode ticks.
- **Act 4 — Paged KV + Fused Triton PagedAttention:** `320 × 16` `BlockPool` (`60.0 MiB`) read directly by our custom Triton kernel (`src/engine/paged_attention_triton.py`) on CUDA (pure-PyTorch fallback on CPU).
- **Act 5 — Preemption via CPU Swap:** pauses the largest active victim to CPU RAM when the pool is genuinely full, and deletes the CPU copy after swapping back in.
- **Act 6 — Radix Prefix Cache:** shares full `16`-token prompt blocks by `refcount`, evicting unreferenced LRU blocks **before** swapping any active user.
- **Act 7 — Guarded Admission & Fairness:** enforces `max_queue_depth`, `max_per_user_queue`, and KV budget checks (`REJECT` fast-fail), immediately cleans up cancelled clients (`CANCEL`), and schedules the least-served user from the queue.

## Run command

```powershell
# Interactive menu option [8] or direct CLI:
.\.venv\Scripts\python.exe app.py --act 8 --seed 0

# With the live Serving Inspector:
.\.venv\Scripts\python.exe app.py --act 8 --dashboard
```

## Full-cast GPU stress test (`runs/finale/summary.json`, `--seed 0`)

Workload: 15 requests hitting every failure mode in one run (`U1`, `U2`, `U3` 2,788-token prompt bomb, `U4` + `U8×2` + `U11` shared prefix, `U6` slow reader, `U9` disconnects after 4 tokens, and `U12×6` retry storm) against a tight `320 × 16` (`60.0 MiB`) pool.

| Metric | Result | Mechanism shown |
|---|---:|---|
| Wall time / Output tok/s | **`3.51 s` / `49.80 tok/s`** | Continuous batching + Triton PagedAttention |
| Peak VRAM alloc / reserved | **`1,065.2 / 1,142.0 MiB`** | Paged `BlockPool` (`~115 MiB` above weights) |
| Prefill steps / Max step ms | `34` / **`81.7 ms`** | Chunked prefill (`256` tok) |
| Prefill compute saved | **`35.8 %`** (`3` hits, `4,016` tok) | Radix prefix cache |
| LRU prefix evictions | `423` | Evict cached blocks before swapping |
| Preemptions / Resumes (swap) | **`3 / 3`** | CPU swap preemption (`0` dropped) |
| Cancelled (`U9`) | **`1`** (`4` tok, `0.260 s`) | Immediate disconnect cleanup |
| Rejected (`U12` storm) | **`6`** (`queue cap 6/6`) | Fast-fail admission control |
| Admitted / Completed | `9 / 8` (`+1` cancelled) | Fair least-served scheduling |

Every single event type (`PREFILL_CHUNK`, `KV_ALLOC`, `KV_FREE`, `PREFIX_HIT`, `PREFIX_EVICT`, `PREEMPT`, `SWAP_OUT`, `SWAP_IN`, `RESUME`, `CANCEL`, `REJECT`, `DECODE`, `FINISH`) fires inside the same 3.51-second replay: [`docs/demo/finale.html`](demo/finale.html).
