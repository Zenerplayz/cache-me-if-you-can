# Act 6 — Prefix / Radix Cache

## 1. Scenario & script command

Multiple requests often share the exact same long system prompt, retrieved documents, or conversation prefix. Without a prefix cache, every arrival re-reads that entire prefix from scratch and stores its own duplicate KV blocks.

Act 6 runs a 7-request shared-prefix workload (`U4` RAG Reader + `4× U8` Prefix Twins + `U11` Reconnector sharing the `~1,875`-token `SHARED_ARCHIVE_HANDBOOK` prefix, plus `U1` Quick Chatter) against a `320 × 16` `BlockPool` (`60.0 MiB`):

- **`--mode none`**: every request prefills its full prompt and frees all its blocks on finish.
- **`--mode radix`**: `src/engine/prefix_cache.py` (`RadixPrefixCache`) indexes full `16`-token prompt blocks by cumulative `(parent_hash, block_tokens)` key; matching prefixes share physical KV blocks by reference count (`refcount`) and only prefill the short uncached suffix. Finished prefix blocks remain cached in LRU order (`evictable`) until evicted (`PREFIX_EVICT`).

```powershell
# run both modes back-to-back and print the before/after comparison table
.\.venv\Scripts\python.exe app.py --act 6 --seed 0

# run radix mode with the live Serving Inspector (Ctrl+C to stop)
.\.venv\Scripts\python.exe app.py --act 6 --mode radix --dashboard
```

Options: `--mode none|radix|both` (default `both`), `--block-size 16`, `--total-blocks 320`, `--twins 4`, `--seed 0`, `--out`, `--dashboard`, `--dashboard-port 8765`, `--no-open`.

## 2. What we expected

`U4` pays the cold prefill for the shared handbook (`~1,894` tokens). Every subsequent `U8` and `U11` request should match all `117–118` full prefix blocks (`~1,872` tokens), prefilling only its short question suffix (`~17–33` tokens), cutting TTFT, peak KV block usage, and total wall time while producing **7/7 identical outputs**.

## 3. What actually happened

Run on 2026-12-27 (`--seed 0`, `Qwen/Qwen2.5-0.5B` bf16, RTX 4050 Laptop 6 GiB):

- **Prefilled tokens:** `11,409` → **`2,033`** (**82.2 % prefill compute saved**, `9,376` tokens skipped across `5` prefix hits / `586` matched blocks).
- **Peak used blocks:** `245 / 320` → **`137 / 320`** (**-108 blocks** saved).
- **TTFT mean / p95:** `0.301 / 0.420 s` → **`0.105 / 0.227 s`** (**2.9× faster mean TTFT**).
- **Wall time / Output tok/s:** `10.22 s` (`13.21 tok/s`) → **`8.84 s` (`15.28 tok/s`)**.
- **Outputs match (`radix` vs `none`):** **`7/7` exact token-for-token match on the real GPU.**

## 4. Metrics

From `runs/act6/comparison.json` (`--seed 0`, `320 × 16` pool, 2026-12-27):

| Metric | No prefix cache | Radix prefix cache | Delta |
|---|---:|---:|---:|
| Total prompt tokens | 11,409 | 11,409 | +0 |
| Actually prefilled tokens | 11,409 | 2,033 | **-9,376** (82.2 % saved) |
| Prefix cache hits | 0 | 5 | **+5** |
| Matched prefix blocks / tokens | 0 / 0 | 586 / 9,376 | **+586 / +9,376** |
| Peak used blocks | 245 / 320 | 137 / 320 | **-108** |
| TTFT mean / p95 (s) | 0.301 / 0.420 | 0.105 / 0.227 | **-0.196 / -0.193** |
| Wall time (s) | 10.22 | 8.84 | **-1.39** |
| Output tok/s | 13.21 | 15.28 | **+2.07** |
| Peak VRAM allocated (MiB) | 1,108.3 | 1,108.1 | -0.2 |
| Outputs match | 7/7 | 7/7 | exact |

## 5. Serving Inspector

```powershell
# replay with playback controls
.\.venv\Scripts\python.exe app.py --replay runs\act6\none
.\.venv\Scripts\python.exe app.py --replay runs\act6\radix
```

In the `radix` replay, `PREFIX_HIT` events show `matched_blocks=117` (`1,872` tokens) on every `U8` / `U11` arrival, the **KV Block Pool** grid keeps the shared prefix blocks pinned until `refcount == 0`, and `U8` / `U11` prefill bars shrink to tiny slivers on the timeline.

## 6. Next crack → Act 7 (Admission Control, Queueing & Fairness)

Even with continuous batching, chunked prefill, paged KV blocks, preemption, and prefix caching, an open server can still be overwhelmed by **unbounded queues, slow readers (`U6`), burst crowds (`U7`), cancellations (`U9`), and retry storms (`U12`)**. **Act 7** adds bounded queues, admission rejection (`REJECT`), cancellation cleanup (`CANCEL`), and fair scheduling.
