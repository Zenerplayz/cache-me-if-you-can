# Act 5 — Preemption and Offloading

## 1. Scenario & script command

With a paged `BlockPool` (Act 4), KV memory is finally bounded and countable — which raises the next real question: **what happens when the pool genuinely fills up (`free_blocks == 0`)?**

Act 5 runs `U1`, `U2`, `U4`, and `U5` (`~2,241` prompt tokens total) against a deliberately tight **`128 × 16 = 2,048`-token pool (`24.0 MiB`)**. When `U5` (`1,395` tokens) arrives at `t = 0.25 s` while `U1`, `U2`, and `U4` are already decoding, the pool cannot hold everyone at once.

Instead of crashing or dropping requests, `src/engine/preempt_server.py` pauses the largest active victim (`U4`, `28` blocks) and resumes it as soon as blocks free up:

- **`--mode recompute`**: frees the victim's GPU blocks immediately; when space returns, re-prefills `prompt_ids + generated[:-1]` to rebuild its exact KV cache and resumes.
- **`--mode swap`**: copies the victim's blocks from GPU VRAM to CPU RAM (`BlockPool.swap_out`), frees the GPU blocks, and when space returns copies them back (`BlockPool.swap_in`), **deletes the CPU copy immediately**, and resumes.

```powershell
# run both modes back-to-back and print the before/after comparison table
.\.venv\Scripts\python.exe scripts\act5_preempt.py --seed 0

# run swap mode with the live Serving Inspector (Ctrl+C to stop)
.\.venv\Scripts\python.exe scripts\act5_preempt.py --mode swap --seed 0 --dashboard
```

Options: `--mode recompute|swap|both` (default `both`), `--block-size 16`, `--total-blocks 128`, `--seed 0`, `--out`, `--dashboard`, `--dashboard-port 8765`, `--no-open`.

## 2. What we expected

Both modes should complete **4/4 requests** with **zero OOMs**, **zero dropped tokens**, and **identical greedy outputs**, staying strictly inside `128` GPU blocks. `swap` should avoid re-reading `U4`'s `446` prompt tokens by paying PCIe copy time (`5.25 MiB` out/in) instead.

## 3. What actually happened

Run on 2026-12-27 (`--seed 0`, `Qwen/Qwen2.5-0.5B` bf16, RTX 4050 Laptop 6 GiB):

- **Both modes completed `4/4` requests** with `1` preemption, `1` resume, and **`123 / 128` peak blocks** (**`1,051.3 MiB` peak VRAM allocated** — barely `101 MiB` above the `950.2 MiB` model weights).
- **Victim:** `req-002-U4` (`28 blocks = 446 tokens = 5.25 MiB`).
- **`recompute`:** re-prefilled `446` tokens in **`104.2 ms`** (`0 MiB` CPU RAM). Total wall time: **`10.24 s`** (`18.85 tok/s`).
- **`swap`:** copied `28` blocks (`5.25 MiB`) GPU → CPU in **`22.5 ms`** and CPU → GPU in **`5.9 ms`** (**`28.4 ms` total — 3.7× faster than recompute**), freeing the CPU copy immediately after swap-in. Total wall time: **`9.79 s`** (`19.71 tok/s`).
- **Outputs match (`swap` vs `recompute`):** **`4/4` exact token-for-token match on the real GPU.**

## 4. Metrics

From `runs/act5/comparison.json` (`--seed 0`, `128 × 16 = 2,048` tok pool, 2026-12-27):

| Metric | Recompute | CPU Swap | Delta |
|---|---:|---:|---:|
| Completed | 4/4 | 4/4 | +0 |
| Preemptions / Resumes | 1 / 1 | 1 / 1 | +0 |
| Peak used blocks | 123 / 128 | 123 / 128 | +0 |
| Swapped blocks | 0 | 28 | +28 |
| Swap traffic (MiB) | 0.00 | 5.25 | +5.25 |
| Swap out / in time (ms) | 0.0 / 0.0 | 22.5 / 5.9 | +22.5 / +5.9 |
| Recomputed tokens | 446 | 0 | -446 |
| Recompute time (ms) | 104.2 | 0.0 | -104.2 |
| Wall time (s) | 10.24 | 9.79 | **-0.45** |
| Output tok/s | 18.85 | 19.71 | **+0.86** |
| Latency mean (s) | 8.41 | 8.23 | **-0.18** |
| Peak VRAM allocated (MiB) | 1,051.3 | 1,051.3 | +0.0 |
| Outputs match | 4/4 | 4/4 | exact |

## 5. Serving Inspector

```powershell
# replay with playback controls
.\.venv\Scripts\python.exe scripts\serve_dashboard.py --run-dir runs\act5\recompute
.\.venv\Scripts\python.exe scripts\serve_dashboard.py --run-dir runs\act5\swap

# self-contained offline exports
.\.venv\Scripts\python.exe scripts\export_dashboard.py --run-dir runs\act5\recompute --out runs\act5\recompute\dashboard.html
.\.venv\Scripts\python.exe scripts\export_dashboard.py --run-dir runs\act5\swap --out runs\act5\swap\dashboard.html
```

In the swap replay (`#t=1.20&u=U4`), `U4` transitions cleanly to `SWAPPED` (`PREEMPT`, `SWAP_OUT`, `KV_FREE`), HUD **PREEMPTED** reads `1`, and after `U1` and `U5` finish, `U4` transitions back to `DECODE` (`KV_ALLOC`, `SWAP_IN`, `RESUME`) and finishes all remaining tokens.

## 6. Next crack → Act 6 (Prefix / Radix Cache)

When requests share long system prompts or conversation prefixes (like `U4` RAG Reader and `U8` Prefix Twin), every user still stores **duplicate copies** of the exact same KV blocks and pays full prefill compute every time. **Act 6 — Prefix / Radix Cache** shares those read-only prefix blocks across users by reference count.
