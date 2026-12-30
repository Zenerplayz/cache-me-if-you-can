# Act 4 — Paged KV Cache

## 1. Scenario & script command

Acts 2 and 3 exposed a huge hidden memory cost: lining short (~45-token) and long (~1,867–6,295-token) requests up inside a single left-padded rectangle wastes most of the KV cache on empty zeros and copies the entire tensor with `torch.cat` whenever a request joins or leaves.

Act 4 keeps continuous scheduling fixed and swaps only the **KV memory layout** on a mixed 13-request workload (`U1–U5` + `8× U7` short burst arriving at `t = 0.40 s`):

- **Before (`--mode contiguous`)**: left-padded rectangular `DynamicCache` grid via `src/engine/batch_cache.py`.
- **After (`--mode paged`)**: pre-allocated fixed-size `BlockPool` (`512` blocks × `16` tokens = `8,192`-token capacity, `96.0 MiB`) indexed by per-request `BlockTable` lists (`src/engine/kv_pool.py`). Blocks are allocated lazily as tokens grow and returned to the free list in O(len(blocks)) on finish with zero tensor copying.

```powershell
# run both modes back-to-back and print the before/after comparison table
.\.venv\Scripts\python.exe scripts\act4_paged.py --seed 0

# run paged mode with the live Serving Inspector (Ctrl+C to stop)
.\.venv\Scripts\python.exe scripts\act4_paged.py --mode paged --seed 0 --dashboard
```

Options: `--mode contiguous|paged|both` (default `both`), `--block-size 16`, `--total-blocks 512`, `--burst 8`, `--seed 0`, `--out`, `--dashboard`, `--dashboard-port 8765`, `--no-open`.

## 2. What we expected

- In `contiguous` mode, `13` concurrent rows padded to `U3`'s width (`~1,880` tokens) should waste **~80 %** of reserved KV tokens on empty padding and trigger repeated `torch.cat` copies.
- In `paged` mode, every request should only hold `ceil(tokens / 16)` blocks (average slack ~8 tokens per request), cutting wasted KV from **hundreds of MiB down to ~2 MiB**, eliminating all `torch.cat` copies, and slashing peak VRAM allocation.

## 3. What actually happened

Run on 2026-12-27 (`--seed 0`, `Qwen/Qwen2.5-0.5B` bf16, RTX 4050 Laptop 6 GiB):

- **Peak reserved KV tokens:** `24,401` (`285.9 MiB`) → **`4,704` (`55.1 MiB`)** — **-19,697 tokens** saved.
- **Peak wasted KV tokens:** `19,796` (`232.0 MiB`, **81.1 % waste**) → **`161` (`1.9 MiB`, 3.4 % internal tail slack)**.
- **Cache `torch.cat` copies:** `21` → **`0`**.
- **Peak VRAM allocated / reserved:** `1,790.8 / 2,066.0 MiB` → **`1,143.5 / 1,212.0 MiB`** (**-647.3 / -854.0 MiB**).
- **BlockPool usage:** peaked at **`294 / 512 blocks`** (`42` `KV_ALLOC` events, `13` `KV_FREE` events, cleanly returning to `0 / 512` at finish).
- **Outputs:** exact greedy equivalence passed on the CPU tiny-model test (`tests/test_paged_server.py`). On GPU in bf16, `paged` matched `contiguous` on **9/13** requests (same batch-shape rounding effect seen in Acts 2 and 3).

### Honest throughput note (pure PyTorch vs fused CUDA kernel)

Wall time rose from `5.76 s` (`72.36 tok/s`) to `20.58 s` (`20.46 tok/s`). That is expected in a pure-PyTorch teaching lab: production engines (vLLM, SGLang) pair the `BlockPool` with a **custom fused CUDA/Triton PagedAttention kernel** that reads non-adjacent blocks directly during attention. Here we gather each request's blocks in Python per step so the block-table logic stays zero-dependency and completely inspectable.

## 4. Root cause

Contiguous padded batching ties every row's memory reservation to the **longest sequence in the batch** and forces whole-cache reallocations/copies whenever batch membership changes.

## 5. The single change

`src/engine/kv_pool.py` allocates one fixed K/V pool tensor pair once on the GPU and manages ownership through plain Python `BlockTable` integer lists and a `free_blocks` deque. `src/engine/paged_server.py` switches only KV storage between `batch_cache.py` (`contiguous`) and `BlockPool` (`paged`), emitting `KV_ALLOC` / `KV_FREE` events and live `kv: {used, total}` telemetry ticks.

## 6. Metrics

From `runs/act4/comparison.json` (`--seed 0`, `block_size=16`, `total_blocks=512`, 2026-12-27):

| Metric | Contiguous padded | Paged (`B=16`) | Delta |
|---|---:|---:|---:|
| Peak real KV tokens | 4,605 | 4,605 | +0 |
| Peak reserved KV tokens | 24,401 | 4,704 | **-19,697** |
| Peak wasted KV tokens | 19,796 | 161 | **-19,635** |
| KV waste ratio | 0.811 (81.1 %) | 0.034 (3.4 %) | **-0.777** |
| Peak real KV (MiB) | 54.0 | 54.0 | +0.0 |
| Peak reserved KV (MiB) | 285.9 | 55.1 | **-230.8** |
| Peak wasted KV (MiB) | 232.0 | 1.9 | **-230.1** |
| Cache `torch.cat` copies | 21 | 0 | **-21** |
| Peak VRAM allocated (MiB) | 1,790.8 | 1,143.5 | **-647.3** |
| Peak VRAM reserved (MiB) | 2,066.0 | 1,212.0 | **-854.0** |
| Wall time (s) | 5.76 | 20.58 | +14.81 |
| Output tok/s | 72.36 | 20.46 | -51.90 |

### Serving Inspector

```powershell
# replay with playback controls
.\.venv\Scripts\python.exe scripts\serve_dashboard.py --run-dir runs\act4\contiguous
.\.venv\Scripts\python.exe scripts\serve_dashboard.py --run-dir runs\act4\paged

# self-contained offline exports
.\.venv\Scripts\python.exe scripts\export_dashboard.py --run-dir runs\act4\contiguous --out runs\act4\contiguous\dashboard.html
.\.venv\Scripts\python.exe scripts\export_dashboard.py --run-dir runs\act4\paged --out runs\act4\paged\dashboard.html
```

In the paged replay, the HUD **KV pool** meter comes alive for the first time with live `used / 512` blocks and %, alongside the **KV blocks used** telemetry sparkline and `KV_ALLOC` / `KV_FREE` rows in the event stream.

### Follow-up: Fused Triton PagedAttention (`--mode paged_triton`)

Using `triton-windows 3.9.0`, `src/engine/paged_attention_triton.py` implements a fused decode kernel that reads scattered blocks directly from `k_pool` / `v_pool` via `block_table` with online softmax (zero block-gathering copies, `grid = (batch_size, num_q_heads)`).

Isolated micro-benchmark (`scripts/bench_paged_attn.py`, Qwen2.5-0.5B shapes, RTX 4050 Laptop):

| Batch | `seq_len` | `max_err` (bf16) | PyTorch `ref` (ms) | Triton (ms) | Speedup |
|---:|---:|---:|---:|---:|---:|
| 1 | 256 | `0.00000` | 3.967 | 0.046 | **85.8×** |
| 4 | 512 | `0.00000` | 20.390 | 0.082 | **249.7×** |
| 8 | 512 | `0.00000` | 33.539 | 0.083 | **405.7×** |
| 13 | 1024 | `0.00000` | 58.030 | 0.213 | **271.9×** |
| 13 | 1867 | `0.00000` | 68.395 | 0.387 | **176.8×** |

End-to-end 3-way Act 4 run (`scripts/act4_paged.py --mode all --seed 0`, Triton JIT warmed up before timing):

| Metric | Contiguous padded | Paged (Python gather) | Paged + Triton |
|---|---:|---:|---:|
| Peak wasted KV (MiB / %) | 232.0 (81.1 %) | **1.9 (3.4 %)** | **1.9 (3.4 %)** |
| Cache `torch.cat` copies | 20 | **0** | **0** |
| Peak VRAM allocated (MiB) | 1,790.8 | **1,143.5** | **1,143.5** |
| Peak VRAM reserved (MiB) | 2,064.0 | 1,212.0 | **1,190.0** |
| Wall time (s) | 5.92 | 24.03 | **5.82** |
| Output tok/s | 70.43 | 17.52 | **72.85** |

`paged_triton` keeps **100 % of PagedAttention's VRAM savings** (`-647.3 MiB` allocated, `-874.0 MiB` reserved, `3.4 %` waste) while running **4.16× faster** than pure-PyTorch paged — and slightly **faster than `contiguous` (`5.82 s` vs `5.92 s`)**.

## 7. Next failure → Act 5 (Preemption & Offloading)

The KV pool is now countable, bounded, and almost zero-waste (`3.4 %` slack). When real load genuinely exceeds `total_blocks` (for example `U5` and `U10` growing histories until `free_blocks == 0`), admission simply has to pause waiting requests — or crash if every active request keeps growing. **Act 5 — Preemption and Offloading** selects a victim's `BlockTable` and either **swaps** its blocks to CPU RAM or **discards and recomputes** them later, resuming transparently without losing tokens.
