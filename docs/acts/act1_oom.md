# Act 1 — The OOM Crash

## 1. Scenario & script command

The Act 0 baseline (U1–U5, same seed) runs as before. At `t = 6.00 s`, eight **U10 Memory Hog** users arrive 0.05 s apart, each with a single 27,994-token prompt and `max_tokens = 16`. The server is a naive accept-all loop: every arrival is admitted as soon as the GPU is free to prefill, every in-flight request holds its KV cache until it finishes, and decode advances one token per tick in FIFO order. There is no KV accounting, no admission control, and no eviction.

```powershell
# plain run (exit code 0 = no crash, 2 = OOM crash)
.\.venv\Scripts\python.exe scripts\act1_oom.py --seed 0

# with the live Serving Inspector (server stays open after the crash; Ctrl+C to stop)
.\.venv\Scripts\python.exe scripts\act1_oom.py --seed 0 --dashboard
```

Options: `--seed 0`, `--hogs 8`, `--vram-fraction 0.6` (`1.0` disables the allocator cap), `--out runs\act1`, `--dashboard`, `--dashboard-port 8765`, `--no-open`.

| User | Count | Prompt tokens | Max new tokens | Arrival | What it represents |
|---|---|---|---|---|---|
| U1–U5 | 1 each | 46–1867 | 16–96 | 0.0–0.4 s | same baseline workload as Act 0 |
| U10 Memory Hog | 8 | 27,994 | 16 | 6.00–6.35 s | huge context, short reply — worst case for KV memory |

Environment: same as Act 0 — Python 3.12.10, PyTorch 2.14.1+cu130, transformers 5.27.1, Qwen/Qwen2.5-0.5B in bf16 on an RTX 4050 Laptop (6 GiB). A 4-token warmup runs before the clock starts. Artifacts: `runs/act1/` (`results.csv`, `summary.json`, `outputs.jsonl`, `run.log`, `events.jsonl`, `telemetry.jsonl`, `dashboard.html`) — gitignored and reproducible.

### Why the allocator is capped at 60 % (3.60 GiB)

A pre-run spike on this exact machine showed that **the GPU does not fail when it runs out of VRAM here**. On Windows WDDM the driver silently pages excess allocations to shared host memory, so PyTorch never raises OOM: with the naive server left uncapped, allocation climbed to 6543 MiB on a 6140.5 MiB card (reserved 7918 MiB) across 17 admitted 28k-token requests, free memory hit zero at request 9, and prefill degraded from 3.85 s to 137.5 s per request while decode steps stretched to 50–120 ms. That is a slow-motion crash, not the exception a Linux server hits.

`torch.cuda.set_per_process_memory_fraction(0.6)` puts a 3684.3 MiB budget on the PyTorch allocator (the driver still has 2.40 GiB of headroom, so the OS never spills). The same over-allocation then raises the real `torch.cuda.OutOfMemoryError` with a realistic 3.60 GiB allowance. This cap is the only non-naive setup in this act, and the run log states it.

> **Run-to-run variance.** Absolute timings vary a few percent with GPU clock state (the crash landed at 22.03 s in a plain validation run and 22.30 s in the dashboard run quoted below). In both runs the same request (`req-009-U10`, the fifth hog) failed, with the same set of completed, abandoned, and never-admitted requests. Artifacts in `runs/act1/` are overwritten by every run.

## 2. What we expected

Memory should fill as the hogs hold their KV caches, followed by a CUDA OOM that takes the server down — and we went in expecting the usual "sticky error" story, where after one OOM every later CUDA call fails until the process restarts. The act is built to capture reserved vs used VRAM, the exact OOM, and what the CUDA context does afterwards.

Back-of-envelope KV math before running:

| Item | Value |
|---|---|
| KV bytes per token | `2 (K,V) × 24 layers × 2 KV heads × 64 head_dim × 2 B = 12,288 B = 12 KiB` |
| KV for one 27,994-token prompt | `27,994 × 12 KiB = 328.1 MiB` |
| Model weights (allocated after load) | 950.2 MiB |
| Prefill transient peak (spike measurement) | ~979 MiB of activations/buffers, freed when the forward returns |
| Allocator budget | `0.60 × 6140.5 = 3684.3 MiB` |

So each held hog costs about a third of the model's weights, and a new 28k prefill needs another ~1.3 GiB on top of its own held KV. The budget runs out around the fifth hog.

## 3. What actually happened

Log excerpt (`runs/act1/run.log`, dashboard run on 2026-12-27):

```text
request        user prompt_tok out_tok submit_s queue_s  ttft_s  tpot_s latency_s peak_alloc_MiB
------------------------------------------------------------------------------------------------
Live dashboard: http://127.0.0.1:8765/

req-000-U1     U1           46      24     0.02    0.02   0.047   0.041     0.979         1059.3
req-001-U2     U2          354      96     0.12    0.02   0.035   0.035     3.399         1059.3
req-002-U3     U3         1867      16     0.21    0.01   0.136   0.241     3.755         1059.3
req-003-U4     U4          446      32     0.34    0.04   0.033   0.139     4.356         1059.3

OOM CRASH
------------------------------------------------------------------------------
Failed request .................. req-009-U10 (U10 · prefill) at t=22.30 s
Prompt .......................... 27994 prompt tokens -> 328.1 MiB KV
Allocator at OOM (alloc/res/lim)  2518.7 / 3458.0 / 3684.3 MiB (GPU total 6140.5 MiB, 1594.0 MiB free)
Memory held ..................... weights 950.2 MiB + 5 other KV caches (113423 tok = 1329.2 MiB) + this prompt (328.1 MiB)
CUDA error ...................... CUDA out of memory. Tried to allocate 260.00 MiB. GPU 0 has a total capacity of 6.00 GiB of which 1.56 GiB is free. Including non-PyTorch memory, this process has 17179869184.00 GiB memory in use. 3.60 GiB allowed; Of the allocated memory 2.97 GiB is allocated by PyTorch, and 419.29 MiB is reserved by PyTorch but unallocated. [...]
  [ok  ] small_forward_while_caches_held: tiny forward succeeded in 21.9 ms; CUDA context alive
  [FAIL] retry_prefill_while_caches_held: OOM again after 0.07 s: CUDA out of memory. Tried to allocate 260.00 MiB. GPU 0 has a total capacity of 6.00 GiB of which 1.46 GiB is free. [...] 3.60 GiB allowed; Of the allocated memory 3.12 GiB is allocated by PyTorch, and 364.19 MiB is reserved by PyTorch but unallocated. [...]
  [ok  ] release_held_caches: dropped 5 KV cache(s) (113423 tok, 1329.2 MiB) + torch.cuda.empty_cache(); alloc 960.5 MiB, reserved 1034.0 MiB
  [ok  ] small_forward_after_release: tiny forward succeeded in 47.9 ms; CUDA context alive
  [ok  ] retry_prefill_after_release: 27994-token prefill succeeded in 4.16 s
Recovery ........................ CUDA context is still healthy, but the naive server has no recovery path: the in-flight request's state is lost and the remaining KV caches had to be dropped before any GPU work could fit again. Restart required.
Completed before crash .......... 4/13; failed: req-009-U10
Abandoned in-flight at crash .... req-004-U5, req-005-U10, req-006-U10, req-007-U10, req-008-U10
Never admitted before crash ..... req-010-U10, req-011-U10, req-012-U10

Summary (completed requests)
------------------------------------------------------------------------------------------------
Total wall time ................. 29.43 s
Total prompt tokens ............. 2713
Total output tokens ............. 168
Aggregate output tok/s .......... 5.71
TTFT mean / p50 / p95 (s) ....... 0.063 / 0.041 / 0.122
TPOT mean / p50 / p95 (s) ....... 0.1142 / 0.0900 / 0.2260
Latency mean / p50 / p95 (s) .... 3.122 / 3.577 / 4.266
Peak VRAM alloc / reserved (MiB)  3436.1 / 3554.0
```

(The full CUDA error text is in `runs/act1/summary.json`; the excerpt trims the middle of the repeated error strings.) The "Live dashboard" line lands mid-table because the dashboard server starts before the first request. The `17179869184.00 GiB memory in use` clause is a PyTorch/WDDM reporting artifact; the numbers that matter are 3.60 GiB allowed, 2.97 GiB allocated, 419.29 MiB reserved-but-unallocated, and 260.00 MiB requested.

The four hogs admitted before the crash each held their cache and never finished: `req-005` was prefilled 6.06–9.96 s, `req-006` 10.03–14.03 s, `req-007` 14.07–17.93 s, `req-008` 17.98–21.85 s. `req-009` was admitted at 21.85 s, started prefill at 21.89 s, and hit OOM 0.41 s later. U5 (a 96-token decode) was still at 53/96 tokens because the hog arrivals kept preempting its decode ticks.

## 4. Root cause

- **KV grows with every token held and is never budgeted.** 12 KiB per token means a single 27,994-token prompt is 328.1 MiB of KV — a third of the model's weights — and accepting five such prompts (four held + one being prefilled) is more than the 3,684.3 MiB allocator budget can cover together with the 950.2 MiB of weights and a ~1 GiB prefill transient. The naive server admits every arrival and has no idea how much memory it has promised.
- **The allocation that fails is the transient, not the KV.** At OOM the allocator had 2.97 GiB allocated and 419 MiB reserved-but-unallocated inside its 3.60 GiB cap; the prefill's 260 MiB workspace request (`reserved 3458 + 260 > 3684`) is what raised the exception. The fragmentation is visible in the gap between `allocated` (2518.7 MiB) and `reserved` (3458.0 MiB): blocks are free inside PyTorch's reservation but not in the right size/shape for the next request.
- **No accounting → nothing to reclaim and no way back.** All 5 held caches (4 hogs + U5 = 113,423 tokens = 1,329.2 MiB) belong to requests that are still "active" from the server's point of view, so even if the OOM were caught there is no safe helper to reclaim. The bare `torch.cuda.OutOfMemoryError` propagates out of the prefill and kills the process, taking the other in-flight work with it.
- **The "sticky error" is not CUDA, it is the server.** The probes show the CUDA context stays healthy after the OOM: a small forward succeeds immediately (21.9 ms) while the caches are still held. A retry of the same 28k prefill fails again only because the memory is still occupied (OOM after 0.07 s). After dropping the five held caches and calling `torch.cuda.empty_cache()`, allocated falls from 2.97 GiB to 960.5 MiB (reserved 1034.0 MiB), a small forward succeeds, and the same 27,994-token prefill completes in 4.16 s. So a Python allocator OOM did not poison the CUDA context on this setup; the failure is sticky because the in-flight state is lost and the held memory has to be released before anything else can run. (Some CUDA faults — illegal memory access, device-side asserts — do poison a context; that is a different class of error and not what happened here.)
- **Baseline latency already degraded before the crash.** Completed-subset TPOT is 0.114 s (vs 0.039 s in Act 0) and p95 0.226 s, and U3/U4 finish with 3.76 s / 4.36 s latency (vs 0.77 s / 1.26 s in Act 0), because the four ~4-second hog prefills occupy the GPU while they try to decode and U5 stalls at 53/96 tokens.

## 5. The single change

None. Act 1 only reproduces and instruments the failure; the naive accept-all server is preserved as the reference implementation that later acts' schedulers and memory managers are compared against. The only non-baseline setup is the 60 % allocator cap explained in §1.

## 6. Metrics

Act 1 has no "after" yet. Crash facts and the completed subset (`--seed 0`, dashboard run on 2026-12-27):

| Metric | Value |
|---|---|
| Workload requests | 13 (5 baseline + 8 hogs) |
| Completed / failed / abandoned / never admitted | 4 / 1 / 5 / 3 |
| Crash | `req-009-U10` (5th hog), prefill, t = 22.30 s (0.41 s into prefill) |
| Total wall incl. probes | 29.43 s |
| KV per token / per hog prompt | 12 KiB / 328.1 MiB |
| Allocator at OOM: allocated / reserved / limit | 2518.7 / 3458.0 / 3684.3 MiB (GPU total 6140.5, free 1594.0) |
| Memory held at crash | weights 950.2 MiB + 5 KV caches 1,329.2 MiB (113,423 tok) + failing prompt 328.1 MiB |
| Peak VRAM allocated / reserved (whole run, incl. probes) | 3436.1 / 3554.0 MiB |
| Hog prefill to first token (hogs 1–4) | 3.90 / 4.00 / 3.86 / 3.87 s |
| U5 progress at crash | 53 / 96 tokens |
| Completed prompt / output tokens | 2,713 / 168 |
| Completed output throughput | 5.71 tok/s |
| TTFT mean / p50 / p95 | 0.063 / 0.041 / 0.122 s |
| TPOT mean / p50 / p95 | 0.1142 / 0.0900 / 0.2260 s |
| Latency mean / p50 / p95 | 3.122 / 3.577 / 4.266 s |
| Timeline events / telemetry ticks | 269 / 225 |

### Probes after the OOM

| Probe | Result | Evidence |
|---|---|---|
| `small_forward_while_caches_held` | ok | tiny forward in 21.9 ms; context alive |
| `retry_prefill_while_caches_held` | fail | OOM again after 0.07 s (`Tried to allocate 260.00 MiB`, 3.12 GiB allocated) |
| `release_held_caches` | ok | 5 caches dropped (113,423 tok, 1,329.2 MiB) + `empty_cache()` → alloc 960.5 / reserved 1034.0 MiB |
| `small_forward_after_release` | ok | tiny forward in 47.9 ms |
| `retry_prefill_after_release` | ok | 27,994-token prefill in 4.16 s |

### Serving Inspector

```powershell
# replay with playback controls (reads runs\act1\events.jsonl + telemetry.jsonl)
.\.venv\Scripts\python.exe scripts\serve_dashboard.py --run-dir runs\act1

# self-contained offline export
.\.venv\Scripts\python.exe scripts\export_dashboard.py --run-dir runs\act1 --out runs\act1\dashboard.html
```

The trace adds the `OOM`, `CUDA_PROBE`, and `RECOVERY` events to the Act 0 schema; the dashboard shows the allocator budget line and OOM marker on the VRAM chart, a `FAILED` state for `req-009-U10`, and a `CRASHED` mode badge once the run is over. See [`docs/dashboard.md`](../dashboard.md).

## 7. New failure uncovered → next act

The server died at 22.30 s having completed 4 of 13 requests. Overload handling here needs three separate things, and none of them is a scheduling tweak: **bounding admissions** (know the KV cost of a request before admitting it), **shrinking the prefill transient** (the 260 MiB allocation that actually failed), and **paged KV with preemption** so held memory can be accounted and reclaimed instead of leaking until the process dies. Those arrive in Acts 3, 4, 5, and 7. Next in the roadmap is **Act 2 — Continuous Batching**, which fixes the head-of-line blocking that left U5 at 53/96 tokens while four hogs hogged the GPU.
