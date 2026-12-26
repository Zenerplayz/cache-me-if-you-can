# Act 0 — Innocent Baseline

## 1. Scenario & script command

Five simulated users send requests within 0.4 s of each other. The server is a naive loop: one request at a time, greedy decoding, a manual KV loop, no scheduler, no batching, no KV pool.

```powershell
.\.venv\Scripts\python.exe scripts\act0_baseline.py --seed 0
```

| User | Prompt tokens | Max new tokens | What it represents |
|---|---|---|---|
| U1 Quick Chatter | 46 | 24 | short rapid chat |
| U2 Novelist | 354 | 96 | long replies, growing history |
| U3 Prompt Bomber | 1867 | 16 | very large prompt |
| U4 RAG Reader | 446 | 32 | shared system prompt + retrieved records |
| U5 Roleplayer | 1395 | 96 | very long conversation transcript |

Environment: Python 3.12.10, PyTorch 2.14.1+cu130, transformers 5.27.1, Qwen/Qwen2.5-0.5B in bf16 on an RTX 4050 Laptop (6 GiB). A 4-token warmup runs before the clock starts and is excluded from metrics. Artifacts: `runs/act0/` (`results.csv`, `summary.json`, `outputs.jsonl`, `run.log`, `events.jsonl`, `telemetry.jsonl`, `dashboard.html`) — gitignored and reproducible.

> **Run-to-run variance.** Wall time on the laptop GPU moved between 10.4 s and 23.3 s across four identical runs (GPU clock/thermal state; a plain-vs-instrumented micro-benchmark showed the event log adds no measurable overhead). Token counts, peak VRAM, and greedy outputs were identical every run. The excerpt, table, and trace below are from the 10.40 s reference run; artifacts in `runs/act0/` are overwritten by every run, so they may reflect a slower one.

## 2. What we expected

It should just work: five requests, one after another. We expect poor but unremarkable behaviour — low GPU utilization, visible waiting for later users, and tiny memory use for this 0.5B model.

## 3. What actually happened

Log excerpt (`runs/act0/run.log`):

```text
request        user prompt_tok out_tok submit_s queue_s  ttft_s  tpot_s latency_s peak_alloc_MiB
------------------------------------------------------------------------------------------------
req-000-U1     U1           46      24     0.00    0.00   0.083   0.038     0.961          960.4
req-001-U2     U2          354      96     0.97    0.87   0.052   0.036     3.473          975.1
req-002-U3     U3         1867      16     4.44    4.24   0.134   0.042     0.770         1047.5
req-003-U4     U4          446      32     5.21    4.91   0.063   0.039     1.264          979.1
req-004-U5     U5         1395      96     6.47    6.07   0.079   0.040     3.927         1027.4
```

All five requests finished at `max_tokens`; greedy decoding is deterministic for fixed prompts. Outputs are saved in `runs/act0/outputs.jsonl` (the base model's free-running text loops, which is expected for a non-chat 0.5B model).

## 4. Root cause (of the poor baseline, not a crash)

- **Strict FIFO, blocking loop.** U3 arrives at 0.2 s but cannot start until U2's 96-token decode finishes, so it waits 4.24 s; U5 waits 6.07 s. Exactly one request is ever running, so all arrivals pile up behind whoever is active.
- **Prefill is fast for a single request, so TTFT looks fine in isolation** (52–134 ms). The pain is showing up as **queue wait**, not TTFT, because there is no concurrency to interfere with yet.
- **Decode dominates wall time.** TPOT is ~36–42 ms; the two 96-token replies (3.47 s + 3.93 s = 7.40 s) account for most of the 10.40 s. There is no batching, so the GPU's capacity is unused while one tiny batch runs.
- **No memory pressure yet.** Peak allocated is only 1047.5 MiB and reserved 1098.0 MiB of 6 GiB (about 1.0 GiB of that is model weights). Longer histories, bigger prompts, and concurrent users are needed before memory becomes the bottleneck.

## 5. The single change

None — this is the baseline. It is preserved as the reference for every later act.

## 6. Metrics (before/after)

Baseline only (`--seed 0`, run on 2026-12-26):

| Metric | Value |
|---|---|
| Requests | 5 |
| Total prompt / output tokens | 4108 / 264 |
| Total wall time | 10.40 s |
| Aggregate output throughput | 25.38 tok/s |
| TTFT mean / p50 / p95 | 0.082 / 0.079 / 0.124 s |
| TPOT mean / p50 / p95 | 0.0392 / 0.0388 / 0.0420 s |
| Latency mean / p50 / p95 | 2.079 / 1.264 / 3.836 s |
| Queue wait mean / max | 3.218 / 6.074 s |
| Peak VRAM allocated / reserved | 1047.5 / 1098.0 MiB |
| Timeline events / telemetry ticks | 284 / 264 |

Charts and a pivot view live in `notebooks/act0_baseline.ipynb`.

### Serving Inspector

The same run is recorded as an event trace so every panel of the dashboard can be checked against it:

```powershell
# replay with playback controls (reads runs\act0\events.jsonl + telemetry.jsonl)
.\.venv\Scripts\python.exe scripts\serve_dashboard.py --run-dir runs\act0

# rerun Act 0 with a live dashboard
.\.venv\Scripts\python.exe scripts\act0_baseline.py --dashboard

# self-contained offline HTML export
.\.venv\Scripts\python.exe scripts\export_dashboard.py --run-dir runs\act0 --out runs\act0\dashboard.html
```

See [`docs/dashboard.md`](../dashboard.md) for the event schema and panel definitions.

## 7. New failure uncovered → next act

The baseline is slow and unfair, but nothing breaks visibly yet. **Act 1 — The OOM Crash** ([`act1_oom.md`](act1_oom.md)) turns up the pressure: eight concurrent U10 Memory Hogs with 27,994-token prompts drive the naive accept-all server past its 3.60 GiB allocator budget. It captures reserved vs used VRAM, the CUDA OOM, and post-crash probes — which show the CUDA context staying healthy while the server itself cannot recover.
