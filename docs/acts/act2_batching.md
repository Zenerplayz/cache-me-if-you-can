# Act 2 — Continuous Batching

## 1. Scenario & script command

Act 2 keeps the Act 0 baseline (U1–U5, same seed) and adds a **U7 Burst Crowd**: ten short chat requests (unique ~45–50 token prompts, `max_tokens = 16`) that all arrive together at `t = 0.60 s`. Memory is not constrained in this act — there is no allocator cap and no OOM. The goal is to isolate **scheduling** by running the same workload under two policies that share the same prefill and batched-decode primitives:

- **Before (`--policy static`)**: collect up to `batch_size = 4` waiting requests (closing when full or `window_s = 0.4 s` after the first arrival), prefill each request individually (one tick each), then decode the batch in lockstep until its slowest member finishes. Finished rows stop computing, but their slots stay idle until the batch closes; new arrivals wait for the next batch.
- **After (`--policy continuous`)**: admit each arrival when due, decode every active request in one batched forward pass per tick, add a new row right after its prefill, and drop finished rows immediately. There is no gap between batches.

```powershell
# run both policies back-to-back and print the before/after comparison table
.\.venv\Scripts\python.exe scripts\act2_batching.py --seed 0

# run a single policy with the live Serving Inspector (Ctrl+C to stop after completion)
.\.venv\Scripts\python.exe scripts\act2_batching.py --policy static --seed 0 --dashboard
.\.venv\Scripts\python.exe scripts\act2_batching.py --policy continuous --seed 0 --dashboard
```

Options: `--policy static|continuous|both` (default `both`), `--batch-size 4`, `--window-s 0.4`, `--burst 10`, `--seed 0`, `--out`, `--dashboard`, `--dashboard-port 8765`, `--no-open`.

| User | Count | Prompt tokens | Max new tokens | Arrival | What it represents |
|---|---|---|---|---|---|
| U1–U5 | 1 each | 46–1,867 | 16–96 | 0.0–0.4 s | same baseline workload as Act 0 |
| U7 Burst Crowd | 10 | 45–50 | 16 | 0.60 s | simultaneous short requests queued behind longer work |

Environment: same as Acts 0 and 1 — Python 3.12.10, PyTorch 2.14.1+cu130, transformers 5.27.1, Qwen/Qwen2.5-0.5B in bf16 on an RTX 4050 Laptop (6 GiB). A warmup runs before each policy clock starts (model loaded once and reused). Artifacts: `runs/act2/static/`, `runs/act2/continuous/`, and `runs/act2/comparison.json` — gitignored and reproducible.

## 2. What we expected

Under static batching, the 15 requests should pack into four batches:

- Batch 1: `U1–U4` — stalls on U2's 96-token decode after U3 (16), U1 (24), and U4 (32) finish, leaving 1–3 slots idle for most of the batch.
- Batch 2: `U5 + 3 U7s` — stalls on U5's 96-token decode after the three short U7s finish in ≤ 16 tokens.
- Batch 3: `4 U7s` and Batch 4: `3 U7s` — stuck waiting until batches 1 and 2 drain.

Under continuous batching, each arrival enters right away, finished rows free their slots immediately, and decode steps run over a fuller batch. We expected far fewer total GPU steps, much lower queue wait for U7, lower wall time, and higher aggregate output throughput.

## 3. What actually happened

### Static batching (`runs/act2/static/run.log`, 2026-12-27)

```text
Static batches
batch slots  open_s close_s decode_steps slot_steps active_steps idle_steps requests
------------------------------------------------------------------------------------
    1     4    0.30    4.39           95        380          164        216 req-000-U1, req-001-U2, req-002-U3, req-003-U4
    2     4    4.39    8.00           95        380          134        246 req-004-U5, req-005-U7, req-006-U7, req-007-U7
    3     4    8.00    8.64           15         60           49         11 req-008-U7, req-009-U7, req-010-U7, req-011-U7
    4     3    8.64    9.28           15         45           41          4 req-012-U7, req-013-U7, req-014-U7

Total wall time ................. 9.28 s
Aggregate output tok/s .......... 43.44
Prefill / Decode / Total steps .. 15 / 220 / 235
Mean decode batch ............... 1.76 requests / decode step
Slot utilization ................ 44.9 % (388 active / 865 slot-steps)
Idle slot-steps ................. 477 over 220 decode steps
Queue wait mean / max (s) ....... 4.767 / 8.107
Peak VRAM alloc / reserved (MiB)  1208.4 / 1364.0
Outputs vs Act 0 ................ 3/5 baseline requests identical (greedy)
```

In batch 1, U2 kept three slots idle for most of 95 decode steps (216 idle slot-steps). In batch 2, U5 kept three U7 slots idle (246 idle slot-steps). By the time the last three U7s even started prefilling at `t = 8.64 s`, they had already waited **8.04–8.11 s** in the queue for ~0.5 s of actual work.

### Continuous batching (`runs/act2/continuous/run.log`, 2026-12-27)

```text
Total wall time ................. 5.15 s
Aggregate output tok/s .......... 80.07
Prefill / Decode / Total steps .. 15 / 97 / 112
Mean decode batch ............... 4.09 requests / decode step
Peak batch ...................... 15 slots
Slot utilization ................ 100.0 % (397 active / 397 slot-steps)
Idle slot-steps ................. 0 over 97 decode steps
Queue wait mean / max (s) ....... 0.236 / 0.524
Peak VRAM alloc / reserved (MiB)  1935.7 / 2384.0
Outputs vs Act 0 ................ 3/5 baseline requests identical (greedy)
```

All ten U7s were admitted between `t = 0.74 s` and `t = 1.12 s` — queued only for the preceding burst prefills — and decoded together alongside U1–U5 (peak batch **15 slots**). All 15 requests finished in **5.15 s** (vs **9.28 s**), cutting total GPU steps from **235** to **112**.

### Greedy output check vs Act 0

Both policies matched Act 0 on **3/5** baseline requests (`req-000-U1`, `req-002-U3`, `req-003-U4`). The two divergences were `req-001-U2` and `req-004-U5`:

- `req-001-U2`: Act 0 produced `"...never seen a book so old."` while both static and continuous produced `"...never seen a book as old as this one."`
- `req-004-U5`: Act 0 produced `"[Pause] The blacksmith's answer is not convincing."` while static and continuous produced `"[Pause] The blacksmith's answer is a bit cryptic..."`

The CPU tiny-model test and the CUDA spike confirmed that the left-padded `DynamicCache` merge, mask, `position_ids`, and `cache_position` math matches sequential decoding exactly; in bf16 on GPU, changing the batch shape changes tensor-core reduction order slightly, flipping a near-tie argmax token after which greedy decoding branches cleanly into another coherent continuation. Total output tokens differed slightly for the same reason (`403` in static vs `412` in continuous, because several U7s hit EOS earlier in static).

## 4. Root cause

Static batching wastes GPU capacity in two ways:

1. **Tail-latency stall inside a batch.** Because a batch cannot close until its slowest member finishes (`max_tokens = 96` for U2 and U5), every shorter request leaves behind an idle slot until the batch ends. Here **477 of 865 slot-steps (55.1 %)** were empty.
2. **Head-of-line queue blocking between batches.** Waiting requests cannot enter while any batch is running, even when 3 of 4 slots are idle. That pushed U7's queue wait up to **8.11 s** for ~0.5 s of generation.

## 5. The single change

`src/engine/batching_server.py` implements both policies on the same prefill and batched-decode helpers, backed by `src/engine/batch_cache.py` (left-padding and merging per-request `DynamicCache` tensors, dropping finished rows, and building `attention_mask`, `position_ids`, and `cache_position`).

The only change between `--policy static` and `--policy continuous` is **when requests enter and leave the running batch**:

- Static locks batch membership until the slowest row finishes.
- Continuous prefills due arrivals between decode ticks, appends the new row immediately, and compacts out finished rows after every decode tick.

## 6. Metrics

From `runs/act2/comparison.json` (`--seed 0`, 2026-12-27):

| Metric | Static | Continuous | Delta |
|---|---:|---:|---:|
| Wall time (s) | 9.28 | 5.15 | **-4.13** (1.80× faster) |
| Output tok/s | 43.44 | 80.07 | **+36.63** (1.84× higher) |
| Prefill steps | 15 | 15 | +0 |
| Decode steps | 220 | 97 | **-123** |
| Total GPU steps | 235 | 112 | **-123** |
| Mean decode batch (req/tick) | 1.76 | 4.09 | **+2.33** |
| Peak batch slots | 4 | 15 | +11 |
| Decode slot-steps | 865 | 397 | -468 |
| Idle slot-steps | 477 | 0 | **-477** |
| Slot utilization | 0.449 | 1.000 | **+0.551** |
| TTFT mean (s) | 0.073 | 0.070 | -0.003 |
| TTFT p95 (s) | 0.258 | 0.204 | -0.054 |
| TPOT mean (s) | 0.0398 | 0.0685 | +0.0287 |
| Latency mean (s)\* | 1.108 | 1.684 | +0.576 |
| Latency p50 (s)\* | 0.604 | 1.060 | +0.456 |
| Latency p95 (s)\* | 3.734 | 4.714 | +0.980 |
| Queue wait mean (s) | 4.767 | 0.236 | **-4.530** |
| Queue wait max (s) | 8.107 | 0.524 | **-7.583** |
| Peak VRAM allocated (MiB) | 1208.4 | 1935.7 | **+727.3** |
| Peak VRAM reserved (MiB) | 1364.0 | 2384.0 | **+1020.0** |

\* `latency_s` is measured from **admit** (`finished_at - submitted_at`), excluding queue wait. It rises slightly under continuous batching because each decode step runs a larger batch (up to 15 rows) and unchunked prefills interrupt active decodes (lifting mean TPOT from `0.0398 s` to `0.0685 s`). End-to-end time from **arrival** (`queue_s + latency_s`) drops dramatically for U7 because queue wait fell from `4.0–8.1 s` to `0.14–0.52 s`.

### Serving Inspector

```powershell
# replay with playback controls
.\.venv\Scripts\python.exe scripts\serve_dashboard.py --run-dir runs\act2\static
.\.venv\Scripts\python.exe scripts\serve_dashboard.py --run-dir runs\act2\continuous

# self-contained offline exports
.\.venv\Scripts\python.exe scripts\export_dashboard.py --run-dir runs\act2\static --out runs\act2\static\dashboard.html
.\.venv\Scripts\python.exe scripts\export_dashboard.py --run-dir runs\act2\continuous --out runs\act2\continuous\dashboard.html
```

Each telemetry tick now carries an optional `slots` field. The step waterfall renders a `used/slots` badge and dashed `idle slot` chips whenever `used < slots`:

- Static (`#t=2.20&u=U2`): HUD shows `ACTIVE 1 · QUEUED 11 · FINISHED 3/15`; waterfall shows `2/4 ... idle slot ×2` and `1/4 ... idle slot ×3` while U2 drains batch 1.
- Continuous (`#t=1.30&u=U7`): HUD shows `ACTIVE 15 · QUEUED 0 · FINISHED 0/15`; all 15 requests share step #18 (`15/15`).

## 7. New failures uncovered → next acts

Two new cracks appeared right in the Act 2 numbers:

1. **Unchunked prefills still stall decode (→ Act 3: Chunked Prefill).** Continuous batching still gives every due arrival an exclusive prefill tick before decoding continues. U3's 1,867-token prefill took `0.274 s` and U5's 1,395-token prefill took `0.173 s` — directly spiking TPOT for every active request (and lifting mean TPOT from `0.0398 s` to `0.0685 s`). Splitting long prefills into chunks lets decode rows keep advancing during big prompts.
2. **Left-padded batch KV wastes memory (→ Act 4: Paged KV Cache).** Peak VRAM allocated jumped **+727.3 MiB** (`1208.4 → 1935.7 MiB`, reserved `+1020.0 MiB`) even though the total real tokens across all 15 requests stayed tiny (~5k tokens ≈ 60 MiB of KV). Because `merge_caches` left-pads every row to the longest sequence in the batch (U3's `1,867+` tokens), all 14 shorter rows carry empty KV padding for the full width of the batch, and the attention workspace scales with that padded rectangle. Paged KV blocks remove both padding waste and contiguous reservations.
