# Act 7 — Admission Control, Queueing & Fairness

## 1. Scenario & script command

Even with continuous batching, chunked prefill, paged KV blocks, preemption, and prefix caching, an open server can still be overwhelmed at the front door by **unbounded queues, zombie cancellations (`U9`), and retry storms (`U12`)**.

Act 7 runs a 13-request overload workload (`U1`, `U6` Slow Reader, `U9` Rage Quitter with `cancel_after_tokens=4`, an `8× U12` Retry Storm arriving at `0.15..0.43 s`, followed by well-behaved `U1` and `U4` arriving at `0.52..0.57 s`) against `AdmissionServer` (`max_active=3`, `256 × 16` `BlockPool`):

- **`--mode open`**: unbounded FIFO queue, ignores `U9` cancellation (runs zombie requests to `eos`/`max_tokens`), and admits blindly without per-user caps.
- **`--mode guarded`**: bounded queue (`max_queue_depth=4`), per-user queue cap (`max_per_user_queue=2`), and KV budget check (`REJECT` fast-fail on overload), immediate `CANCEL` cleanup freeing `U9`'s blocks, and fair least-served-user scheduling from the queue.

```powershell
# run both modes back-to-back and print the before/after comparison table
.\.venv\Scripts\python.exe app.py --act 7 --seed 0

# run guarded mode with the live Serving Inspector (Ctrl+C to stop)
.\.venv\Scripts\python.exe app.py --act 7 --mode guarded --dashboard
```

Options: `--mode open|guarded|both` (default `both`), `--storm 8`, `--max-queue-depth 4`, `--max-per-user-queue 2`, `--block-size 16`, `--total-blocks 256`, `--seed 0`, `--out`, `--dashboard`, `--dashboard-port 8765`, `--no-open`.

## 2. What we expected

In `open` mode, `U9` wastes GPU steps until `eos`, all 8 `U12`s pile up in the FIFO queue (`peak_queue_depth = 10`), and late `U1` / `U4` requests starve at the back of the line. In `guarded` mode, `U9` should cancel after 4 tokens and free its `28` blocks, excess `U12` retries should fail fast (`REJECT`), and `U1` / `U4` should get fair service with dramatically lower queue wait.

## 3. What actually happened

Run on 2026-12-27 (`--seed 0`, `Qwen/Qwen2.5-0.5B` bf16, RTX 4050 Laptop 6 GiB):

- **Peak queue depth:** `10` → **`3`** (`-7`).
- **Fast-fail rejections (`REJECT`):** `0` → **`6`** (excess `U12` retries rejected immediately at arrival with `user_rate_limit` / `queue_full`).
- **Immediate cancellation (`CANCEL`):** `U9` stopped after **`4` tokens** at `0.294 s` (instead of running `20` zombie tokens until `1.891 s`) and immediately freed its KV blocks.
- **Non-storm user wait (`U1`, `U4`, `U6`, `U9`):** `2.736 s` → **`0.869 s`** (**3.1× faster** — late `U4` dropped from **`7.87 s` wait down to `1.87 s`**).
- **Queue wait mean / p95:** `3.277 / 6.605 s` → **`1.004 / 2.407 s`** (**2.7× lower p95 wait**).
- **Total GPU steps / Wall time:** `133` (`9.68 s`) → **`61` (`4.80 s`)** (**2.0× faster**).

## 4. Metrics

From `runs/act7/comparison.json` (`--seed 0`, `max_queue_depth=4`, `max_per_user_queue=2`, 2026-12-27):

| Metric | Open FIFO | Guarded + Fair | Delta |
|---|---:|---:|---:|
| Admitted / Completed | 13 / 13 | 7 / 6 | -6 / -7 |
| Cancelled (`U9` freed) | 0 | 1 | **+1** |
| Rejected (fast-fail) | 0 | 6 | **+6** |
| Peak queue depth | 10 | 3 | **-7** |
| Total GPU steps | 133 | 61 | **-72** |
| Queue wait mean / p95 (s) | 3.277 / 6.605 | 1.004 / 2.407 | **-2.273 / -4.198** |
| Non-storm wait mean (s) | 2.736 | 0.869 | **-1.867** |
| Latency mean / p95 (s) | 2.083 / 2.569 | 1.969 / 2.513 | -0.114 / -0.057 |
| Wall time (s) | 9.68 | 4.80 | **-4.89** |

## 5. Serving Inspector

```powershell
# replay with playback controls
.\.venv\Scripts\python.exe app.py --replay runs\act7\open
.\.venv\Scripts\python.exe app.py --replay runs\act7\guarded
```

In the `guarded` replay (`#t=1.20&u=U9`), `U9` shows `✕ CANCELLED` with `freed 28 blk`, the six excess `U12` requests show `⛔ REJECTED` (`user_rate_limit` / `queue_full`), and `U1` / `U4` jump ahead of queued `U12` retries cleanly.
