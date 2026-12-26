# Act 3 — Chunked Prefill

## 1. Scenario & script command

Act 3 isolates **prefill vs decode interference** on top of continuous batching. Four baseline users (`U1`, `U2`, `U4`, `U5`) arrive at `0.0–0.3 s` with long enough `max_tokens` (`64–96`) that all four are actively decoding when a **6,295-token U3 Prompt Bomber** (160 field reports) arrives at `t = 0.80 s`.

Both modes share continuous batched decode (`src/engine/chunked_server.py`). The single knob is `chunk_size`:

- **Before (`--mode full`, `chunk_size=None`)**: when U3 arrives, its entire 6,295-token prompt runs in one exclusive forward pass before any active decode resumes.
- **After (`--mode chunked`, `chunk_size=256`)**: U3's prompt is split into `256`-token chunks; after **every single chunk**, the server runs one batched decode tick so active users keep receiving tokens.

```powershell
# run both modes back-to-back and print the before/after comparison table
.\.venv\Scripts\python.exe scripts\act3_chunked.py --seed 0

# run a single mode with the live Serving Inspector (Ctrl+C to stop)
.\.venv\Scripts\python.exe scripts\act3_chunked.py --mode chunked --seed 0 --dashboard
```

Options: `--mode full|chunked|both` (default `both`), `--chunk-size 256`, `--bomb-docs 160`, `--bomb-arrival-s 0.8`, `--seed 0`, `--out`, `--dashboard`, `--dashboard-port 8765`, `--no-open`.

## 2. What we expected

- In `full` mode, U3's 6,295-token prefill monopolizes the GPU for ~0.5 s, creating a sharp spike in **max prefill step** and **inter-token latency (ITL p99/max)** for every user mid-decode.
- In `chunked` mode, breaking the prompt into 256-token slices flattens the step time and cuts the ITL spike dramatically, at the honest cost of a longer **TTFT for U3** (and slightly higher total wall time from kernel-launch overhead and smaller interleaved steps).

## 3. What actually happened

Run on 2026-12-27 (`--seed 0`, `Qwen/Qwen2.5-0.5B` bf16, RTX 4050 Laptop 6 GiB):

- **`full` (`runs/act3/full/run.log`)**: U3's 6,295-token prefill executed as one `467.6 ms` forward pass (`TTFT 0.486 s`), stalling `U1`, `U2`, `U4`, and `U5` and driving their **ITL p99 / max to `0.5539 s`**. Total wall time: `5.92 s` (`51.52 tok/s`).
- **`chunked` (`runs/act3/chunked/run.log`)**: the server ran `36` prefill chunks (max step **`78.3 ms`**) interleaved with `105` decode steps (max step **`73.7 ms`**). Active users kept receiving tokens throughout U3's prefill, dropping **ITL p99 / max from `0.5539 s` to `0.1289 / 0.1293 s`** (**4.3× smoother**). The tradeoff: U3's TTFT rose from `0.486 s` to `2.641 s`, and wall time went from `5.92 s` to `6.91 s`.
- **Outputs**: exact greedy equivalence passed on the CPU tiny-model test (`tests/test_chunked_server.py`). On GPU in bf16, `chunked` matched `full` on **4/5** requests.

## 4. Root cause

Long prompt prefill is compute-heavy and, without chunking, is treated as an indivisible step. Under continuous batching, giving an incoming prompt an exclusive prefill pass turns one user's arrival into a visible pause for **every** active user on the server.

## 5. The single change

`src/engine/chunked_server.py` slices `input_ids[:, start:end]` into `chunk_size`-token chunks using the same `DynamicCache` (so RoPE positions and causal masking stay exact), emits `PREFILL_CHUNK` events per slice, and runs one batched decode tick immediately after each chunk before advancing the prompt.

## 6. Metrics

From `runs/act3/comparison.json` (`--seed 0`, `chunk_size=256`, 2026-12-27):

| Metric | Full prefill | Chunked (256 tok) | Delta |
|---|---:|---:|---:|
| Wall time (s) | 5.92 | 6.91 | +0.99 |
| Output tok/s | 51.52 | 44.15 | -7.37 |
| Prefill steps / chunks | 5 | 36 | +31 |
| Decode steps | 96 | 105 | +9 |
| Total GPU steps | 101 | 141 | +40 |
| Max prefill step (ms) | 467.6 | 78.3 | **-389.2** (6.0× smaller) |
| Max decode step (ms) | 125.6 | 73.7 | **-51.9** |
| ITL mean (s) | 0.0613 | 0.0694 | +0.0081 |
| ITL p50 (s) | 0.0489 | 0.0621 | +0.0132 |
| ITL p95 (s) | 0.0808 | 0.1161 | +0.0353 |
| ITL p99 (s) | 0.5539 | 0.1289 | **-0.4250** (4.3× smoother) |
| ITL max (s) | 0.5539 | 0.1293 | **-0.4246** (4.3× smoother) |
| U3 TTFT (s) | 0.486 | 2.641 | +2.154 |
| TTFT mean (s) | 0.169 | 0.748 | +0.579 |
| TPOT mean (s) | 0.0615 | 0.0705 | +0.0090 |
| Peak VRAM allocated (MiB) | 1920.1 | 1917.7 | -2.4 |
| Peak VRAM reserved (MiB) | 2170.0 | 2180.0 | +10.0 |

### Serving Inspector

```powershell
# replay with playback controls
.\.venv\Scripts\python.exe scripts\serve_dashboard.py --run-dir runs\act3\full
.\.venv\Scripts\python.exe scripts\serve_dashboard.py --run-dir runs\act3\chunked

# self-contained offline exports
.\.venv\Scripts\python.exe scripts\export_dashboard.py --run-dir runs\act3\full --out runs\act3\full\dashboard.html
.\.venv\Scripts\python.exe scripts\export_dashboard.py --run-dir runs\act3\chunked --out runs\act3\chunked\dashboard.html
```

In the chunked replay, the timeline renders each `PREFILL_CHUNK` slice along U3's lane while `U1`, `U2`, `U4`, and `U5` keep emitting steady green decode ticks, and the step waterfall alternates `U3 prefill(256 tok)` with `U1 U2 U4 U5 decode(1 tok)`.

## 7. Next failure → Act 4 (Paged KV Cache)

Chunked prefill flattened latency spikes, **not memory usage**: peak VRAM stayed at **~1,920 MiB** in both modes (almost double Act 2 static batching's `1,208 MiB`). The server still forces every short request into a left-padded rectangle as wide as the longest prompt (`6,295` tokens here!) and copies the whole tensor with `torch.cat` whenever a request joins or leaves. **Act 4 — Paged KV Cache** replaces contiguous padded buffers with fixed-size KV blocks and per-request block tables.
