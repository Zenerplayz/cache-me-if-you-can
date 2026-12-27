# Serving Inspector — Dashboard Design

The dashboard shows the exact serving state of every simulated user at any instant. It is
interpretability-first: no mascots or metaphors, every number is literal, and every visual
element maps 1:1 to an engine event. Fun comes from live motion (running token streams,
moving timeline), not from hiding data behind a theme.

## Design rules

1. Each user is always in exactly one canonical state, shown as **text badge + icon + color +
   pattern** (never color alone).
2. Identity (user color and name) is separate from state styling.
3. Exact numbers sit next to every visual: `18/24 tok`, `wait 1.20 s`, `4/8 blocks`.
4. One event log drives every panel (HUD, cards, timeline, waterfall, event stream), so views
   cannot disagree.
5. Motion only means "running": bouncing dots while decoding, sweeping bar while prefilling.
   Everything is readable as a still screenshot. `prefers-reduced-motion` disables animation.
6. The scheduler's decision per GPU tick is visible in the **step waterfall**, not inferred.

## Canonical request states

| State | Badge | Icon | Visual | Key fields |
|---|---|---|---|---|
| `QUEUED` | gray | hourglass | hatched timeline span, wait timer | queue position, wait s, prompt size |
| `PREFILL` | yellow | gear/arrow | moving prefill bar | prompt tokens, KV blocks owned |
| `DECODE` | green | play dots | bouncing 3 dots, growing token strip | output n/max, TTFT, TPOT, live text |
| `PREEMPTED_SWAPPED` | purple | pause | dashed border, "KV on CPU: n blocks" | victim reason, retained blocks |
| `PREEMPTED_RECOMPUTE` | amber | pause | dashed border, "KV discarded" | recompute cost estimate |
| `FINISHED` | teal | check | dimmed card, finish summary | finish reason, tokens, TTFT, TPOT, latency |
| `FAILED` | red | warning | red timeline stop marker, "OOM during prefill" | failure phase, CUDA error, allocator at OOM, KV never allocated / lost |
| `CANCELLED` | red | x | puff/fade, "freed n blocks at t" | cancel time |
| `REJECTED` | dark red | ban | stays in recent exits | rejection reason |

Transitions are produced by events: `ARRIVE -> QUEUED`, `ADMIT -> PREFILL`,
`FIRST_TOKEN -> DECODE`, `FINISH -> FINISHED`, `OOM -> FAILED`, `CANCEL -> CANCELLED`,
`REJECT -> REJECTED`, `PREEMPT -> PREEMPTED_*`, `RESUME/SWAP_IN -> DECODE`.

`FAILED` (Act 1) is sticky: the request never reaches FINISH, and `CUDA_PROBE` / `RECOVERY`
events do not change its state — they annotate the run. A run whose event log contains an
`OOM` event shows **CRASHED** as its mode badge (`CRASHED` after the live log closes, and
`REPLAY · CRASHED` in replay/export).

## Screen layout

```text
┌────────────────────────────────────────────────────────────────────────────────────┐
│ SERVING INSPECTOR · Act N · LIVE/REPLAY     [pause] [step] [speed] [scrub ───────] │
│ Active 3 │ Queued 4 │ Preempted 1 │ Done 2/10 │ KV pool 41/64 64% │ 184 tok/s      │
│ VRAM alloc 3.10 / reserved 3.40 / total 6.00 GiB  ▓▓▓▓▓▓░░░░ 51%                   │
├──────────────────────────────────────────────┬─────────────────────────────────────┤
│ USERS — one live card per arrived user       │ INSPECTOR — pinned user             │
│ state badge, token progress, TTFT/TPOT,      │ request ids, exact metrics, KV      │
│ queue position, live text, KV blocks         │ blocks, prompt/output, token gaps,  │
│                                              │ per-user event history              │
├──────────────────────────────────────────────┤                                     │
│ REQUEST TIMELINE (per-user lanes, now line)  │                                     │
│ ░ queued  ▓ prefill  Δ decode ticks  ├ finish │                                     │
├──────────────────────────────────────────────┼─────────────────────────────────────┤
│ STEP WATERFALL — what ran in each GPU tick   │ TELEMETRY — live sparklines         │
│ #418 46.1 ms  U1 prefill(46 tok)             │ step_ms, batch, queue depth,        │
│ #419 44.3 ms  U1 decode(1 tok)               │ VRAM alloc/reserved, tokens/s       │
├──────────────────────────────────────────────┴─────────────────────────────────────┤
│ EVENT STREAM — tail, filter by type/user, click a row to pin that user            │
└────────────────────────────────────────────────────────────────────────────────────┘
```

Panels:

- **HUD**: active/queued/preempted/done counts, KV pool blocks + %, VRAM allocated/reserved/
  total (scaled to the allocator cap when one is active — the meta line shows `VRAM cap 60%` —
  plus `in flight at crash` / `waiting at crash` notes and an `OOM` marker), throughput,
  clock, act badge, mode (`LIVE`, `REPLAY`, `CRASHED`), playback controls (replay only).
- **Users**: cards stay in canonical user order; click pins the inspector. Cards persist
  through FINISHED/FAILED/CANCELLED so before/after comparisons are easy. A FAILED card shows
  the failure phase, allocator snapshot, and "KV never allocated" / "KV cache lost"; the
  crashed request is pinned by default (FAILED ranks above active, preempted, queued, and
  terminal requests).
- **Inspector**: exact metrics, prompt preview, live output text, per-token gap sparkline,
  KV block count, peak VRAM from FINISH, per-user event log; for FAILED requests a Failure
  phase, Allocator at OOM, and CUDA error row.
- **Request timeline**: SVG lanes per user: queued hatch from arrival to admit, prefill block
  from admit to first token (split per chunk from Act 3), decode as one tick per token at its
  real timestamp, preempt spans (Act 5), finish marker (red and thicker for FAILED), live
  now-line. Prefill blocks are drawn with a 5 px minimum width (tooltip keeps exact
  start/end/duration) because a 0.1 s prefill is only ~4 px wide on a 25 s axis. Live mode
  polls every 60 ms so short PREFILL states are not skipped.
- **Step waterfall**: newest ticks at the bottom; each row is one model forward pass and lists
  `[user phase(tokens)]` entries plus total step ms. When a tick includes `slots` (Act 2+),
  a `used/slots` badge appears before the chips and dashed `idle slot` chips mark empty
  batch capacity. This is where static batching's idle slots, continuous batching (multiple
  decodes), chunked prefill (chunk + decodes in one tick) and preemption become directly
  visible.
- **Telemetry**: sparklines over ticks: step ms, batch size, queue depth, VRAM allocated vs
  reserved, output tokens/s; KV block counters (used/free/shared/cached) from Act 4. The
  VRAM chart draws a dashed budget line when `vram.limit` is present and a red marker at the
  OOM instant.
- **Event stream**: chronological tail with literal types, filters, follow-tail toggle,
  click-to-pin.

## Engine event schema

`src/engine/events.py` exposes `EventLog`: in-memory ring buffers, subscribers for live mode,
and JSONL files `runs/actN/events.jsonl` + `telemetry.jsonl`. `t` is seconds since run start;
`seq` is monotonic per stream.

```json
{"seq": 42, "t": 12.340, "step": 418, "type": "PREFILL_CHUNK",
 "request_id": "req-002-U3", "user_id": "U3",
 "data": {"chunk": 2, "chunks_total": 8, "chunk_tokens": 256, "blocks": 24}}
```

| Event | Emitted when | Data (Act 0 subset unless noted) |
|---|---|---|
| `ARRIVE` | request enters the workload (may be future-timed) | `arrival_s, prompt_preview, prompt_chars, max_tokens` |
| `ADMIT` | server starts handling the request | `max_tokens` |
| `PREFILL` | prompt tokenized, prefill begins | `prompt_tokens` |
| `PREFILL_CHUNK` | Act 3+ chunked prefill | `chunk, chunks_total, chunk_tokens, blocks` |
| `FIRST_TOKEN` | first token emitted (prefill done) | `index=1, piece` |
| `DECODE` | each later token | `index, piece` |
| `PREEMPT` | Act 5 victim selected | `mode=swapped|recompute, blocks, reason` |
| `SWAP_OUT` / `SWAP_IN` | Act 5 CPU swap | `blocks` |
| `RECOMPUTE` / `RESUME` | Act 5 resume | - |
| `CANCEL` | client disconnects | `freed_blocks` |
| `REJECT` | Act 7 admission refuses | `reason, queue_depth` |
| `KV_ALLOC` / `KV_FREE` | Act 4 block manager | `blocks, used, total` |
| `PREFIX_HIT` / `PREFIX_EVICT` | Act 6 radix cache | `matched_blocks, refcount, evicted` |
| `FINISH` | request ends | `finish_reason, prompt_tokens, output_tokens, ttft_s, tpot_s, latency_s, peak_allocated_mb, peak_reserved_mb, text` |
| `OOM` | Act 1 allocation fails; request goes FAILED | `phase, error, prompt_tokens, kv_bytes_per_token, prompt_kv_mb, allocated_mb, reserved_mb, free_mb, limit_mb, total_mb, weights_mb, held_requests, held_tokens, held_kv_mb, freed_requests, freed_tokens, freed_kv_mb, vram_fraction` |
| `CUDA_PROBE` | Act 1 diagnostics after the OOM | `name, ok, detail, t, allocated_mb, reserved_mb, free_mb` |
| `RECOVERY` | Act 1 diagnostic sequence ends | `context_ok, engine_state_lost, naive_server_action, restart_required, freed_requests, freed_tokens, freed_kv_mb, message` |

### Telemetry record (one per GPU tick)

```json
{"seq": 4200, "t": 12.39, "step": 419,
 "ran": [{"request_id": "req-000-U1", "user_id": "U1", "phase": "decode", "tokens": 1},
         {"request_id": "req-002-U3", "user_id": "U3", "phase": "prefill", "tokens": 256}],
 "step_ms": 47.2,
 "vram": {"allocated": 3250585600, "reserved": 3565158400, "total": 6442450944}}
```

`vram.limit` is present when an allocator cap is active (Act 1; bytes). `slots` is an optional
integer (Act 2+) giving batch slot capacity for the tick so the waterfall can display
`used/slots` and idle slots. Later acts add `kv: {used, total, shared, cached}` and
`preemptions`. Active/queued counts, batch size, queue depth and throughput are derived
client-side from events + ticks.

## Architecture (option A: no UI framework)

```text
Engine process                    Browser (vanilla HTML/CSS/JS, offline-capable)
┌──────────────┐   JSONL files    ┌────────────────────────────────────────────┐
│ EventLog ────┼─► runs/actN/ ────►│ reducer: events+ticks@clock -> view state  │
│  ring buffer │                  │ render: HUD, cards, SVG timeline, waterfall│
└──────┬───────┘                  │         sparklines, inspector, event stream│
       │ snapshot(after seq)      └──────────────▲─────────────────────────────┘
       ▼                                         │ poll /api/live or load /api/run
src/dashboard/server.py (stdlib ThreadingHTTPServer, zero deps)
  ▲ scripts/serve_dashboard.py (replay CLI)  ▲ Act scripts --dashboard (live)
```

- **Live**: engine run starts the server in a daemon thread; browser polls `/api/live` every
  60 ms for new events/ticks and uses server elapsed time as the playback clock. When the
  engine closes the log, the final poll carries `closed: true` and the dashboard freezes on
  the complete trace (if the log contains an `OOM` event, it shows the `CRASHED` badge). The
  timeline axis expands as the run grows. `#u=...` hash pinning applies to replay and exports;
  live mode pins the crashed request automatically.
- **Replay**: server serves saved `runs/actN/` files via `/api/run`; browser clock is
  controllable (play/pause/step/speed/scrub). Same reducer and renderer. The axis snaps to
  nice round step sizes, and the URL hash supports deep links, e.g.
  `#t=6.2` (frozen at 6.2 s) or `#t=6.2&u=U4` (frozen with U4 pinned in the inspector).
- **Offline export**: `scripts/export_dashboard.py` inlines CSS, JS, and the run payload into
  one self-contained HTML file usable in docs and screenshots; it supports the same hash deep
  links.

## Files

- `dashboard/index.html`, `dashboard/styles.css`, `dashboard/app.js` — front-end (no deps,
  no build step; SVG charts hand-drawn in JS).
- `src/dashboard/server.py` — HTTP server, `/api/live`, `/api/run`, payload builder.
- `scripts/serve_dashboard.py` — replay server CLI.
- `scripts/export_dashboard.py` — self-contained HTML exporter.
- `scripts/act1_oom.py` — Act 1 run script; emits `OOM` / `CUDA_PROBE` / `RECOVERY` and
  supports `--dashboard` (the server stays open after the crash; Ctrl+C to stop).
- `scripts/act2_batching.py` — Act 2 run script; runs `static`, `continuous`, or `both`,
  emits tick `slots`, and supports `--dashboard` for single-policy runs.
- `scripts/act3_chunked.py` — Act 3 run script; runs `full`, `chunked`, or `both`,
  emits `PREFILL_CHUNK` events, and supports `--dashboard` for single-mode runs.
- `scripts/act4_paged.py` — Act 4 run script; runs `contiguous`, `paged`, or `both`,
  emits `KV_ALLOC` / `KV_FREE` events and live `kv` ticks.
- `scripts/act5_preempt.py` — Act 5 run script; runs `recompute`, `swap`, or `both`,
  emits `PREEMPT` / `SWAP_OUT` / `SWAP_IN` / `RECOMPUTE` / `RESUME` events.
- `scripts/act6_prefix.py` — Act 6 run script; runs `none`, `radix`, or `both`,
  emits `PREFIX_HIT` / `PREFIX_EVICT` events and `shared` / `cached` block counts.
- `scripts/act7_admission.py` — Act 7 run script; runs `open`, `guarded`, or `both`,
  emits `REJECT` / `CANCEL` / `KV_FREE` events.
- `src/engine/events.py` — `EventLog` used by runner and scripts.
- `tests/test_events.py`, `tests/test_dashboard.py` — event log, payload, server, live and
  export tests.

## Commands

```powershell
# replay an existing run (opens browser)
.\.venv\Scripts\python.exe scripts\serve_dashboard.py --run-dir runs\act0

# run Act 0 with the live dashboard (Ctrl+C to stop after completion)
.\.venv\Scripts\python.exe scripts\act0_baseline.py --dashboard

# offline single-file export
.\.venv\Scripts\python.exe scripts\export_dashboard.py --run-dir runs\act0 --out runs\act0\dashboard.html

# Act 1 — live dashboard, replay, and export (deep link to the OOM: #t=22.9&u=U10)
.\.venv\Scripts\python.exe scripts\act1_oom.py --seed 0 --dashboard
.\.venv\Scripts\python.exe scripts\serve_dashboard.py --run-dir runs\act1
.\.venv\Scripts\python.exe scripts\export_dashboard.py --run-dir runs\act1 --out runs\act1\dashboard.html

# Act 2 — static vs continuous batching, replay, and export
.\.venv\Scripts\python.exe scripts\act2_batching.py --seed 0
.\.venv\Scripts\python.exe scripts\act2_batching.py --policy continuous --seed 0 --dashboard
.\.venv\Scripts\python.exe scripts\serve_dashboard.py --run-dir runs\act2\static
.\.venv\Scripts\python.exe scripts\serve_dashboard.py --run-dir runs\act2\continuous
.\.venv\Scripts\python.exe scripts\export_dashboard.py --run-dir runs\act2\static --out runs\act2\static\dashboard.html
.\.venv\Scripts\python.exe scripts\export_dashboard.py --run-dir runs\act2\continuous --out runs\act2\continuous\dashboard.html
```

## Rollout by act

- **v0 (Act 0)**: events + telemetry, live/replay dashboard, users, timeline, waterfall,
  telemetry, event stream, inspector. KV pool shown as "n/a until Act 4".
- **Act 1 (done)**: allocator budget on the VRAM chart, `OOM` / `CUDA_PROBE` / `RECOVERY`
  events, `FAILED` request state, `CRASHED` badge, crash HUD notes, auto-pin of the failed
  request. OOM is a Python allocator error, not a poisoned CUDA context (see
  [`docs/acts/act1_oom.md`](acts/act1_oom.md)).
- **Act 2 (done)**: policy shown in the header meta line; optional `slots` field on ticks;
  waterfall displays `used/slots` badges and dashed `idle slot` chips so static batching's
  477 idle slot-steps contrast directly with continuous batching's multi-request decode ticks
  (see [`docs/acts/act2_batching.md`](acts/act2_batching.md)).
- **Act 3 (done)**: `PREFILL_CHUNK` segments on the timeline and header meta `chunk 256 tok` /
  `full prefill` so the interleaved 256-token prefill chunks and steady green decode ticks
  are directly visible (see [`docs/acts/act3_chunked.md`](acts/act3_chunked.md)).
- **Act 4 (done)**: live HUD **KV pool** meter (`used/total` blocks and %), **KV Block Pool**
  physical block matrix (colored per owner, free blocks in dark charcoal, click-to-pin),
  **KV blocks used** telemetry sparkline, `KV_ALLOC` / `KV_FREE` event stream badges, and
  header meta `paged KV (B=16, 512 blk)` / `contiguous padded KV` (see
  [`docs/acts/act4_paged.md`](acts/act4_paged.md)).
- **Act 5 (done)**: `SWAPPED` / `RECOMPUTE` states, live HUD **PREEMPTED** counter,
  `PREEMPT` / `SWAP_OUT` / `SWAP_IN` / `RECOMPUTE` / `RESUME` events, and header meta
  `preempt=swap|recompute` (see [`docs/acts/act5_preempt.md`](acts/act5_preempt.md)).
- **Act 6 (done)**: `PREFIX_HIT` / `PREFIX_EVICT` events, `shared` / `cached` telemetry
  counters, and shared prefix blocks preserved in the **KV Block Pool** grid (see
  [`docs/acts/act6_prefix.md`](acts/act6_prefix.md)).
- **Act 7 (done)**: `REJECTED` (`user_rate_limit` / `queue_full` / `exceeds_kv_budget`) and
  `CANCELLED` (`freed_blocks`) cards, events, and bounded queue behavior (see
  [`docs/acts/act7_admission.md`](acts/act7_admission.md)).
