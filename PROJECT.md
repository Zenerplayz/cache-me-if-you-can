# Cache Me If You Can — Mini LLM Serving Lab

## One-liner
A toy LLM inference server on Qwen2.5-0.5B and a 6 GB RTX 4050 that starts with a naive `model.generate()`-style loop, lets simulated chat users break it one realistic failure at a time, and fixes exactly one bottleneck per act — ending with a small serving engine that handles continuous batching, paged KV blocks, chunked prefill, preemption/offloading, and prefix sharing.

## Why this is worth building
Serving an LLM is not `generate()`. Real inference engines (vLLM, SGLang, TensorRT-LLM) exist because of scheduling, memory management, and queueing failures that only appear under concurrency. Instead of implementing all techniques up front, this lab is a **guided disaster tour**: every technique is introduced because a specific simulated user broke the server in a visible, measurable way.

The result is a project you can explain as a story: *this user did X, here is the log where it broke, here is why, here is the one change that fixed it, here is the metric before/after.*

## Working rules
1. **One fix per act.** Never add a later technique early — earn it with a failure first.
2. **Keep the naive path available.** Every act can be replayed side-by-side against the previous version.
3. **No vibes-based fixes.** Each fix must cite a metric, log line, trace, or memory reading.
4. **Record the wreckage.** Save logs, memory snapshots, timelines, and screenshots per act.
5. **Reproducible workloads.** Each scenario has a script/seed so anyone can replay the exact same crash.

## Model & hardware
- Model: `Qwen/Qwen2.5-0.5B` (bf16, ~1 GB weights).
- GPU: RTX 4050 Laptop, 6 GB VRAM.
- Because the model is tiny, memory pressure is induced honestly through longer histories, bigger prompts, more concurrent users, and an explicit KV budget cap where needed.

## The cast (user scenarios)
Each simulated user exists to break something different:

| User | Persona | Behavior | What it stresses |
|------|---------|----------|------------------|
| U1 | Quick Chatter | Short rapid messages, low max tokens | Scheduling overhead, many small steps |
| U2 | Novelist | Long replies, growing chat history | KV growth over time, memory lifetime |
| U3 | Prompt Bomber | Drops a huge prompt while others are decoding | Head-of-line blocking, prefill vs decode interference |
| U4 | RAG Reader | Large shared system prompt, many turns | Prefix duplication, TTFT, memory waste |
| U5 | Roleplayer | Very long conversation, never ends | KV pool exhaustion, context growth |
| U6 | Slow Typer / Slow Reader | Client reads output slowly / pauses | Backpressure, holding KV too long |
| U7 | Burst Crowd | 10+ requests arrive at the same instant | Admission control, queueing, batching |
| U8 | Prefix Twin | Same system prompt/few-shot as another user | Prefix sharing opportunity |
| U9 | Rage Quitter | Cancels mid-generation | Cleanup, freeing partially built KV |
| U10 | Memory Hog | Max tokens + long prompt + long history | Worst-case allocation, preemption |
| U11 | Reconnector | Drops and resumes/replays a turn | Cache reuse, idempotency, eviction policy |
| U12 | Retry Storm | Retries timed-out requests repeatedly | Deduplication, fairness, queue policy |

Start small (U1–U5 as the original scenario), then pull in more of the cast as later acts need them.

## The acts

### Act 0 — Innocent baseline
- **Scenario:** U1–U4 chat with different histories while U5 sends a long prompt. Naive loop, one request at a time, no batching, no pool.
- **Expected normal:** It works for a while.
- **Observe:** Throughput is poor, GPU sits mostly idle or reserved memory balloons, and timing is wildly unfair.
- **Deliverable:** Baseline script + metrics table (TTFT, TPOT, throughput, peak VRAM).

### Act 1 — The Out-of-Memory crash
- **Scenario:** Add U5/U10 (long history + long prompt + max tokens) or more concurrent users.
- **What breaks:** CUDA OOM; process enters sticky-error state, later unrelated calls fail too.
- **Diagnosis:** Show reserved vs used VRAM, why contiguous per-request KV over-reserves, and why restarting the process is required after a sticky error.
- **Fix:** None yet (or only a memory budget estimate + clear error). The point is to understand and reproduce it.
- **Next crack:** Users' decode streams stall each other, and GPU utilization is bad.

### Act 2 — Continuous batching
- **Scenario:** U7 burst arrives; U1–U5 have very different output lengths and arrival times.
- **What breaks:** Static batching waits for the slowest request; GPUs idle between batches; new users wait forever behind long ones.
- **Diagnosis:** Timeline showing empty batch slots and queue wait time.
- **Fix:** Continuous batching — add/remove requests at every decode step.
- **Metric win:** Throughput and average latency improve; GPU utilization rises.
- **Next crack:** Memory still grows until OOM again; U3's long prompt freezes everyone.

### Act 3 — Chunked prefill
- **Scenario:** U3 (Prompt Bomber) sends a very long prompt while U1–U5 are mid-decode.
- **What breaks:** One giant prefill monopolizes the step; other users' token stream pauses (spikes in TPOT / inter-token latency).
- **Diagnosis:** Per-step token timeline showing the prefill spike and decode stall.
- **Fix:** Chunked prefill — split U3's prompt into chunks and interleave with decode steps.
- **Metric win:** Decode latency stays flat during long prefills; U3 finishes a bit later but no one starves.
- **Next crack:** Fragmentation and over-reservation: free VRAM exists but can't fit a new contiguous KV reservation.

### Act 4 — Paged KV cache (PagedAttention-style)
- **Scenario:** Mix of long and short users with arrivals/completions at arbitrary times, plus a hard KV budget.
- **What breaks:** Contiguous per-request reservations waste/fragment memory; admission rejects requests even though usable blocks remain.
- **Diagnosis:** Block/reservation accounting showing internal/external fragmentation; memory map visualization.
- **Fix:** Fixed-size KV blocks per layer + per-request block table; allocate lazily, free per block on completion/cancel (U9).
- **Metric win:** Higher admitted concurrency under the same budget; no fragmentation waste; memory becomes countable in blocks.
- **Next crack:** The KV pool genuinely fills because all histories are alive — now what?

### Act 5 — Preemption and offloading
- **Scenario:** U5 and U10 grow histories until the KV pool is full while U1–U4 are still decoding.
- **What breaks:** Pool exhaustion; naive policy crashes or rejects everyone.
- **Diagnosis:** Show block utilization, request priorities/state, and how much KV each victim holds.
- **Fix:** Preemption — pick a victim and either swap its KV blocks to CPU RAM or discard and recompute later; resume transparently without wrong tokens. Compare recompute vs CPU swap.
- **Metric win:** Workload completes with no OOM and no dropped tokens; latency degrades gracefully instead of crashing.
- **Next crack:** Expensive re-prefill of shared long system prompts hurts TTFT; duplicates waste blocks.

### Act 6 — Prefix/radix cache (RadixAttention-style)
- **Scenario:** U4, U8, and U11 share a long system prompt or conversation prefix.
- **What breaks:** Each request stores identical prefix KV blocks; TTFT pays full prefill every time; memory duplicates.
- **Diagnosis:** Prefix overlap analysis + cache hit/miss stats.
- **Fix:** Prefix tree (radix) over KV blocks; new requests reuse matching prefix blocks and only prefill the suffix.
- **Metric win:** TTFT drops sharply on prefix hits; KV block usage drops; eviction policy (LRU) demonstrated.
- **Next crack:** Slow clients/backpressure, burst admission, and fairness under overload.

### Act 7 — Admission control, queueing, and fairness
- **Scenario:** U6 slow reader holds resources; U7 burst and U12 retry storm overload admission.
- **What breaks:** Queue grows unbounded, head-of-line fairness worsens, memory/Latency collapse.
- **Diagnosis:** Queue depth, wait time, per-user latency percentiles, admission events.
- **Fix:** Bounded queue + admission rules (e.g., reject/shed/estimate KV cost before admitting), fair scheduling, cancel/cleanup paths (U9).
- **Metric win:** Stable p95 latency under overload instead of a cliff; predictable failure modes.
- **Finale:** Replay every act side-by-side and demo the full cast with live metrics and a KV-block visualization.

## Success criteria
- Reproduce each failure above with logs/metrics before implementing its fix.
- Each act shows at least one measurable before/after improvement.
- Full 5-user story (extended cast) completes on 6 GB without OOM once Acts 2–5 exist.
- Ungraceful OOM is replaced by visible, explained behavior: delays, preemption, or admission rejection.
- A reader can follow the act-by-act narrative and learn why each real serving technique exists.

## Non-goals
- Production-grade throughput or matching vLLM/SGLang numbers.
- Training/fine-tuning, multi-GPU, distributed serving.
- Supporting many models — one small model keeps memory experiments repeatable.

## Suggested layout
- `src/engine/` — request/scheduler, KV block pool, model runner, prefix cache (built up across acts).
- `scripts/` — one runnable scenario per act (`act0_baseline.py`, `act1_oom.py`, ...).
- `notebooks/` — investigations and visualizations for each act.
- `docs/acts/` — write-up template per act: scenario, trace, diagnosis, fix, before/after metrics, next crack.
- `tests/` — block table/refcount, scheduler state transitions, prefix match correctness.
- `PROJECT.md` — this document, evolving as the story sharpens.
- `app.py` — existing Streamlit KV parity/timing demo; can later become a demo viewer for the engine.

## Per-act notebook template (what makes it explainable)
For each act, capture:
1. **Scenario & script command**
2. **What we expected**
3. **What actually broke** (log/trace snippet)
4. **Root cause** (one paragraph)
5. **The single change** (diff/PR reference)
6. **Before/after metrics table + timeline chart**
7. **New failure uncovered → next act**
