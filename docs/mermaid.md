# Cache Me If You Can — System Design (Beginner-Friendly)

> **How to read this file:** each box is a piece of the system. Arrows show what talks to what. The **Act N** tag tells you *when* that piece gets built — we only add a piece after a simulated user breaks the server without it.
>
> **Golden rule:** one act = one reproducible failure + one fix + one before/after metric.

---

## 1. The whole lab in one picture

Read it top to bottom: a simulated user sends a message, the engine turns it into tokens, and every step leaves behind evidence.

```mermaid
flowchart TD
    subgraph CLIENTS["A. Simulated users — src/sim"]
        WL["Seeded workload<br/>who arrives when, with what prompt"]
        U["U1–U12 personas<br/>quick chatter, novelist, prompt bomber, ..."]
        WL --> U
    end

    subgraph ENGINE["B. The serving engine — src/engine"]
        Q["Admission + queue (Act 7)<br/>accept, wait, or reject; keep it fair"]
        S["Scheduler (Acts 2, 3, 5, 7)<br/>decides which requests run this step"]
        K["KV cache (Acts 4, 5, 6)<br/>stores past-token memory in GPU VRAM"]
        M["Model runner (all acts)<br/>Qwen2.5-0.5B + our own attention step"]
        Q --> S
        S -->|"prefill or decode"| M
        M <-->|"read / write past-token KV"| K
        S <-->|"reserve / free / swap memory"| K
    end

    subgraph EVIDENCE["C. Evidence — what every act records"]
        MET["Metrics: TTFT, TPOT, inter-token latency,<br/>throughput, queue wait, VRAM, KV utilization"]
        OUT["runs/actN/ raw logs -> notebooks/actN charts<br/>-> docs/acts/actN.md written story"]
        MET --> OUT
    end

    U -->|"chat request or cancel"| Q
    M -->|"new tokens"| U
    S --> MET
    K --> MET
    M --> MET
    OUT -. "the new crack points to the next act" .-> WL
```

---

## 2. What happens to one chat message

Two phases per request: **prefill** (read the whole prompt once) and **decode** (produce one token per loop step).

```mermaid
sequenceDiagram
    autonumber
    participant User as Simulated user
    participant Model as Model runner
    participant Sched as Scheduler
    participant KV as KV cache
    participant Metrics as Metrics

    User->>Sched: send chat request (prompt + max_tokens)
    Sched->>KV: reserve memory for the prompt
    Sched->>Model: prefill the prompt (process it once)
    Model->>KV: write prompt keys/values
    Model-->>User: first token  — TTFT measured here
    loop once per generated token
        Sched->>Sched: pick active requests for this step
        Sched->>Model: decode next token(s)
        Model->>KV: read past KV, append new token's KV
        Model-->>User: stream token  — TPOT = time per output token
    end
    Sched->>KV: free memory when request finishes or is cancelled
    Sched->>Metrics: record timings, queue wait, VRAM, KV usage
```

```mermaid
flowchart LR
    A["Prompt tokens<br/>(the user's full message)"] -->|"PREFILL<br/>happens once"| B["Prompt KV stored"]
    B -->|"DECODE<br/>repeats for every token"| C["One new token"]
    C -->|"append its KV"| B
    C --> D["Stream token to user"]
```

---

## 3. The states of a request

Every request is always in exactly one of these states. Tests and dashboards read this lifecycle.

```mermaid
stateDiagram-v2
    [*] --> WAITING: request arrives
    WAITING --> PREFILL: admitted, KV memory reserved
    WAITING --> REJECTED: queue policy says no (Act 7)
    PREFILL --> DECODE: prompt processed, first token sent
    DECODE --> FINISHED: EOS or max_tokens reached
    PREFILL --> CANCELLED: user disconnects; free KV blocks (Act 4)
    DECODE --> CANCELLED: user disconnects; free KV blocks (Act 4)
    DECODE --> PREEMPTED: memory full; pause victim (Act 5)
    PREEMPTED --> DECODE: resume from CPU swap or recompute prompt (Act 5)
    FINISHED --> [*]
    CANCELLED --> [*]
    REJECTED --> [*]
```

---

## 4. How the failure becomes the next act

Each upgrade is earned by a specific simulated user breaking the previous version.

```mermaid
flowchart LR
    A0["Act 0<br/>Naive baseline<br/>one request at a time"] --> A1["Act 1<br/>OOM crash<br/>KV memory grows with context"]
    A1 --> A2["Act 2<br/>Continuous batching<br/>swap requests every decode step"]
    A2 --> A3["Act 3<br/>Chunked prefill<br/>split huge prompt into pieces"]
    A3 --> A4["Act 4<br/>Paged KV cache<br/>fixed-size blocks + block tables"]
    A4 --> A5["Act 5<br/>Preemption + offload<br/>pause a victim: swap to RAM or recompute"]
    A5 --> A6["Act 6<br/>Prefix / radix cache<br/>reuse shared prompt blocks"]
    A6 --> A7["Act 7<br/>Admission + fairness<br/>bounded queue, reject/shed, cancel cleanup"]
```

| Act | User who breaks it | What breaks | The one fix |
|---|---|---|---|
| 0 | U1–U5 | Nothing yet — slow and unfair | None (baseline) |
| 1 | U5, U10 | GPU runs out of memory (CUDA OOM) | None yet — diagnose + clear error |
| 2 | U7 burst | Batches wait for the slowest request | Continuous batching |
| 3 | U3 prompt bomber | One huge prompt freezes everyone's tokens | Chunked prefill |
| 4 | Mixed arrivals | Memory fragments; free VRAM can't be used | Paged KV cache (blocks + block table) |
| 5 | U5, U10 again | KV pool genuinely full | Preemption: CPU swap or recompute |
| 6 | U4, U8, U11 | Shared prompts are recomputed and duplicated | Prefix / radix cache with LRU |
| 7 | U6, U7, U12, U9 | Queue explodes; fairness collapses | Admission control, bounded queue, cancel cleanup |

---

## 5. Tiny glossary

| Term | Plain meaning |
|---|---|
| **Token** | A small chunk of text (roughly 3–4 characters). The model generates one per decode step. |
| **KV cache** | The model's memory of past tokens (keys and values), kept so it doesn't reread the whole prompt for every new token. It grows linearly with context length. |
| **Prefill** | Processing the input prompt once to build its KV cache. Expensive; happens before decoding. |
| **Decode** | Generating one new token using the cached KV. Cheap per token, repeats many times. |
| **TTFT** | Time To First Token — from request arrival to first output token (mostly prefill + queue wait). |
| **TPOT** | Time Per Output Token — average time between generated tokens during decode. |
| **Continuous batching** | Instead of fixed batches, add/remove requests at every decode step so fast requests don't wait for slow ones. |
| **Chunked prefill** | Split a long prompt into chunks and interleave them with other users' decode steps so nobody stalls. |
| **Paged KV cache** | Store KV memory in fixed-size blocks, like OS pages, with a per-request block table. No fragmentation, lazy allocation. |
| **Preemption / offload** | When VRAM is full, pause a request: move its KV blocks to CPU RAM (swap) or throw them away and recompute later. |
| **Prefix / radix cache** | Keep a tree of shared prompt blocks so requests with the same system prompt/few-shot prefix reuse them instead of recomputing. |
| **Admission control** | Decide at the door whether a request may enter, wait, or be rejected, so overload degrades gracefully instead of crashing. |

---

## 6. Components to build (mapped to acts)

| Component | File(s) | Act |
|---|---|---|
| Config / request / metrics | `src/engine/config.py`, `request.py`, `metrics.py` | 0 |
| Naive sequential runner | `src/engine/model_runner.py` | 0 |
| Simulated users + workloads | `src/sim/users.py`, `workload.py` | 0 |
| Memory report + clean OOM error | `src/engine/memory.py` | 1 |
| Continuous batching scheduler | `src/engine/scheduler.py` | 2 |
| Chunked prefill | scheduler + runner | 3 |
| Paged KV blocks + block tables | `src/engine/kv_cache/block_pool.py`, `block_table.py`, `manager.py` | 4 |
| Preemption + CPU offload | `src/engine/kv_cache/offload.py`, scheduler | 5 |
| Prefix / radix cache | `src/engine/prefix_cache/radix_tree.py` | 6 |
| Admission control, fairness, cancel | `src/engine/admission.py`, scheduler | 7 |
| Demo viewer | `app.py` (Streamlit) | 7 |
