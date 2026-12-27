# Contributing to Cache Me If You Can

Thank you for your interest in contributing! This lab follows a simple philosophy:
**one failure per act, one targeted fix, measured before and after.**

## Local setup

```bash
git clone https://github.com/matthew-sudo2/cache-me-if-you-can.git
cd cache-me-if-you-can
python -m venv .venv
# Activate .venv, then install dependencies:
pip install -r requirements.txt
```

> **No NVIDIA GPU?** All 56 unit and end-to-end tests run on CPU using a tiny random `Qwen2Config` model.

## Running checks before opening a PR

```bash
pytest -q
node --check dashboard/app.js
```

## Project rules

1. **One fix per act** — don't mix unrelated optimizations into the same experiment.
2. **Preserve previous acts** — keep earlier servers (`naive_server.py`, `batching_server.py`, etc.) intact for side-by-side comparison.
3. **Zero-dependency dashboard** — `dashboard/` uses vanilla HTML, CSS, and JS with no build step.
4. **Verify correctness** — every new scheduler or cache optimization should include a CPU greedy-equivalence test against the previous baseline.

## Great starter contributions

- **Fused Triton / `torch.compile` PagedAttention kernel** for Act 4 so `paged` matches `contiguous` throughput while keeping its `-647 MiB` VRAM win.
- **Side-by-side replay view** in `dashboard/` to scrub two runs (`before` vs `after`) simultaneously.
- **New simulated user personas** or **multi-turn conversation** workloads.
- **Support for additional small Hugging Face models** (e.g., Llama-3.2-1B, SmolLM2) in `EngineConfig`.
