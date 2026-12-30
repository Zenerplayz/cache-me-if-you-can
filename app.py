"""Interactive "Break It Yourself" launcher for Cache Me If You Can.

Run without arguments for an interactive menu, or pass flags directly:
    python app.py --act 4 --mode paged --block-size 16 --total-blocks 512 --dashboard
    python app.py --replay runs/act5/swap
    python app.py --list
"""

import argparse
import os
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent


@dataclass(frozen=True)
class Preset:
    key: str
    act: int
    title: str
    summary: str
    script: str
    supports_dashboard: bool = True
    single_run_flag: str | None = None
    defaults: tuple[tuple[str, str], ...] = ()


PRESETS: dict[str, Preset] = {
    "act0": Preset(
        key="act0",
        act=0,
        title="Act 0 — Innocent Baseline",
        summary="Sequential naive loop over U1-U5 baseline prompts.",
        script="scripts/act0_baseline.py",
        defaults=(("--seed", "0"),),
    ),
    "act1": Preset(
        key="act1",
        act=1,
        title="Act 1 — The OOM Crash",
        summary="8x U10 memory hogs (28k tokens) drive naive server past 60% VRAM cap.",
        script="scripts/act1_oom.py",
        defaults=(("--seed", "0"), ("--hogs", "8"), ("--vram-fraction", "0.6")),
    ),
    "act2": Preset(
        key="act2",
        act=2,
        title="Act 2 — Continuous Batching",
        summary="Static vs continuous batching under a 10-request U7 burst crowd.",
        script="scripts/act2_batching.py",
        single_run_flag="--policy",
        defaults=(("--policy", "both"), ("--batch-size", "4"), ("--burst", "10"), ("--seed", "0")),
    ),
    "act3": Preset(
        key="act3",
        act=3,
        title="Act 3 — Chunked Prefill",
        summary="6,295-token U3 prompt bomb mid-decode: full prefill vs 256-tok chunks.",
        script="scripts/act3_chunked.py",
        single_run_flag="--mode",
        defaults=(("--mode", "both"), ("--chunk-size", "256"), ("--bomb-docs", "160"), ("--seed", "0")),
    ),
    "act4": Preset(
        key="act4",
        act=4,
        title="Act 4 — Paged KV Cache",
        summary="Contiguous padded KV vs fixed-size BlockPool (B=16, 512 blocks).",
        script="scripts/act4_paged.py",
        single_run_flag="--mode",
        defaults=(("--mode", "both"), ("--block-size", "16"), ("--total-blocks", "512"), ("--burst", "8"), ("--seed", "0")),
    ),
    "act5": Preset(
        key="act5",
        act=5,
        title="Act 5 — Preemption & Offloading",
        summary="Tight 128-block KV pool forces victim preemption: recompute vs CPU swap.",
        script="scripts/act5_preempt.py",
        single_run_flag="--mode",
        defaults=(("--mode", "both"), ("--block-size", "16"), ("--total-blocks", "128"), ("--seed", "0")),
    ),
    "act6": Preset(
        key="act6",
        act=6,
        title="Act 6 — Prefix / Radix Cache",
        summary="Share prefix KV blocks across U4/U8/U11 with refcounts & LRU eviction.",
        script="scripts/act6_prefix.py",
        single_run_flag="--mode",
        defaults=(("--mode", "both"), ("--block-size", "16"), ("--total-blocks", "320"), ("--twins", "4"), ("--seed", "0")),
    ),
    "act7": Preset(
        key="act7",
        act=7,
        title="Act 7 — Admission & Fairness",
        summary="Bounded queue, fast REJECT on U12 storm, immediate U9 CANCEL, fair scheduling.",
        script="scripts/act7_admission.py",
        single_run_flag="--mode",
        defaults=(("--mode", "both"), ("--storm", "8"), ("--max-queue-depth", "4"), ("--max-per-user-queue", "2"), ("--seed", "0")),
    ),
    "act8": Preset(
        key="act8",
        act=8,
        title="Finale — Unified Serving Engine",
        summary="Acts 2-7 combined (Triton PagedAttn + chunked + radix + swap + fair admission).",
        script="scripts/finale_unified.py",
        defaults=(("--total-blocks", "320"), ("--chunk-size", "256"), ("--seed", "0")),
    ),
    "act9": Preset(
        key="act9",
        act=9,
        title="Live Chaos Sandbox",
        summary="Interactive browser buttons to inject bursts, bombs, cancels & storms live.",
        script="scripts/live_sandbox.py",
        supports_dashboard=False,
        defaults=(("--total-blocks", "320"), ("--chunk-size", "256"), ("--port", "8765")),
    ),
}


def find_saved_runs(runs_dir: Path | None = None) -> list[Path]:
    root = runs_dir or (ROOT / "runs")
    if not root.exists():
        return []
    found = [p.parent for p in sorted(root.rglob("events.jsonl"))]
    return found


def build_command(
    preset: Preset,
    overrides: dict[str, str] | None = None,
    dashboard: bool = False,
    port: int = 8765,
    no_open: bool = False,
    python_exe: str | None = None,
) -> list[str]:
    py = python_exe or sys.executable
    cmd = [py, str(ROOT / preset.script)]
    params = dict(preset.defaults)
    if overrides:
        for k, v in overrides.items():
            if v is not None and v != "":
                params[k] = str(v)

    # --dashboard in Acts 2-5 requires a single mode/policy (not 'both').
    if dashboard and preset.single_run_flag and params.get(preset.single_run_flag) == "both":
        fallback = {"act2": "continuous", "act3": "chunked", "act4": "paged", "act5": "swap", "act6": "radix", "act7": "guarded"}
        params[preset.single_run_flag] = fallback[preset.key]

    for flag, val in params.items():
        cmd.extend([flag, val])
    if dashboard and preset.supports_dashboard:
        cmd.extend(["--dashboard", "--dashboard-port", str(port)])
        if no_open:
            cmd.append("--no-open")
    return cmd


def build_replay_command(
    run_dir: Path,
    port: int = 8765,
    no_open: bool = False,
    python_exe: str | None = None,
) -> list[str]:
    py = python_exe or sys.executable
    cmd = [py, str(ROOT / "scripts" / "serve_dashboard.py"), "--run-dir", str(run_dir), "--port", str(port)]
    if no_open:
        cmd.append("--no-open")
    return cmd


def _prompt_with_default(label: str, default: str) -> str:
    raw = input(f"  {label} [{default}]: ").strip()
    return raw if raw else default


def interactive_menu(port: int = 8765) -> int:
    print()
    print("============================================================")
    print("  CACHE ME IF YOU CAN — Interactive Serving Lab Launcher")
    print("============================================================")
    print("Scenarios:")
    for key, p in PRESETS.items():
        print(f"  [{p.act}] {p.title:<34} {p.summary}")
    print("  [r] Replay an existing run from runs/")
    print("  [q] Quit")
    print()

    choice = input("Pick a scenario [0-9, r, q]: ").strip().lower()
    if choice in ("q", "quit", "exit", ""):
        return 0

    if choice == "r":
        runs = find_saved_runs()
        if not runs:
            print("No saved runs found in runs/. Run an act first!")
            return 1
        print("\nSaved runs:")
        for i, r in enumerate(runs, 1):
            print(f"  [{i}] {r.relative_to(ROOT)}")
        pick = input(f"Choose run [1-{len(runs)}]: ").strip()
        if not pick.isdigit() or not (1 <= int(pick) <= len(runs)):
            print("Invalid selection.")
            return 1
        cmd = build_replay_command(runs[int(pick) - 1], port=port)
        print(f"\nLaunching: {' '.join(cmd)}\n")
        return subprocess.call(cmd, cwd=ROOT)

    key = f"act{choice}" if choice.isdigit() else choice
    if key not in PRESETS:
        print(f"Unknown selection: {choice}")
        return 1

    preset = PRESETS[key]
    print(f"\n{preset.title}")
    print(f"{preset.summary}\n")
    overrides: dict[str, str] = {}
    for flag, default in preset.defaults:
        overrides[flag] = _prompt_with_default(flag.lstrip("-"), default)
    dash_ans = _prompt_with_default("live dashboard? (y/n)", "n").lower()
    dashboard = dash_ans in ("y", "yes")

    cmd = build_command(preset, overrides=overrides, dashboard=dashboard, port=port)
    print(f"\nRunning: {' '.join(cmd)}\n")
    env = os.environ.copy()
    env["PYTHONUTF8"] = "1"
    return subprocess.call(cmd, cwd=ROOT, env=env)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Cache Me If You Can — Interactive Launcher")
    parser.add_argument("--act", type=int, choices=range(0, 10), help="Run a specific act (0-9).")
    parser.add_argument("--replay", type=Path, help="Replay an existing run directory in Serving Inspector.")
    parser.add_argument("--list", action="store_true", help="List presets and saved runs, then exit.")
    parser.add_argument("--dry-run", action="store_true", help="Print the command without executing.")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--mode", default=None, help="Mode for Acts 3-5 (e.g. chunked, paged, swap, both).")
    parser.add_argument("--policy", default=None, help="Policy for Act 2 (static, continuous, both).")
    parser.add_argument("--chunk-size", type=int, default=None)
    parser.add_argument("--block-size", type=int, default=None)
    parser.add_argument("--total-blocks", type=int, default=None)
    parser.add_argument("--burst", type=int, default=None)
    parser.add_argument("--hogs", type=int, default=None)
    parser.add_argument("--vram-fraction", type=float, default=None)
    parser.add_argument("--bomb-docs", type=int, default=None)
    parser.add_argument("--dashboard", action="store_true")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--no-open", action="store_true")
    args = parser.parse_args(argv)

    if args.list:
        print("Available scenarios:")
        for p in PRESETS.values():
            print(f"  act{p.act}: {p.title} — {p.summary}")
        runs = find_saved_runs()
        print(f"\nSaved runs ({len(runs)}):")
        for r in runs:
            print(f"  {r.relative_to(ROOT)}")
        return 0

    if args.replay is not None:
        cmd = build_replay_command(args.replay, port=args.port, no_open=args.no_open)
        if args.dry_run:
            print(" ".join(cmd))
            return 0
        return subprocess.call(cmd, cwd=ROOT)

    if args.act is not None:
        preset = PRESETS[f"act{args.act}"]
        overrides = {
            "--seed": args.seed,
            "--mode": args.mode,
            "--policy": args.policy,
            "--chunk-size": args.chunk_size,
            "--block-size": args.block_size,
            "--total-blocks": args.total_blocks,
            "--burst": args.burst,
            "--hogs": args.hogs,
            "--vram-fraction": args.vram_fraction,
            "--bomb-docs": args.bomb_docs,
        }
        valid_flags = {k for k, _ in preset.defaults}
        filtered = {k: str(v) for k, v in overrides.items() if v is not None and k in valid_flags}
        cmd = build_command(
            preset,
            overrides=filtered,
            dashboard=args.dashboard,
            port=args.port,
            no_open=args.no_open,
        )
        if args.dry_run:
            print(" ".join(cmd))
            return 0
        env = os.environ.copy()
        env["PYTHONUTF8"] = "1"
        return subprocess.call(cmd, cwd=ROOT, env=env)

    return interactive_menu(port=args.port)


if __name__ == "__main__":
    raise SystemExit(main())
