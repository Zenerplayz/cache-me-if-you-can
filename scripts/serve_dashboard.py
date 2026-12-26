import argparse
import sys
import time
import webbrowser
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from dashboard.server import start_replay_server


def main() -> int:
    parser = argparse.ArgumentParser(description="Serve the Serving Inspector replay dashboard.")
    parser.add_argument("--run-dir", type=Path, default=ROOT / "runs" / "act0")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--no-open", action="store_true")
    args = parser.parse_args()

    try:
        httpd, url, payload = start_replay_server(
            args.run_dir, port=args.port, open_browser=not args.no_open
        )
    except FileNotFoundError as exc:
        print(f"Error: {exc}")
        return 1
    except OSError as exc:
        print(f"Could not start server on port {args.port}: {exc} (try --port 8766)")
        return 1

    meta = payload["meta"]
    print(f"Serving Inspector - replay {args.run_dir}")
    print(
        f"Act {meta.get('act')} | {meta.get('name')} | "
        f"{len(payload['events'])} events | {len(payload['ticks'])} ticks"
    )
    print(f"Dashboard: {url}")
    print("Press Ctrl+C to stop.")
    try:
        while True:
            time.sleep(0.25)
    except KeyboardInterrupt:
        print("\nStopping.")
        httpd.shutdown()
        httpd.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
