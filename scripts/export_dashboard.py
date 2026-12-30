import argparse
import base64
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from dashboard.server import ASSETS_DIR, CHARACTER_NAMES, CHARACTERS_DIR, STATIC_DIR, build_replay_payload


def render_export_html(payload: dict) -> str:
    html = (STATIC_DIR / "index.html").read_text(encoding="utf-8")
    css = (STATIC_DIR / "styles.css").read_text(encoding="utf-8")
    js = (STATIC_DIR / "app.js").read_text(encoding="utf-8")
    data_json = json.dumps(payload, ensure_ascii=False).replace("</", "<\\/")

    link_tag = '<link rel="stylesheet" href="styles.css">'
    script_tag = '<script src="app.js"></script>'
    if link_tag not in html or script_tag not in html:
        raise RuntimeError("index.html is missing the expected stylesheet/script tags")

    html = html.replace(link_tag, f"<style>\n{css}\n</style>")
    logo_path = ASSETS_DIR / "logo.png"
    if logo_path.exists():
        b64 = base64.b64encode(logo_path.read_bytes()).decode("ascii")
        html = html.replace('src="logo.png"', f'src="data:image/png;base64,{b64}"')
    sprites = {}
    for name in CHARACTER_NAMES:
        p = CHARACTERS_DIR / f"{name}.png"
        if p.exists():
            b64 = base64.b64encode(p.read_bytes()).decode("ascii")
            sprites[name] = f"data:image/png;base64,{b64}"
    sprites_json = json.dumps(sprites)
    html = html.replace(
        script_tag,
        "<script>window.__DASHBOARD_DATA__ = " + data_json + ";"
        "window.__CHAR_SPRITES__ = " + sprites_json + ";</script>\n"
        "<script>\n" + js + "\n</script>",
    )
    return html


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Export a run as a self-contained offline dashboard HTML file."
    )
    parser.add_argument("--run-dir", type=Path, default=ROOT / "runs" / "act0")
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    try:
        payload = build_replay_payload(args.run_dir)
    except FileNotFoundError as exc:
        print(f"Error: {exc}")
        return 1

    out = args.out or (args.run_dir / "dashboard.html")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(render_export_html(payload), encoding="utf-8")
    print(
        f"Exported {out} ({len(payload['events'])} events, "
        f"{len(payload['ticks'])} ticks, {out.stat().st_size / 1024:.1f} KiB)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
