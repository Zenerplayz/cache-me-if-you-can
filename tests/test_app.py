import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import app as launcher


def test_build_command_for_all_acts():
    for key, preset in launcher.PRESETS.items():
        cmd = launcher.build_command(preset, python_exe="python")
        assert cmd[0] == "python"
        assert cmd[1].endswith(preset.script.replace("/", "\\")) or cmd[1].endswith(preset.script)

    # --dashboard on 'both' automatically switches to the "after" mode.
    cmd4 = launcher.build_command(
        launcher.PRESETS["act4"],
        overrides={"--mode": "both", "--total-blocks": "256"},
        dashboard=True,
        port=8766,
        no_open=True,
        python_exe="python",
    )
    assert "--mode" in cmd4 and cmd4[cmd4.index("--mode") + 1] == "paged"
    assert "--total-blocks" in cmd4 and cmd4[cmd4.index("--total-blocks") + 1] == "256"
    assert "--dashboard" in cmd4
    assert "--no-open" in cmd4


def test_cli_dry_run_and_replay(capsys, tmp_path: Path):
    rc = launcher.main(["--act", "5", "--mode", "swap", "--total-blocks", "128", "--dry-run"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "act5_preempt.py" in out
    assert "--mode swap" in out

    rc_rep = launcher.main(["--replay", str(tmp_path), "--port", "8770", "--no-open", "--dry-run"])
    assert rc_rep == 0
    out_rep = capsys.readouterr().out
    assert "serve_dashboard.py" in out_rep
    assert "--port 8770" in out_rep
