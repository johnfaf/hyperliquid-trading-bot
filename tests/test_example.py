"""The first example of the README, as somebody runs it who has just cloned the repository."""
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_the_example_has_a_database_of_its_own(tmp_path):
    """It refused to run: without HL_BOT_DB it wanted to fill the bot's own database, which it may not touch."""
    assert "python scripts/seed_and_replay.py\n" in (ROOT / "README.md").read_text(encoding="utf-8")
    for name in ("src", "fixtures"):
        shutil.copytree(ROOT / name, tmp_path / name, ignore=shutil.ignore_patterns("__pycache__"))
    (tmp_path / "scripts").mkdir()
    for name in ("config.py", "scripts/seed_and_replay.py"):
        shutil.copy(ROOT / name, tmp_path / name)

    def run(**names):
        env = {key: value for key, value in os.environ.items() if key not in ("HL_BOT_DB", "DB_BACKEND")}
        return subprocess.run([sys.executable, "scripts/seed_and_replay.py"], cwd=tmp_path, env=env | names,
                              capture_output=True, text=True, timeout=120)
    done = run()
    assert done.returncode == 0, done.stderr
    assert "Replay complete" in done.stdout
    assert (tmp_path / "data" / "example.db").exists() and not (tmp_path / "data" / "bot.db").exists()
    refused = run(HL_BOT_DB=str(tmp_path / "data" / "bot.db"))
    assert refused.returncode == 2 and "Refusing to seed" in refused.stderr
