"""deploy/rollout-vps-paper.sh on a made-up server: its Docker and its dashboard only write down what they are asked."""
import getpass
import json
import os
import re
import shutil
import sqlite3
import subprocess
from contextlib import closing
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
NEW = "a1" * 20
OLD_FILE = "services: {bot: {image: old}}\n"
FILES = ("deploy/vps/compose.vps.yaml", "deploy/vps/compose.vps.postgres.yaml")
STUBS = {
    "sudo": '[[ "$1" != -n ]] || shift; exec "$@"',
    "findmnt": "exit 0",
    "sleep": "exec /usr/bin/sleep 0.02",
    "curl": """
        case "${@: -1}" in
            */api/health) echo '{"version": {"commit": "NEW"}}' ;;
            */decision-coverage) echo 'Location: /login' ;;
        esac""",
    # The dashboard's own words are checked by a script that comes on stdin
    "python3": """
        if [[ "$*" == - ]] && script=$(cat) && [[ "$script" == *execution-mode* ]]; then exit; fi
        [[ "$*" == - ]] && exec PYTHON - <<<"$script" || exec PYTHON "$@" """,
    "docker": """
        case "$*" in
            exec*) cat >/dev/null ;;
            info*) echo . ;;
            "image inspect"*) echo NEW ;;
            inspect*Health*) cat health ;;
            inspect*Env*) echo DASHBOARD_V2_PRIMARY=true ;;
            inspect*Running*) echo true ;;
            inspect*Mounts*) echo "bind $PWD/srv/hyperliquid-bot/paper" ;;
            inspect*) echo old-one ;;
            "build "*) echo build >> calls ;;
            "stop "*) echo "stop, $(ls srv/hyperliquid-bot/rollbacks/*/bot-pre-NEW.db | wc -l) copy" >> calls ;;
            "tag old-one "*vps) echo "the old image" >> calls ;;
            "tag "*:paper-*vps) echo "the new image" >> calls ;;
            logs*) echo "why it does not start" >&2 ;;
            compose*) echo "start with $(grep -oE -- '-f [^ ]+' <<<"$*" | grep -c opt/) new files" >> calls ;;
        esac""",
}


@pytest.fixture
def server(tmp_path):
    """Returns how to run the script there."""
    for name, text in STUBS.items():
        path = tmp_path / "bin" / name
        path.parent.mkdir(exist_ok=True)
        path.write_text(f"#!/usr/bin/env bash\ncd '{tmp_path}'\n{text}\n".replace("NEW", NEW).replace("PYTHON", shutil.which("python3")))
        path.chmod(0o755)
    settings, data = tmp_path / "etc/hyperliquid-bot/paper", tmp_path / "srv/hyperliquid-bot/paper"
    settings.mkdir(parents=True)
    data.mkdir(parents=True)
    (data.parent / "rollbacks").mkdir()
    for name in FILES:
        (settings / Path(name).name).write_text(OLD_FILE)
    (settings / "bot.env").write_text("")
    (settings / "compose.env").write_text("BOT_RUN_MODE=paper\n")
    with closing(sqlite3.connect(data / "bot.db")) as db, db:
        db.execute("CREATE TABLE paper_trades AS SELECT 7 AS id")
    release = tmp_path / "opt/hyperliquid-releases" / NEW
    for name in (*FILES, "scripts/paper_storage_capacity.py", "scripts/save_paper_copies.py"):
        (release / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(ROOT / name, release / name)
    (release / ".archive-sha256").write_text("0" * 64)
    # The paths of this server, whose files belong to whoever runs the tests, and less patience
    text = re.sub(r"(?<![\w./])/(?=(opt|etc|srv|var)/)", f"{tmp_path}/", (ROOT / "deploy/rollout-vps-paper.sh").read_text())
    text = text.replace("-user root", f"-user {getpass.getuser()}").replace("SECONDS + 180", "SECONDS + 1")
    (release / "deploy/rollout-vps-paper.sh").write_text(text)
    subprocess.run(["chmod", "-R", "go-w", tmp_path], check=True)
    (tmp_path / "health").write_text("healthy")

    def run(*words, window='3>"$HOME/window"'):
        """With a window of its own for the person who waits, as deploy/update-server.sh does it."""
        for name in ("calls", "window"):
            (tmp_path / name).write_text("")
        ran = subprocess.run(["bash", "-c", f'bash "$0" "$@" {window}', release / "deploy/rollout-vps-paper.sh", NEW, *words],
                             env={"PATH": f"{tmp_path / 'bin'}:{os.environ['PATH']}", "HOME": str(tmp_path)},
                             capture_output=True, text=True, timeout=60)
        ran.calls, ran.window = (tmp_path / "calls").read_text().splitlines(), (tmp_path / "window").read_text()
        ran.settings = {(settings / Path(name).name).read_text() == (release / name).read_text() for name in FILES}
        return ran
    return run


def test_it_saves_the_data_before_it_changes_over(server, tmp_path):
    for copies, words in ((2, []), (1, ["--without-offhost-copy"])):
        ran = server("--prepare-crypto", *words)
        assert ran.returncode == 0 and ran.calls == ["build"] and ran.settings == {False}, ran.stderr
        room = json.loads(ran.stdout.splitlines()[0])
        assert room["required"] == copies * room["source_bytes"] + 2 * 2**30

    ran = server("--crypto-only", "--without-offhost-copy")
    assert ran.returncode == 0 and ran.calls == ["stop, 1 copy", "the new image", "start with 3 new files"], ran.stderr
    assert ran.settings == {True}                      # What runs is what lies there, for the next update
    assert re.search(r" 90%\nChecking that copy, [^\n]*\nChanging over, the bot is off", ran.window) and "Changing over" not in ran.stdout
    [copy] = tmp_path.glob("srv/hyperliquid-bot/rollbacks/*/bot-pre-*.db")
    with closing(sqlite3.connect(copy)) as db:
        assert db.execute("SELECT id FROM paper_trades").fetchall() == [(7,)]


def test_it_goes_back_to_the_old_version_with_its_old_files(server, tmp_path):
    (tmp_path / "health").write_text("unhealthy")
    ran = server("--crypto-only", "--without-offhost-copy", window="")
    assert ran.returncode == 1 and "why it does not start" in ran.stderr and "Changing over" in ran.stdout
    assert ran.calls == ["stop, 1 copy", "the new image", "start with 3 new files", "the old image", "start with 1 new files"]
    assert ran.settings == {False}


def test_without_a_copy_elsewhere_it_changes_nothing_unless_told(server):
    ran = server("--crypto-only")
    assert ran.returncode == 1 and ran.calls == [] and "offhost-restore.json" in ran.stderr and "Stopped at line" in ran.stderr


@pytest.mark.parametrize("words", [["--without-offhost-copy"], ["--crypto-only", "--prepare-crypto"], ["--crypto-only", "no"],
                                   ["--crypto-only", "--without-offhost-copy", "more"]])
def test_a_wrong_word_changes_nothing(server, words):
    ran = server(*words)
    assert ran.returncode == 2 and ran.calls == [] and ran.stderr.startswith("usage: ")
