"""The update of the whole server with one command, on a made-up server without Docker, network or a second computer."""
import json
import os
import re
import signal
import sqlite3
import stat
import subprocess
import tarfile
import time
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import pytest

from scripts.recovery_bundle import REQUIRED, paper_book

ROOT = Path(__file__).resolve().parent.parent
OLD, NEW = "0d" * 20, "a1" * 20
PAPER, TEST, REAL, BOT = "hyperliquid-crash-buyer", "hyperliquid-crash-buyer-test", "hyperliquid-crash-buyer-real", "hyperliquid-bot"
COMPOSE = ("compose.vps.yaml", "compose.vps.postgres.yaml")
BEFORE = "services:\n  bot:\n    image: hyperliquid-bot:vps\n"
SETTINGS = "CRASH_BUYER_ENABLED=true\nDASHBOARD_AUTH_TOKEN=secret"      # Without an end of the line
PASSED = {"check_runs": [{"name": "test", "conclusion": "success"}, {"name": "sbom", "conclusion": "skipped"}]}

# Of every command, only what the update sees of it
STUBS = {
    "id": "echo 0",
    "sleep": "exec /usr/bin/sleep 0.02",
    "tail": 'exec /usr/bin/tail -s 0.05 "$@"',
    "curl": """
        url=$(printf '%s\\n' "$@" | grep https://)
        case "$url" in
            https://codeload.*/tar.gz/main) cp source.tar.gz "${@: -1}" ;;
            https://api.github.com/*/commits/NEW/check-runs*) cp checks.json "${@: -1}" ;;
            https://raw.*/OLD/deploy/vps/*) cp "published/${url##*/}" "${@: -1}" ;;
            *) exit 22 ;;
        esac""",
    "docker": """
        case "$*" in
            *State.Running*) [[ ! -e stopped ]] && echo true || echo false ;;
            *Health.Status*) echo healthy ;;
            "container inspect"*) cat "running/${@: -1}" ;;
        esac""",
}
# Its disks have the size that the file "drive" says
DISK_USAGE = """
def disk_usage(folder):
    from types import SimpleNamespace
    size = int(Path("FOLDER/drive").read_text())
    return SimpleNamespace(total=size, free=size - sum(path.stat().st_size for path in folder.rglob("*") if path.is_file()))
"""
# The two that the update starts.  They tell what they were asked, and what the bot's settings were then
TOOLS = {
    "deploy/crash-buyer/install.sh": """
        echo "install $*" >> calls
        while [[ -e wait ]]; do sleep 1; done
        [[ "install $*" != "$(cat broken)" ]] || exit 1
        [[ "$*" != *test-orders ]] && name=PAPER || name=TEST
        echo "hyperliquid-crash-buyer:$1" > "running/$name"
        echo "It is running."
        """,
    "deploy/rollout-vps-paper.sh": """
        echo "rollout $*" >> calls
        [[ "$2" != --crypto-only ]] || cp etc/hyperliquid-bot/paper/bot.env settings_then
        echo "a line of the build"
        [[ "$2" != --crypto-only ]] || printf ' 10%% 20%%\nChanging over...' >&3
        [[ "rollout $*" != "$(cat broken)"* ]] || { echo "the reason"; exit 1; }
        [[ "$2" != --crypto-only ]] || echo "hyperliquid-bot:vps $1" > running/BOT
        """,
}


class Server:
    def __init__(self, folder: Path):
        self.folder, self.settings = folder, folder / "etc/hyperliquid-bot/paper"
        self.rollbacks, self.ledger = folder / "srv/hyperliquid-bot/rollbacks", folder / "srv/hyperliquid-bot/paper/bot.db"
        for path in ("bin", "running", "published", "run", "opt", "var/log", "srv/hyperliquid-bot/rollbacks", "srv/hyperliquid-bot/paper"):
            (folder / path).mkdir(parents=True)
        self.settings.mkdir(parents=True)
        for name, text in STUBS.items():
            self.write(f"bin/{name}", self._script(text))
            (folder / "bin" / name).chmod(0o755)
        for name in COMPOSE:
            self.write(f"published/{name}", BEFORE)
            (self.settings / name).write_text(BEFORE)
        (self.settings / "bot.env").write_text(SETTINGS)
        self.ledger.write_bytes(b"trades")
        self.run_on(OLD, PAPER, TEST, BOT)
        self.write("checks.json", json.dumps(PASSED))
        self.write("broken", "nothing")
        self.write("drive", str(10**12))
        # As the update finds it on GitHub, with the paths of this made-up server
        self.text = re.sub(r"(?<![\w./])/(?=(opt|etc|srv|var|run|dev/tty)\b)", f"{folder}/", (ROOT / "deploy/update-server.sh").read_text())
        sources = {**{name: (ROOT / name).read_text() for name in (
            "deploy/vps/compose.vps.yaml", "deploy/vps/compose.vps.postgres.yaml", "scripts/paper_storage_capacity.py",
            "scripts/archive_sqlite_rollback.py", "scripts/stop_paper.py", "scripts/recovery_bundle.py")},
            **{name: self._script(text) for name, text in TOOLS.items()}, "deploy/update-server.sh": self.text}
        room = "scripts/paper_storage_capacity.py"
        assert "from shutil import disk_usage" in sources[room]
        sources[room] = sources[room].replace("from shutil import disk_usage", DISK_USAGE.replace("FOLDER", str(folder)))
        with tarfile.open(folder / "source.tar.gz", "w:gz", format=tarfile.PAX_FORMAT, pax_headers={"comment": NEW}) as tar:
            for name, text in sources.items():
                self.write("part", text)
                (folder / "part").chmod(0o664)         # Git's archives let the group write
                tar.add(folder / "part", f"bot/{name}")

    def _script(self, text):
        for name in ("OLD", "NEW", "PAPER", "TEST", "BOT"):
            text = text.replace(name, globals()[name])
        return f"#!/usr/bin/env bash\ncd '{self.folder}'\n{text}\n"

    def write(self, name, text):
        (self.folder / name).write_text(text)

    def run_on(self, commit, *names):
        for name in names:
            self.write(f"running/{name}", f"{name}:vps {commit}\n" if name == BOT else f"{name}:{commit}\n")

    def start(self, answer="yes\n"):
        (self.folder / "typed").unlink(missing_ok=True)
        text = self.text.replace(f"{self.folder}/dev/tty", str(self.folder / "typed"))
        if answer is not None:                         # Without one there is no terminal
            self.write("typed", answer)
        # A broken connection sends HUP.  Whoever runs the tests may have switched that off
        process = subprocess.Popen(["env", "--default-signal=HUP", "bash"], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                   stderr=subprocess.STDOUT, text=True, start_new_session=True,
                                   env={"PATH": f"{self.folder / 'bin'}:/usr/bin:/bin"})
        process.stdin.write(text)
        process.stdin.close()
        process.stdin = None
        return process

    def update(self, answer="yes\n"):
        self.write("calls", "")
        process = self.start(answer)
        out, _ = process.communicate(timeout=60)
        return SimpleNamespace(code=process.returncode, out=out, calls=self.calls())

    def calls(self):
        return (self.folder / "calls").read_text().splitlines()

    def release(self):
        return self.folder / "opt/hyperliquid-releases" / NEW

    def saved(self):
        return sorted(self.settings.parent.glob("paper-before-*"))

    def is_unchanged(self):
        return (not self.saved() and all((self.settings / name).read_text() == BEFORE for name in COMPOSE)
                and (self.settings / "bot.env").read_text() == SETTINGS)


@pytest.fixture
def server(tmp_path):
    yield Server(tmp_path)
    (tmp_path / "wait").unlink(missing_ok=True)


PARTS = [f"install {NEW}", f"install {NEW} test-orders",
         *(f"rollout {NEW} {step} --without-offhost-copy" for step in ("--prepare-crypto", "--crypto-only"))]


def test_it_updates_every_part_and_asks_once(server):
    ran = server.update()
    assert ran.code == 0 and ran.calls == PARTS, ran.out
    assert ran.out.count("Type yes") == 1 and "DONE. All of it runs version a1a1a1a now." in ran.out
    assert ran.out.count("now version 0d0d0d0") == 3 and "None is deleted" not in ran.out and "a line of the build" not in ran.out
    assert re.search(r"\nSaving a copy of its data \(6B\)\.* 10% 20%\nChanging over\.\.\.", ran.out)     # How far it is

    assert (server.folder / "settings_then").read_text().split() == ["DASHBOARD_AUTH_TOKEN=secret", "CRASH_BUYER_ENABLED=false"]
    assert [(before / COMPOSE[0]).read_text() for before in server.saved()] == [BEFORE]
    # deploy/rollout-vps-paper.sh takes only what nobody but root can write
    assert re.fullmatch("[0-9a-f]{64}\n", (server.release() / ".archive-sha256").read_text())
    assert not [path for path in server.release().rglob("*") if path.stat().st_mode & 0o022]
    assert [path.name for path in server.release().parent.iterdir()] == [NEW]
    assert all(stat.S_IMODE(path.stat().st_mode) == 0o600 for path in (server.folder / "var/log").iterdir())

    ran = server.update()
    assert ran.code == 0 and ran.calls == [] and "Nothing to do" in ran.out


@pytest.mark.parametrize("answer", [None, "", "\n", "no\n", "yesterday\n"])
def test_without_a_yes_nothing_changes(server, answer):
    ran = server.update(answer)
    assert ran.code == 1 and ran.calls == [] and server.is_unchanged() and ran.out.endswith("Nothing was changed.\n"), ran.out


@pytest.mark.parametrize("checks", [{"check_runs": []}, {"check_runs": [{"conclusion": "success"}, {"conclusion": None}]},
                                    {"check_runs": [{"conclusion": "success"}, {"conclusion": "failure"}]}])
def test_a_version_must_have_passed_its_tests(server, checks):
    server.write("checks.json", json.dumps(checks))
    ran = server.update()
    assert ran.code == 1 and ran.calls == [] and server.is_unchanged() and "has not passed all its tests" in ran.out


def test_without_an_answer_from_github_nothing_changes(server):
    (server.folder / "checks.json").unlink()
    ran = server.update()
    assert ran.code == 1 and ran.calls == [] and server.is_unchanged() and "GitHub does not say" in ran.out


@pytest.mark.parametrize("names, parts", [([PAPER], PARTS[:1]), ([TEST, REAL], PARTS[1:2]), ([BOT], PARTS[2:]), ([REAL], [])])
def test_it_updates_only_what_is_there_and_never_the_one_with_real_money(server, names, parts):
    for path in (server.folder / "running").iterdir():
        path.unlink()
    server.run_on(OLD, *names)
    ran = server.update()
    assert ran.code == 0 and ran.calls == parts
    assert ("The crash buyer with real money stays as it is, version 0d0d0d0." in ran.out) == (REAL in names)
    assert ("Nothing to do" in ran.out) == (names == [REAL])
    if names == [BOT]:                                 # Without a crash buyer of its own the server needs the one in the bot
        assert (server.folder / "settings_then").read_text() == SETTINGS


@pytest.mark.parametrize("part", PARTS)
def test_it_stops_at_the_first_part_that_fails(server, part):
    server.write("broken", part)
    ran = server.update()
    assert ran.code == 1 and ran.calls == PARTS[:PARTS.index(part) + 1] and "IT STOPPED." in ran.out and "DONE" not in ran.out
    assert all((server.settings / name).read_text() == BEFORE for name in COMPOSE)
    assert (server.settings / "bot.env").read_text() == SETTINGS
    if part.startswith("rollout"):
        assert "the reason" in ran.out
    if part == PARTS[-1]:
        assert "The paper bot now runs version 0d0d0d0, and Docker says it is healthy." in ran.out

    server.write("broken", "nothing")                  # The next time it goes on where it stopped
    again = server.update()
    assert again.code == 0 and again.calls == PARTS[min(PARTS.index(part), 2):], again.out


def test_it_goes_on_when_the_connection_breaks(server):
    server.write("calls", "")
    server.write("wait", "")
    first = server.start()
    until(lambda: server.calls())
    os.killpg(first.pid, signal.SIGHUP)
    assert first.wait(10) != 0
    second = server.start()
    assert "An update is running already." in second.communicate(timeout=20)[0] and second.returncode == 1
    (server.folder / "wait").unlink()
    log = server.folder / "var/log/hyperliquid-update.log"
    until(lambda: "DONE." in log.read_text())
    assert server.calls() == PARTS


def until(so, seconds=20):
    end = time.monotonic() + seconds
    while not so():
        assert time.monotonic() < end, "it never came to that"
        time.sleep(0.02)


def test_a_fresh_copy_on_a_second_computer_is_used(server):
    server.ledger.unlink()
    with closing(sqlite3.connect(server.ledger)) as db, db:
        db.execute("CREATE TABLE paper_trades (id, coin, side, status, entry_price, exit_price, size, leverage, pnl, opened_at, closed_at)")
        db.execute("INSERT INTO paper_trades VALUES (1, 'BTC', 'long', 'closed', 100, 103, 1, 1, 3, '2026-05-01', '2026-05-02')")
        db.execute("CREATE TABLE paper_account AS SELECT 1 AS id, 1003 AS balance, 3 AS total_pnl, 1 AS total_trades, 1 AS winning_trades")
        proof = {"verified": True, "files": sorted(REQUIRED), "paper_book": paper_book(db)}
    receipt = server.folder / "var/lib/hyperliquid-dashboard/offhost-restore.json"
    receipt.parent.mkdir(parents=True)
    now = datetime.now(timezone.utc).isoformat()
    receipt.write_text(json.dumps({**proof, "snapshot_at": now, "verified_at": now, "encrypted_sha256": "a" * 64}))
    ran = server.update()
    assert ran.code == 0 and ran.calls == [part.removesuffix(" --without-offhost-copy") for part in PARTS]
    assert "second computer" not in ran.out


def test_a_paper_bot_that_is_stopped_is_left_alone(server):
    server.write("stopped", "")
    ran = server.update()
    assert ran.code == 1 and ran.calls == [] and "sudo docker start hyperliquid-bot" in ran.out


def test_it_shows_what_somebody_changed_in_the_settings(server):
    (server.settings / COMPOSE[0]).write_text(BEFORE + "    cpus: 2\n    environment:\n      MY_TOKEN: hunter2\n")
    ran = server.update()
    assert ran.code == 0 and f"Somebody changed {server.settings / COMPOSE[0]}" in ran.out and COMPOSE[1] not in ran.out
    assert ">     cpus: 2\n" in ran.out and "MY_TOKEN: (hidden)" in ran.out and "hunter2" not in ran.out
    assert "cpus: 2" in (server.saved()[0] / COMPOSE[0]).read_text()


@pytest.mark.parametrize("spare, compressed, parts", [(2.1, "3", PARTS), (0, "123", PARTS[:2])])
def test_it_makes_room_for_the_copy_of_the_data(server, spare, compressed, parts):
    """It compresses the oldest first, and no more than it needs."""
    server.ledger.write_bytes(bytes(10**6))
    for age, folder in (("1", "crypto-pre-new"), ("2", "crypto-pre-old"), ("3", ".")):
        copy = server.rollbacks / folder / f"bot-pre-{age * 40}.db"
        copy.parent.mkdir(exist_ok=True)
        copy.write_bytes(bytes(10**6))
        os.utime(copy, (1e9 - int(age), 1e9 - int(age)))
    server.write("drive", str(2 * 2**30 + 10**6 + int(spare * 10**6)))
    ran = server.update()
    assert ran.calls == parts and "None is deleted" in ran.out and "Compressing copies" in ran.out
    left = {path.name.split(".", 1)[0][-1]: path.suffix for path in server.rollbacks.rglob("*.db*")}
    assert left == {age: ".gz" if age in compressed else ".db" for age in "123"}
    if parts == PARTS:
        assert ran.code == 0
    else:
        assert ran.code == 1 and "IT STOPPED. There is too little room for the update. The paper bot was not changed." in ran.out
