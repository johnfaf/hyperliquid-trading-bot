"""The crash buyer's installer, on a made-up server without Docker, network or SSH."""
import re
import subprocess
import tarfile
from itertools import permutations
from pathlib import Path
from types import SimpleNamespace

import pytest

from scripts import crash_buyer as command
from src.core import email_alarm
from src.trading import crash_lock

ROOT = Path(__file__).resolve().parent.parent
SCRIPT = ROOT / "deploy/crash-buyer/install.sh"
NAMES = {"paper": "hyperliquid-crash-buyer", "test": "hyperliquid-crash-buyer-test", "real": "hyperliquid-crash-buyer-real"}
KEYS_ONLY = "port 22\npasswordauthentication no\nkbdinteractiveauthentication no\n"

# Of the commands in the container, it does only what the installer sees of them: files, failures and answers
DOCKER = """
echo "$*" >> calls
[[ ! -e broken || "$*" != *"$(cat broken)"* ]] || exit 1
case "$*" in
    *" real-check") if [[ -e locked ]]; then cat locked; exit 1; fi ;;
    *" real-setup") echo new | tee lib/hyperliquid-crash-buyer-real/{bot.crash_real.sqlite3,real_key.json} >/dev/null ;;
    *" test-setup") echo new > lib/hyperliquid-crash-buyer-test/testnet_key.json ;;
    "run -d --name hyperliquid-crash-buyer-test "*) echo new > lib/$4/bot.crash_test.sqlite3 ;;
    "run -d --name hyperliquid-crash-buyer "*) echo new > lib/$4/bot.crash_buyer.sqlite3 ;;
    *" python -c "*) echo $(($(date +%s) + 60)) ;;
    "exec -it "*" alarm"*)
        read -r address < typed; sed -i 1d typed; account=$(echo lib/$3/bot.*.sqlite3)
        [[ -z "$address" ]] || echo "$address" > "${account%.sqlite3}.alarm" ;;
esac
"""
STUBS = {"docker": DOCKER, "curl": 'while [[ $1 != -o ]]; do shift; done; cp source.tar.gz "$2"', "sshd": "cat sshd", "id": "echo 0",
         "install": 'for last; do [[ $last != /* ]] || mkdir -p "$last"; done', "sleep": ""}


class Server:
    """``login`` is what its SSH server says about itself."""

    def __init__(self, folder: Path):
        self.folder, self.lib, self.login = folder, folder / "lib", KEYS_ONLY
        self.lib.mkdir()
        (folder / "bin").mkdir()
        for name, text in STUBS.items():
            (folder / "bin" / name).write_text(f"#!/usr/bin/env bash\ncd '{folder}'\n{text}\n")
            (folder / "bin" / name).chmod(0o755)
        with tarfile.open(folder / "source.tar.gz", "w:gz", format=tarfile.PAX_FORMAT, pax_headers={"comment": "a1" * 20}) as tar:
            tar.add(SCRIPT.with_name("Dockerfile"), "bot/deploy/crash-buyer/Dockerfile")

    def account(self, kind: str) -> Path:
        """Where the program in the container keeps it, seen from the server."""
        return self.lib / NAMES[kind] / Path("bot.db").with_suffix(command.ACCOUNTS[kind])

    def alarm(self, kind: str) -> Path:
        return email_alarm.file_for(self.account(kind) if kind in NAMES else self.folder / "srv/hyperliquid-bot/paper/bot.db")

    def write(self, file: Path, text="from before\n") -> None:
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_text(text)

    def install(self, kind: str, typed=None, locked="", broken=""):
        """Run it with these answers typed, or without a terminal."""
        for name, text in {"sshd": self.login, "locked": locked, "broken": broken, "calls": "",
                           "typed": None if typed is None else "".join(f"{line}\n" for line in typed)}.items():
            (self.folder / name).unlink(missing_ok=True)
            if text or name in ("sshd", "calls", "typed") and text is not None:
                (self.folder / name).write_text(text)
        script = SCRIPT.read_text()
        for place, here in (("/var/lib", self.lib), ("/srv", self.folder / "srv"), ("/dev/tty", self.folder / "typed")):
            script = script.replace(place, str(here))
        ran = subprocess.run(["bash", "-c", script, "install.sh", *([] if kind == "paper" else [f"{kind}-orders"])],
                             capture_output=True, text=True, timeout=60, env={"PATH": f"{self.folder / 'bin'}:/usr/bin:/bin"})
        calls = (self.folder / "calls").read_text().splitlines()
        return SimpleNamespace(code=ran.returncode, out=ran.stdout, err=ran.stderr, calls=calls,
                               changed=[call for call in calls if call.startswith(("stop ", "rm ", "run -d "))],
                               steps=[call.split("scripts.crash_buyer ")[1] for call in calls if "scripts.crash_buyer " in call])


@pytest.fixture
def server(tmp_path):
    return Server(tmp_path)


@pytest.mark.parametrize("kind, before", [("paper", []), ("test", ["test-setup", "test-drill"]), ("real", ["real-check", "real-setup"])])
def test_what_it_does_the_first_time_and_after(server, kind, before):
    flag = "" if kind == "paper" else f" --{kind}-orders"
    address = f"https://hc-ping.com/{kind}"
    ran = server.install(kind, [address])
    assert ran.code == 0 and ran.steps == [*before, f"run{flag}", f"status{flag}", f"alarm{flag}"], ran.err
    stop, remove, start = ran.changed
    assert (stop, remove) == (f"stop -t 20 {NAMES[kind]}", f"rm -f {NAMES[kind]}") and start.startswith(f"run -d --name {NAMES[kind]} ")
    assert f"src={server.lib / NAMES[kind]},dst=/data " in start and "--read-only --cap-drop ALL " in start
    assert "Version a1a1a1a" in ran.out and server.account(kind).exists() and server.alarm(kind).read_text() == f"{address}\n"

    ran = server.install(kind, [])       # An update asks nothing, as it finds the account, the key and the alarm
    assert ran.code == 0 and ran.steps == [f"run{flag}", f"status{flag}"] and len(ran.changed) == 3


@pytest.mark.parametrize("locked, login", [
    ("Real money stays locked:\n  - some reason\n", KEYS_ONLY),
    ("", KEYS_ONLY.replace("passwordauthentication no", "passwordauthentication yes")),
    ("", KEYS_ONLY.replace("kbdinteractiveauthentication no", "kbdinteractiveauthentication yes")),
    ("Real money stays locked:\n  - some reason\n", "")])        # It cannot say, and both reasons are told at once
def test_real_money_does_not_start_while_something_is_missing(server, locked, login):
    server.login = login
    server.write(server.account("real"), "")                     # Left behind when somebody deleted the account
    ran = server.install("real", [], locked=locked)
    assert ran.code == 1 and ran.steps == ["real-check"] and ran.changed == []
    assert locked in ran.out and ("People can log in to this server with a password" in ran.out) is (login != KEYS_ONLY)
    assert ran.err == f"\nNothing was started. About real money: {crash_lock.GUIDE}\n"


def test_a_server_without_ssh_has_no_password_to_guess(server):
    (server.folder / "bin/sshd").unlink()
    assert server.install("real", [""]).code == 0


def test_an_account_with_real_money_can_always_go_on(server):
    """It may hold coins that must be sold, so neither the lock nor the login may keep it from an update or a new key."""
    key = server.account("real").with_name("real_key.json")
    server.write(server.account("real"))
    server.write(key)
    server.login = ""
    ran = server.install("real", [""], locked="some reason")
    assert ran.code == 0 and ran.steps[0] == "run --real-orders" and len(ran.changed) == 3
    key.unlink()
    ran = server.install("real", [""], locked="some reason")
    assert ran.code == 0 and ran.steps[:2] == ["real-setup", "run --real-orders"] and len(ran.changed) == 3


@pytest.mark.parametrize("kind, step", [("paper", "build "), ("test", "build "), ("test", "test-setup"), ("test", "test-drill"),
                                        ("real", "build "), ("real", "real-setup")])
def test_what_runs_already_goes_on_when_a_step_fails(server, kind, step):
    ran = server.install(kind, [], broken=step)
    assert ran.code == 1 and step in ran.calls[-1] and ran.changed == []


def test_real_money_needs_somebody_who_answers(server):
    ran = server.install("real")
    assert ran.code == 1 and ran.steps == ["real-check"] and "Nothing was started" in ran.err and ran.changed == []


def test_only_real_money_sees_the_other_accounts_and_it_cannot_change_them(server):
    def shared(call):
        return re.findall(r"type=bind,src=(\S+?),dst=(\S+)", call), re.findall(r" -e (\S+)=(\S+)", call)

    def own(kind):                                               # The second folder holds results for the dashboard, and no key
        return [(str(server.lib / NAMES[kind]), "/data"), (str(server.lib / "hyperliquid-crash-status"), "/status")]

    told = ("CRASH_BUYER_STATUS_DIR", "/status")
    for kind in ("paper", "test"):
        assert shared(server.install(kind, [""]).changed[-1]) == (own(kind), [told])
    calls = [call for call in server.install("real", [""]).calls if call.startswith("run ")]
    assert [call.split()[-1] for call in calls] == ["real-check", "real-setup", "--real-orders"]
    for call in calls:
        assert shared(call) == (
            [*own("real"), (str(server.lib / NAMES["paper"]), "/paper,readonly"),
             (str(server.lib / NAMES["test"]), "/test,readonly")],
            [told, ("CRASH_BUYER_PAPER_FILE", f"/paper/{server.account('paper').name}"),
             ("CRASH_BUYER_TEST_FILE", f"/test/{server.account('test').name}")])


@pytest.mark.parametrize("kind, other", [*permutations(NAMES, 2), ("real", "main bot")])
def test_two_alarms_cannot_have_one_address(server, kind, other):
    server.write(server.alarm(other), "https://hc-ping.com/one\n")
    ran = server.install(kind, ["https://hc-ping.com/one", "https://hc-ping.com/two"])
    assert ran.code == 0 and sum(step.startswith("alarm") for step in ran.steps) == 2 and "This one needs its own." in ran.out
    assert server.alarm(kind).read_text() == "https://hc-ping.com/two\n" and server.alarm(other).read_text() == "https://hc-ping.com/one\n"


@pytest.mark.parametrize("typed", [None, [""]])
def test_the_alarm_can_wait(server, typed):
    ran = server.install("paper", typed)
    assert ran.code == 0 and "To set up the email alarm later:" in ran.out and not server.alarm("paper").exists()


def test_it_refuses_odd_arguments_and_leaves_other_containers_alone():
    assert re.findall(r".*hyperliquid-bot\b.*", SCRIPT.read_text()) == [
        "    local bot=/srv/hyperliquid-bot/paper            # The main bot has an alarm too"]
    for odd in ("main;reboot", "real", "--real-orders", "a1a1a1a"):
        ran = subprocess.run(["bash", str(SCRIPT), odd], capture_output=True, text=True)
        assert ran.returncode == 1 and "Give test-orders, real-orders" in ran.stderr and ran.stdout == ""


def test_its_links_lead_somewhere():
    headings = {h.lower().replace(" ", "-") for h in re.findall(r"^#+ (.+)$", (ROOT / "docs/crash-buyer.md").read_text(), re.M)}
    assert crash_lock.GUIDE.endswith("/docs/crash-buyer.md#real-money") and crash_lock.GUIDE.split("#")[0] in SCRIPT.read_text()
    assert {"real-money", *re.findall(r"\$guide#([\w-]+)", SCRIPT.read_text())} == {"real-money", "a-safer-login"} <= headings
