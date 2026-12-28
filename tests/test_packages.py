"""The lock file installs everything the bot imports, and the bot says what is missing."""
import ast
import re
import sys
from importlib import metadata
from pathlib import Path

import pytest

from src.core.boot import missing_packages, validate_dependencies

ROOT = Path(__file__).resolve().parents[1]
OUR_OWN = {"src", "scripts", "config", "main", "cli"} | {path.stem for path in (ROOT / "scripts").glob("*.py")}
BRING_THEIR_OWN = {"record_kronos_shadow.py", "run_kronos_intrahour.py"}  # studies with a large model, never run by the bot


def _plain(name):
    return re.sub(r"[-_.]+", "-", name.lower())


def _locked():
    return {_plain(name) for name in re.findall(r"^([A-Za-z0-9._-]+)(?:\[[^\]]*\])?==", (ROOT / "requirements.lock").read_text(), re.M)}


def _imports(path):
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8-sig"))):
        if isinstance(node, ast.Import):
            yield from (alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module and not node.level:
            yield node.module.split(".")[0]


def test_everything_the_code_imports_is_in_the_lock_file():
    owners, locked, missing = metadata.packages_distributions(), _locked(), set()
    files = [ROOT / "main.py", ROOT / "cli.py", ROOT / "config.py", *(ROOT / "src").rglob("*.py"),
             *(ROOT / "deploy").rglob("*.py"), *(ROOT / "scripts").glob("*.py")]
    for path in files:
        if path.name in BRING_THEIR_OWN:
            continue
        for module in _imports(path):
            if module in sys.stdlib_module_names or module in OUR_OWN:
                continue
            if not {_plain(name) for name in owners.get(module, ())} & locked:
                missing.add(f"{path.relative_to(ROOT)} imports {module}")
    assert not missing


def test_every_listed_package_is_in_the_lock_file():
    listed = re.findall(r"^([A-Za-z0-9][A-Za-z0-9._-]*)", (ROOT / "requirements.txt").read_text(encoding="utf-8"), re.M)
    assert listed and {_plain(name) for name in listed} <= _locked()


def test_a_missing_package_is_named_before_the_bot_starts(tmp_path, monkeypatch):
    listed = tmp_path / "requirements.txt"
    listed.write_text("# a comment\n\nrequests>=2.32.0\nno-such-package[extra]>=1.0  # why\nno_such_other\n")
    assert missing_packages(listed) == ["no-such-package", "no_such_other"]
    assert missing_packages(tmp_path / "not-there.txt") == []

    monkeypatch.setattr("src.core.boot.missing_packages", lambda: ["no-such-package"])
    with pytest.raises(RuntimeError, match="Packages are missing: no-such-package"):
        validate_dependencies(None)
