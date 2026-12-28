"""A setting that nobody reads, that is set twice or that the README describes wrongly misleads whoever changes it."""
from __future__ import annotations

import ast
import json
import os
import re
import subprocess
import sys
from collections import Counter
from pathlib import Path

import pytest

import config
from src.core.health_registry import SubsystemHealthRegistry, registry
from src.core.subsystem_registry import build_subsystems

ROOT = Path(__file__).resolve().parents[1]
CODE = [ROOT / "main.py", ROOT / "cli.py", *sorted((ROOT / "src").rglob("*.py")), *sorted((ROOT / "scripts").rglob("*.py"))]


def assigned(tree) -> Counter:
    return Counter(t.id for node in tree.body if isinstance(node, ast.Assign) for t in node.targets if isinstance(t, ast.Name))


def names_in(path: Path) -> set:
    """Names the code uses.  Those in comments and texts do not count, a setting read by its name in quotes does."""
    found = set()
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8-sig"))):
        if isinstance(node, ast.Attribute):
            found.add(node.attr)
        elif isinstance(node, ast.alias):
            found.add(node.name)
        elif isinstance(node, ast.Constant) and isinstance(node.value, str) and node.value.isupper():
            found.add(node.value)
    return found


def test_every_setting_is_set_once_and_read():
    tree = ast.parse((ROOT / "config.py").read_text(encoding="utf-8"))
    settings = assigned(tree)
    assert {name for name, times in settings.items() if times > 1} == set()
    used = {node.id for node in ast.walk(tree) if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load)}
    used = used.union(*(names_in(path) for path in CODE))
    assert {name for name in settings if not name.startswith("_")} - used == set()


@pytest.fixture(scope="module")
def real():
    """The numbers in config.py as they are if nobody sets anything."""
    clean = {key: value for key, value in os.environ.items() if key in ("PATH", "HOME", "SYSTEMROOT")}
    out = subprocess.run(
        [sys.executable, "-c", "import json, config; print(json.dumps({k: v for k, v in vars(config).items()"
         " if k.isupper() and isinstance(v, (int, float))}))"],
        cwd=ROOT, env={**clean, "PYTHON_DOTENV_DISABLED": "1"}, capture_output=True, text=True, check=True, timeout=60,
    ).stdout
    return json.loads(out.strip().splitlines()[-1])


def test_a_number_that_makes_no_sense_falls_back_to_the_default(real):
    checks = next(node.value for node in ast.walk(ast.parse((ROOT / "config.py").read_text(encoding="utf-8")))
                  if isinstance(node, ast.Assign) and getattr(node.targets[0], "id", "") == "rules")
    rows = [[eval(compile(ast.Expression(part), "config.py", "eval")) for part in row.elts] for row in checks.elts]
    assert len(rows) > 100
    assert {name: (fallback, real[name]) for name, _low, _high, fallback in rows if fallback != pytest.approx(real[name])} == {}


def test_the_readme_names_the_real_defaults(real):
    text = (ROOT / "README.md").read_text(encoding="utf-8")
    said = re.findall(r"^\| `([A-Z][A-Z0-9_]+)` \| `(true|false|-?[\d_.]+)` \|", text, re.M)
    said += re.findall(r"^([A-Z][A-Z0-9_]+) = (-?[\d_.]+)", text, re.M)
    assert len(said) > 30
    wrong = {name: (value, real[name]) for name, value in said if name in real and json.loads(value.replace("_", "")) != real[name]}
    assert wrong == {}


@pytest.fixture
def built(monkeypatch):
    monkeypatch.setattr(config, "FUNDING_RISK_ENABLED", False)
    monkeypatch.setattr(config, "FUNDING_NEGATIVE_THRESHOLD", -0.0007)
    monkeypatch.setattr(config, "FUNDING_POSITIVE_THRESHOLD", 0.0009)
    monkeypatch.setattr(config, "KELLY_MULTIPLIER", 0.1)
    monkeypatch.setattr("src.data.hyperliquid_client._post", lambda *args, **kwargs: None)  # no network
    return build_subsystems(registry, {"decision_firewall", "kelly_sizer"})


@pytest.mark.parametrize("switch, part, slot", [("OPTIONS_FLOW_ENABLED", "options_flow", "options_scanner"),
                                               ("POLYMARKET_ENABLED", "polymarket", "polymarket"),
                                               ("EVENT_SCANNER_ENABLED", "event_scanner", "event_scanner")])
def test_a_scanner_that_is_switched_off_is_not_built(monkeypatch, switch, part, slot):
    """The first two switches stood in the README, and the scanners ran whatever they said."""
    monkeypatch.setattr("src.data.hyperliquid_client._post", lambda *args, **kwargs: None)
    for wanted in (True, False):
        monkeypatch.setattr(config, switch, wanted)
        health = SubsystemHealthRegistry()
        assert (getattr(build_subsystems(health, {"decision_firewall", part}), slot) is not None) is wanted
        status = health.get_status(part)
        assert (status.state.value, status.reason) == (("HEALTHY", "") if wanted else ("DISABLED", f"{switch} is false."))
        assert wanted or not status.affects_trading


def test_documented_switches_reach_what_they_switch(built):
    assert built.firewall.funding_risk_enabled is False
    assert (built.firewall.funding_negative_threshold, built.firewall.funding_positive_threshold) == (-0.0007, 0.0009)
    assert built.kelly_sizer.kelly_multiplier == 0.1
