"""Reductions of an idea's confidence must not pile up until every idea of a source looks the same.

It happened once: a cap on the market phase, a penalty for the source's side and a blend with the source's rating, one
after the other, put every copied trade at 0.43, just below the 0.45 that was asked for, whatever the idea was.
"""
from __future__ import annotations

import re
from pathlib import Path
from types import SimpleNamespace

import pytest

from src.signals.agent_scoring import AgentScorer
from src.signals.decision_firewall import DecisionFirewall

SRC = Path(__file__).resolve().parents[1] / "src"


@pytest.mark.parametrize("results", [[], [-0.02] * 60, [0.02] * 60], ids=["new", "only losses", "only wins"])
def test_the_record_of_a_source_does_not_drown_its_ideas(results):
    scorer = AgentScorer()
    scorer._save_score = lambda _source: None
    for result in results:
        scorer.record_outcome("options_flow:options_momentum", "", 100 * result, result)
    strong, fair = (SimpleNamespace(source="options_flow", strategy_type="options_momentum", confidence=c) for c in (0.85, 0.5))
    scorer.apply_weights_to_signals([strong, fair])
    asked = DecisionFirewall({}).min_confidence
    assert strong.confidence - fair.confidence == pytest.approx(0.6 * 0.35)
    assert fair.confidence > asked + 0.04
    assert strong.confidence * 0.7 > asked  # even when other ideas want the opposite side (llm_filter.py)


def test_no_further_place_shrinks_the_confidence():
    """Look at the whole chain before you add one: what the others leave must still tell a good idea from a weak one."""
    places = [f"{path.relative_to(SRC)}: {line.strip()}" for path in sorted(SRC.rglob("*.py"))
              for line in path.read_text(encoding="utf-8-sig").splitlines() if re.search(r"\bconfidence\s*\*=", line)]
    assert places == ["signals/llm_filter.py: confidence *= 0.7"]
