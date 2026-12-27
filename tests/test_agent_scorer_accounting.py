"""Phase 5: agent_scorer accounting invariants.

Production audit found 12 rows in agent_scores breaking basic
math: strategy:unknown had ``total_signals=0`` and
``correct_signals=103``; momentum_short had ``accuracy=100%`` even
though ``correct_signals=6, total_signals=7`` (math: 86%).  Root
cause: ``record_outcome`` was sometimes called for source_keys
whose ``record_signal`` had never run (live_orphan, mis-tagged
copy_trade flows, untagged strategies), creating a fresh score and
incrementing ``correct_signals`` without any history entry --
which then left ``_recalculate`` reading an empty completed-trades
set.
"""
from __future__ import annotations

import pytest


@pytest.fixture
def scorer(monkeypatch):
    """A clean AgentScorer with the DB save path stubbed out."""
    from src.signals.agent_scoring import AgentScorer

    s = AgentScorer()

    # Strip the DB upsert so tests stay self-contained.
    monkeypatch.setattr(s, "_save_score", lambda source_key: None)
    return s


# ── Invariants ──────────────────────────────────────────────────


def test_record_outcome_without_prior_signal_keeps_n_ge_corr(scorer):
    """Prod bug repro: record_outcome on a fresh source_key would
    previously yield total_signals=0, correct_signals=1.  After the
    fix total_signals must be >= correct_signals."""
    src = "strategy:unknown"
    scorer.record_outcome(src, "sig-1", pnl=1.5)
    s = scorer.scores[src]
    assert s.correct_signals == 1
    assert s.total_signals >= s.correct_signals, (
        f"Invariant broken: corr={s.correct_signals} > total={s.total_signals}"
    )


def test_corr_gt_total_pattern_is_unreachable_after_fix(scorer):
    """Hammer 5 outcomes onto a fresh source -- the prod pattern
    (n=0, corr=103, strategy:unknown) should be impossible."""
    src = "live_orphan"
    for i in range(5):
        scorer.record_outcome(src, f"sig-{i}", pnl=1.0 if i % 2 else -1.0)
    s = scorer.scores[src]
    assert s.total_signals >= s.correct_signals
    assert s.total_signals >= 5  # at least one per synthesised entry


def test_accuracy_matches_correct_over_total(scorer):
    """Prod bug repro: momentum_short had acc=100% despite 6/7.
    After each outcome, accuracy must match the running ratio."""
    src = "strategy:momentum_short"
    # 6 wins, 1 loss
    for i in range(6):
        scorer.record_signal(src, {"coin": "BTC", "side": "short", "confidence": 0.5})
        scorer.record_outcome(src, _signal_id_for(scorer, src, i + 1), pnl=1.0)
    scorer.record_signal(src, {"coin": "BTC", "side": "short", "confidence": 0.5})
    scorer.record_outcome(src, _signal_id_for(scorer, src, 7), pnl=-1.0)

    s = scorer.scores[src]
    assert s.total_signals == 7
    assert s.correct_signals == 6
    # Accuracy must equal 6/7 ~= 0.857, not stuck at 100% or 0%.
    assert abs(s.accuracy - (6 / 7)) < 0.01, (
        f"accuracy={s.accuracy:.4f}, expected ~0.857"
    )


def test_record_outcome_matching_signal_id_still_works(scorer):
    """Back-compat: when signal_id matches a history entry, the old
    path is taken (no synthetic entry needed)."""
    src = "strategy:momentum_long"
    signal_id = scorer.record_signal(src, {"coin": "ETH", "side": "long", "confidence": 0.6})
    scorer.record_outcome(src, signal_id, pnl=2.0)
    s = scorer.scores[src]
    history = scorer._trade_history[src]
    assert len(history) == 1
    assert history[0]["pnl"] == 2.0
    assert history[0]["correct"] is True
    assert "synthetic_signal" not in history[0]
    assert s.total_signals == 1 and s.correct_signals == 1


# ── Helpers ─────────────────────────────────────────────────────


def _signal_id_for(scorer, src, n):
    """Return the n-th signal_id record_signal wrote for ``src``."""
    history = scorer._trade_history[src]
    return history[n - 1]["signal_id"]


def test_an_outcome_reported_twice_counts_once(scorer):
    """The trader that closed a position and the trading cycle both reported it."""
    src = "strategy:told_twice"
    first = scorer.record_signal(src, {"coin": "BTC", "side": "long", "confidence": 0.5})
    second = scorer.record_signal(src, {"coin": "BTC", "side": "long", "confidence": 0.5})
    for _ in range(2):
        scorer.record_outcome(src, first, pnl=4.0, return_pct=0.02)
        scorer.record_outcome(src, second, pnl=-1.0, return_pct=-0.01)
    s = scorer.scores[src]
    assert (s.total_signals, s.correct_signals, s.total_pnl) == (2, 1, 3.0)
    assert s.total_return == pytest.approx(0.01)


def test_outcomes_without_a_signal_id_are_separate_trades(scorer):
    for pnl in (1.0, -2.0):
        scorer.record_outcome("strategy:no_id", "", pnl=pnl)
    assert [entry["pnl"] for entry in scorer._trade_history["strategy:no_id"]] == [1.0, -2.0]


def test_a_restart_changes_nothing():
    """What is not in the table was read as zero after a restart, which paused every source in the red."""
    from src.data import database as db
    from src.signals.agent_scoring import AgentScorer

    db.init_db()
    src = "strategy:restarted"
    before = AgentScorer()
    for n in range(36):  # half right, slightly in the red
        pnl = 3.0 if n % 2 else -4.0
        before.record_outcome(src, before.record_signal(src, {"coin": "BTC", "side": "long"}), pnl=pnl, return_pct=pnl / 100)
    with db.get_connection() as conn:  # what the double count left behind on servers
        conn.execute("UPDATE agent_scores SET correct_signals = 36, total_pnl = -36 WHERE source_key = ?", (src,))
    after = AgentScorer()
    assert after.get_source_policy(src) == before.get_source_policy(src)
    assert after.get_source_policy(src)["status"] == "active" and after.get_source_policy(src)["win_rate"] == 0.5
    assert (after.scores[src].correct_signals, after.scores[src].total_pnl) == (18, -18.0)


@pytest.fixture
def results(scorer):
    def finish(src, returns):
        for value in returns:
            scorer.record_outcome(src, "", pnl=value * 1_000, return_pct=value)
        return scorer.get_source_policy(src)
    return finish


def test_a_new_source_trades_smaller_and_less(scorer, results):
    policy = results("strategy:new", [-0.02] * 29)  # nothing but losses, but too few to tell
    assert (policy["status"], policy["blocked"], policy["dynamic_weight"]) == ("warmup", False, 0.5)
    assert (policy["size_multiplier"], policy["max_signals_per_day"]) == (scorer.new_size_multiplier, scorer.new_max_per_day)
    assert scorer.get_source_policy("strategy:never_seen")["status"] == "warmup"


def test_a_source_pauses_only_when_its_trades_clearly_lost_money(results):
    paused = results("strategy:bad", [0.004, 0.004, 0.004, -0.03] * 15)     # won 75%, lost 0.45% each
    assert (paused["status"], paused["blocked"], paused["size_multiplier"]) == ("paused", True, 0.5)
    fine = results("strategy:rare_wins", [0.05, -0.02, -0.02] * 12)          # won 33%, made 0.33% each
    assert (fine["status"], fine["blocked"], fine["size_multiplier"]) == ("active", False, 1.0)
    assert paused["dynamic_weight"] < 0.5 < fine["dynamic_weight"]


def test_the_trust_moves_a_confidence_only_a_little(scorer, results):
    from types import SimpleNamespace

    results("strategy:great", [0.05, 0.04] * 20)
    results("strategy:awful", [-0.05, -0.04] * 20)
    ideas = [SimpleNamespace(source="strategy", strategy_type=kind, confidence=0.6) for kind in ("great", "awful", "unseen")]
    scorer.apply_weights_to_signals(ideas)
    assert [idea.confidence for idea in ideas] == pytest.approx([0.61, 0.51, 0.56])
    assert [idea.source_accuracy for idea in ideas] == pytest.approx([0.625, 0.375, 0.5])


def test_the_policy_can_be_switched_off():
    from src.signals.agent_scoring import AgentScorer

    scorer = AgentScorer({"policy_enabled": False})
    scorer._save_score = lambda source_key: None
    for _ in range(40):
        scorer.record_outcome("strategy:off", "", pnl=-20.0, return_pct=-0.02)
    policy = scorer.get_source_policy("strategy:off")
    assert (policy["status"], policy["blocked"], policy["size_multiplier"], policy["max_signals_per_day"]) == ("active", False, 1.0, 0)
