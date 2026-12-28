"""Why-not-trading rollup over decision_snapshots."""
from __future__ import annotations

import src.data.decision_journal as dj
from src.data.decision_journal import _summarize_decision_rows, _summary_line


def test_counts_executed_rejected_other_and_reasons():
    rows = [
        {"final_status": "paper_opened", "paper_trade_id": 12,
         "rejection_reason": None, "source": "copy_trade", "coin": "BTC"},
        {"final_status": "candidate", "paper_trade_id": None,
         "rejection_reason": "rejected_exposure", "source": "options_flow", "coin": "BTC"},
        {"final_status": "rejected", "paper_trade_id": None,
         "rejection_reason": "rejected_exposure", "source": "options_flow", "coin": "ETH"},
        {"final_status": "rejected", "paper_trade_id": None,
         "rejection_reason": "rejected_source_policy", "source": "strategy", "coin": "SOL"},
        {"final_status": "candidate", "paper_trade_id": None,
         "rejection_reason": "", "firewall_decision": "approved",
         "source": "x", "coin": "X"},  # neither executed nor a real reject
    ]
    s = _summarize_decision_rows(rows, window_hours=6)
    assert s["available"] is True
    assert s["total"] == 5
    assert s["executed"] == 1
    assert s["rejected"] == 3
    assert s["other"] == 1
    assert s["reasons"] == [("rejected_exposure", 2), ("rejected_source_policy", 1)]
    assert (s["different"], s["different_by_reason"]) == (5, {"rejected_exposure": 2, "rejected_source_policy": 1})
    assert s["by_source"][0] == {"source": "options_flow", "ideas": 2, "executed": 0,
                                 "reasons": [("rejected_exposure", 2)]}
    assert s["latest"]["rejected_exposure"]["coin"] == "BTC"   # the newest row comes first


def test_one_rule_counts_as_one_reason_whatever_its_numbers():
    rows = [{"final_status": "rejected", "rejection_reason": reason, "source": "of", "coin": "BTC"} for reason in (
        "Low confidence 14% < 40%", "Low confidence 31% < 40%",
        "Max positions for BTC (3/3)", "Max positions reached (8/8)",
        "Current market read blocks long: best read is short", "Current market read blocks short: different detail",
    )]
    assert _summarize_decision_rows(rows, window_hours=6)["reasons"] == [
        ("low_confidence", 2), ("position_limit", 2), ("against_market", 2)]


def test_the_same_idea_in_every_cycle_is_one_idea():
    """25 refusals in two hours were four ideas; one short from the options market alone made 18 of them."""
    again = {"final_status": "rejected", "rejection_reason": "Low confidence 14% < 40%", "source": "options_flow",
             "source_key": "options_flow:eth", "coin": "ETH", "side": "short"}
    s = _summarize_decision_rows([again] * 18 + [{**again, "side": "long"}, {**again, "coin": "BTC", "source_key": "options_flow:btc"}],
                                 window_hours=2)
    assert (s["total"], s["different"], s["different_by_reason"]) == (20, 3, {"low_confidence": 3})
    assert "20 candidates (3 different) -> 0 executed, 20 rejected" in _summary_line(s)


def test_summary_line_is_compact_and_safe():
    s = _summarize_decision_rows(
        [{"final_status": "rejected", "rejection_reason": "rejected_exposure",
          "source": "of", "coin": "BTC"}],
        window_hours=6,
    )
    line = _summary_line(s)
    assert "Decision summary (6h)" in line
    assert "rejected_exposure x1" in line
    assert "unavailable" in _summary_line({"available": False})


def test_summarize_recent_decisions_is_best_effort(monkeypatch):
    """A missing/broken decision_snapshots table must yield
    available=False, never raise into the trading cycle."""
    monkeypatch.setattr(dj, "_enabled", lambda: True)

    class _Boom:
        def __enter__(self):
            raise RuntimeError("no decision_snapshots table")

        def __exit__(self, *a):
            return False

    import src.data.database as db
    monkeypatch.setattr(db, "get_connection", lambda **k: _Boom())

    out = dj.summarize_recent_decisions(hours=6)
    assert out["available"] is False
