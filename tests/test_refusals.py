"""Every reason the bot can write for turning a trade down has a name and a plain sentence."""
import ast
from pathlib import Path

import pytest

from src.data import refusals

ROOT = Path(__file__).resolve().parents[1]
ROUTES = [*(ROOT / "src/signals").rglob("*.py"), *(ROOT / "src/trading").rglob("*.py"),
          ROOT / "src/data/database.py", ROOT / "src/core/cycles/trading_cycle.py"]
REASON_ARGUMENT = {"_reject": 1, "PaperEntryBlocked": 0, "reject": 0, "_journal_entry_result": 3}


def _text(node):
    if isinstance(node, ast.JoinedStr):
        return "".join(str(part.value) if isinstance(part, ast.Constant) else "X1" for part in node.values)
    return node.value if isinstance(node, ast.Constant) and isinstance(node.value, str) else None


def written_reasons():
    for path in ROUTES:
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8-sig"))):
            if not isinstance(node, ast.Call):
                continue
            function = getattr(node.func, "attr", getattr(node.func, "id", ""))
            place = REASON_ARGUMENT.get(function)
            texts = [_text(node.args[place])] if place is not None and len(node.args) > place else []
            if function == "_journal_signal_final" or (function == "resolve" and "blocked" in map(_text, node.args)):
                texts += [_text(word.value) for word in node.keywords if word.arg == "reason"]
            yield from ((text, f"{path.relative_to(ROOT)}:{node.lineno}") for text in texts if text)


def test_no_refusal_in_the_code_is_without_a_name():
    found = dict(written_reasons())
    assert len(found) > 50  # the walk really finds them
    assert {where: text for text, where in found.items() if text not in ("X1", "X1: X1")
            and not refusals.explain(text).pattern} == {}


@pytest.mark.parametrize("reason, name", [
    ("Low confidence 14% < 40%", "low_confidence"),
    ("ev_below_threshold:ev=43.8bps<=thr=46.8bps (cost=31.2bps, p_win=0.50)", "ev_below_threshold"),
    ("score_too_low: 0.20 < 0.30", "score_too_low"),
    ("data_readiness_missing:volume_ratio", "data_missing"),
    ("watch_conflict: short against a bullish crossing", "watch_conflict"),
    ("Current market read blocks long: BTC is trending_down (72% sure)", "against_market"),
    ("detector_trending_down_blocks_long:0.81", "against_market"),  # written until December 2026
    ("Regime pauses breakout: BTC is ranging (conf 80%)", "regime_pause"),
    ("forecaster_bullish_blocks_short:0.71", "forecast_against"),
    ("Forecast crash blocks long entries (detector=trending_up, forecaster 80% sure)", "forecast_against"),
    ("missing_direction", "no_trend"),
    ("missing_price", "price_missing"),
    ("Recent copy_trade trades are underperforming (WR=20%, net=-12.00, n=9)", "past_losses"),
    ("Similar setups mostly lost money (WR=10%, avg PnL $-4.20, n=12)", "past_losses"),
    ("Source allocator paused copy_trade:0xab (paused)", "source_paused"),
    ("Calibration quarantine for options_flow", "quarantine"),
    ("Paper equity risk: peak_equity_drawdown_limit", "loss_limit"),
    ("portfolio_equity_risk: paper portfolio risk: daily_equity_loss_limit", "loss_limit"),
    ("Paper equity risk: equity_quotes_incomplete", "account_unavailable"),  # no loss: a price was missing
    ("portfolio_equity_risk: paper portfolio risk: equity_snapshot_stale", "account_unavailable"),
    ("reserved slots held for stronger arrivals (score 0.67 < 0.78)", "last_places"),
    ("replacement cap hit: 4/4 in last hour", "swapped_enough"),
    ("ETH in forced-exit cooldown (44m remaining)", "cooldown"),
    ("blocked immediate round-trip re-entry on ETH (long->short)", "cooldown"),
    ("watch_rotation_deferred", "no_swap"),
    ("Claude reject: the trend is over", "model_says_no"),
    ("HYPE short conflicts with recent bullish SMA24 crossover", "watch_conflict"),
    ("Memory block: Similar setups lost (WR=10%)", "past_losses"),
    ("Event risk: High-impact release imminent: CPI (12m)", "event_risk"),
    ("improvement 0.02 <= required threshold 0.10", "not_better"),
    ("BTC short is on the per-coin-side blocklist (PER_COIN_SIDE_BLOCKLIST)", "blocklist"),
    ("cycle_cap_4_reached", "cycle_cap"),
    ("open_error: RuntimeError", "open_failed"),
])
def test_the_numbers_of_the_moment_do_not_change_the_name(reason, name):
    rule = refusals.explain(reason)
    assert rule.name == name
    assert rule.title and rule.meaning.endswith(".")
    assert refusals.explain(name) is rule  # a counted name leads back to its sentence


def test_an_unknown_reason_keeps_its_words_and_loses_its_numbers():
    rule = refusals.explain("Moon phase 73% > 50% (full moon)")
    assert (rule.name, rule.title) == ("moon_phase", "Moon phase")
    assert "73%" in rule.meaning
    assert refusals.explain(rule.name).meaning == ""  # only the name is left of it: nothing more to say
    assert refusals.name(None) == refusals.name("") == "unknown"


def test_names_are_unique():
    assert len({rule.name for rule in refusals.KNOWN}) == len({rule.title for rule in refusals.KNOWN}) == len(refusals.KNOWN)
