"""The check of the entry rules sees what the bot sees, and its page shows what it measured."""
import json
from pathlib import Path

import numpy as np
import pytest

from scripts import check_entry_rules as check
from src.analysis.regime_detector import REGIME_STRATEGY_MAP, RegimeDetector
from src.backtest.history import BAR_MS

ROOT = Path(__file__).resolve().parents[1]
SAVED = json.loads((ROOT / "src/ui/v2/entry_rules.json").read_text(encoding="utf-8"))


def candles(rng, hours=100):
    """Made-up hours: some calm, some wild, some with a trend, some with hardly any trade."""
    swing, drift = 10 ** rng.uniform(-3.3, -1.0), rng.normal(0, 0.5) * rng.integers(0, 2)
    close = 100 * np.exp(np.cumsum(rng.normal(drift, 1, hours) * swing))
    open_ = np.r_[100, close[:-1]]
    high = np.maximum(open_, close) * (1 + abs(rng.normal(0, swing, hours)))
    low = np.minimum(open_, close) * (1 - np.minimum(abs(rng.normal(0, swing, hours)), 0.5))
    volume = rng.lognormal(0, 1, hours)
    if rng.random() < 0.15:
        volume[-6:] *= 0.02
    return open_, high, low, close, volume


def test_the_check_reads_the_market_phase_exactly_like_the_bot():
    rng, detector, seen = np.random.default_rng(3), RegimeDetector(exchange_agg=object()), set()
    for i in range(400):
        open_, high, low, close, volume = candles(rng)
        names = ("open", "high", "low", "close", "volume")
        bot = detector.detect_regime(f"C{i}", [dict(zip(names, map(float, bar))) for bar in zip(open_, high, low, close, volume)])
        found = check.market_phase(high, low, close, volume)
        assert (found["phase"][-1], found["sure"][-1]) == (bot.regime.value, pytest.approx(bot.confidence)), i
        seen.add((bot.regime.value, bot.lookback_mode))
    assert {phase for phase, _ in seen} == {"trending_up", "trending_down", "ranging", "volatile", "low_liquidity", "unknown"}
    assert {mode for _, mode in seen} == {"high_vol_fast", "low_vol_slow", "normal"}


def test_the_page_shows_the_saved_numbers():
    page = " ".join((ROOT / "docs/entry-rules.md").read_text(encoding="utf-8").split())
    before, today = SAVED["refused"]["before"], SAVED["refused"]["today"]
    for text in (
        check.show(SAVED["rows"]), f"{len(SAVED['coins'])} coins", f"{SAVED['coin_hours']:,} finished hours",
        f"refused a long in {before['long']:.0%} of all hours and a short in {before['short']:.0%}. In {before['one']:.0%}",
        f"Today it is {today['long']:.0%}, {today['short']:.0%} and {today['one']:.0%}.",
        f"a long made {SAVED['average']['long']['24']:+.0f} after 24 hours, a short {SAVED['average']['short']['24']:+.0f}",
    ):
        assert " ".join(text.split()) in page
    assert sorted(page.split("--coins ")[1].split()[0].split(",")) == SAVED["coins"]


def test_the_rules_in_the_table_are_those_of_the_bot():
    from src.signals.decision_firewall import DecisionFirewall

    assert DecisionFirewall({}).entry_max_price_extension_pct == check.STEEP
    assert {"breakout", "trend_following", "momentum_long"} <= set(REGIME_STRATEGY_MAP[check.FLAT]["pause"])
    assert all("mean_reversion" in REGIME_STRATEGY_MAP[phase]["pause"] for phase in (check.UP, check.DOWN))
    names = [row["name"] for row in SAVED["rows"]]
    assert len(names) == len(set(names))


def test_a_rule_that_touches_worse_entries_gets_a_low_t():
    rng = np.random.default_rng(1)
    week, touched = np.repeat(np.arange(100), 50), rng.random(5000) < 0.3
    result = rng.normal(0, 50, 5000) - 20 * touched
    result[:7] = np.nan  # the end of the archive has no result yet
    mean, others, t = check.compare(result, week, touched, np.ones(5000, bool))
    assert mean < others - 15 and t < -8
    assert check.compare(-result, week, touched, np.ones(5000, bool))[2] == pytest.approx(-t)
    # Weeks in which everything moved together are one observation each, not fifty.
    shared = np.repeat(rng.normal(0, 50, 100), 50)
    assert abs(check.compare(shared, week, week % 2 == 0, np.ones(5000, bool))[2]) < 3


def test_from_the_archive_to_the_table(tmp_path, capsys):
    rng, bars = np.random.default_rng(2), 60 * 288
    for coin in ("BTC", "ETH", "SOL"):
        close = 100 * np.exp(np.cumsum(rng.normal(0, 0.004, bars)))
        open_ = np.r_[100, close[:-1]]
        times = np.arange(bars) * BAR_MS + 1_577_836_800_000
        np.savez(tmp_path / f"{coin}.npz", time=times, open=open_, close=close, high=np.maximum(open_, close),
                 low=np.minimum(open_, close), volume=rng.lognormal(0, 1, bars), funding_time=times[::96],
                 funding_rate=rng.normal(0, 0.0006, len(times[::96])))
    assert check.main(["--folder", str(tmp_path), "--json", str(tmp_path / "out.json")]) == 0
    saved, printed = json.loads((tmp_path / "out.json").read_text()), capsys.readouterr().out
    assert (saved["coins"], saved["first"]) == (["BTC", "ETH", "SOL"], "2020-01-05")
    assert [row["name"] for row in saved["rows"]] == [row["name"] for row in SAVED["rows"]]
    assert check.show(saved["rows"]) in printed
    assert saved["refused"]["today"]["one"] < saved["refused"]["before"]["one"]


def test_it_asks_for_the_big_coins(tmp_path, capsys):
    with pytest.raises(SystemExit):
        check.main(["--folder", str(tmp_path)])
    assert "no history for BTC, ETH, SOL" in capsys.readouterr().err
