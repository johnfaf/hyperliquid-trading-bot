from dataclasses import replace
from datetime import UTC, datetime, timedelta
from hashlib import sha256

import pytest

from src.backtest import matched_trade_lab as lab
from src.backtest.candle_exit_replay import BAR_MS, HOUR_MS, Bar, Decision

START = datetime(2026, 11, 20, tzinfo=UTC)
END = START + timedelta(days=2)


def tape():
    begin, end = (int(d.timestamp()*1000) for d in (START, END))
    bars = [Bar(t, 100, 100.1, 99.9, 100., 1.) for t in range(begin-lab.WARMUP_BARS*BAR_MS, end, BAR_MS)]
    funding = {t: .0001 for t in range(begin, end, HOUR_MS)}
    signals = [Decision(0, 0., .005, "choppy")]*len(bars)
    i = lab.WARMUP_BARS
    signals[i] = Decision(1, .8, .005, "choppy")
    signals[i+lab.DAY_BARS] = Decision(1, .55, .005, "choppy")
    bars[i+2] = replace(bars[i+2], high=101.6, close=101.5)
    bars[i+3] = replace(bars[i+3], open=101.4, high=101.6)
    return bars, signals, funding


def test_exit_only_preserves_entry_and_filter_does_not_replace_skips():
    bars, signals, funding = tape()
    signals[lab.WARMUP_BARS+lab.DAY_BARS+1] = Decision(1, .95, .005, "choppy")
    result = lab.compare(bars, signals, funding, START, END)
    a, b = result["trace"]
    base = a["arms"]["baseline"]["base"]
    atr = a["arms"]["atr_exit_only"]["base"]
    assert (base["entry_bar"], base["entry_price"], base["units"]) == (atr["entry_bar"], atr["entry_price"], atr["units"])
    assert a["arms"]["entry_filter_only"]["base"] == base
    assert atr["exit_bar"] == a["signal_available_at_ms"]+2*BAR_MS
    assert atr["exit_reason"] == "stop_loss" and atr["pnl"] > 0
    assert b["arms"]["entry_filter_only"]["base"] is None
    assert result["summary"]["baseline"]["base"]["n"] == 2
    assert result["summary"]["cash"]["base"]["net_vs_cash"] == 0
    assert result["summary"]["entry_filter_only"]["base"]["matched_delta_vs_baseline"] == -b["arms"]["baseline"]["base"]["pnl"]
    assert a["arms"]["baseline"]["stress"]["entry_price"] > base["entry_price"]


def test_future_prices_cannot_change_earlier_generated_decisions():
    from src.backtest.candle_exit_replay import arena_decisions

    bars, _, _ = tape()
    shortened = [
        replace(bar, open=price, high=price+.3, low=price-.3, close=price+.05)
        for i, bar in enumerate(bars[:lab.WARMUP_BARS+5])
        for price in (100+i*.10 + (-.15 if i % 3 == 0 else .15),)
    ]
    value = arena_decisions("BTC", shortened)
    assert any(d.side for d in value)
    changed = [replace(b, open=110, high=113, low=108, close=112) for b in bars[len(shortened):]]
    generated = arena_decisions("BTC", shortened + changed)
    assert [(d.side, d.confidence, d.regime) for d in generated[:len(value)]] == [
        (d.side, d.confidence, d.regime) for d in value]
    assert [d.atr_pct for d in generated[30:len(value)]] == [d.atr_pct for d in value[30:]]


def test_frozen_plan_refuses_changed_early_and_historic_plans(tmp_path):
    doc = lab.plan(START.isoformat(), END.isoformat(), now=START-timedelta(days=1))
    raw = lab.encode_plan(doc)
    path = tmp_path/"plan.json"
    path.write_bytes(raw)
    digest = sha256(raw).hexdigest()
    assert lab.read_plan(path, digest, now=END) == (START, END)
    with pytest.raises(ValueError, match="not complete"):
        lab.read_plan(path, digest, now=START)
    with pytest.raises(ValueError, match="one full day"):
        lab.plan(START.isoformat(), END.isoformat(), now=START)
    path.write_bytes(raw+b"\n")
    with pytest.raises(ValueError, match="SHA-256"):
        lab.read_plan(path, digest, now=END)


def test_incomplete_funding_or_missing_candle_fails_closed():
    bars, signals, funding = tape()
    with pytest.raises(ValueError, match="incomplete"):
        lab.compare(bars[1:], signals[1:], funding, START, END)
    del funding[next(iter(funding))]
    with pytest.raises(ValueError, match="funding"):
        lab.compare(bars, signals, funding, START, END)
