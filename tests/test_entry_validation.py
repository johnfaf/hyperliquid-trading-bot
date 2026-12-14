from hashlib import sha256
from io import BytesIO
import json
from zipfile import ZipFile

import pytest

from scripts import run_entry_validation as cli
from scripts.entry_validation_data import load_year, parse
from scripts.pressure_bars import Bar
from src.backtest.entry_validation import (
    DAY, HOUR, MINUTE, RULES, SETTLEMENT, Trade, evaluate, market, nominate, reasons, reserve, score, signals,
)
from src.backtest.pressure_shadow import CAPITAL

T = 7 * DAY + 10 * MINUTE


def bar(px):
    return Bar(px, px + 1., px - 1., px, 100., 50.)


def history():
    return {"btc": {u: bar(50000.) for u in range(T - DAY - MINUTE, T + MINUTE, MINUTE)},
            "eth": {T - 5 * MINUTE: 2000., T - 4 * HOUR - 5 * MINUTE: 2000.},
            "funding": {T - 10 * MINUTE: .0002}}


def test_decisions_only_use_completed_bars_and_prior_funding():
    data = history()
    btc = data["btc"]
    btc[T - 16 * MINUTE] = bar(50150.)
    btc[T] = bar(50020.)._replace(taker_buy_usd=40., low=49950.)
    btc[T - 4 * HOUR - MINUTE] = btc[T - DAY - MINUTE] = bar(48000.)
    before = signals(data, T, False)
    assert before == {"pressure_short": 0, "pressure_long": 0, "exhaustion": 1, "sweep": 1,
                      "relative_strength": 1, "slow_momentum": 1, "compression": 0, "funding_fade": -1}
    btc[T + MINUTE] = bar(1.)
    data["funding"][T - 10 * MINUTE + SETTLEMENT] = -.01
    data["eth"][T] = 300.
    assert signals(data, T, False) == before


def test_compression_excludes_confirmation_and_double_sweeps():
    data = history()
    for i in range(1, 5):
        data["btc"][T - (i * 15 + 1) * MINUTE] = bar(50000.)._replace(high=50050., low=49950.)
    data["btc"][T] = bar(49990.)._replace(taker_buy_usd=35., low=49900., high=50100.)
    decision = signals(data, T, True)
    assert decision["compression"] == -1
    assert decision["sweep"] == 0
    assert decision["pressure_short"] == -1 and decision["pressure_long"] == 1


def test_no_overlap_or_cross_year_labels():
    choices = dict.fromkeys(RULES, 1)
    legs, counts = reserve([(T, choices), (T + 25 * MINUTE, choices), (T + 5 * HOUR, choices)], T + 6 * HOUR)
    assert len(legs["pressure_short"]) == 3
    assert counts["slow_momentum"] == {"reserved": 1, "occupied": 1, "boundary": 1}
    assert legs["slow_momentum"][0].entry == T + MINUTE
    with pytest.raises(ValueError, match="unordered"):
        reserve([(T, choices), (T, choices)], T + HOUR)


@pytest.mark.parametrize("side", [-1, 1])
def test_taker_costs_size_cashflows_and_funding_sign(side):
    h = T - 10 * MINUTE
    legs = [Trade(h - 2 * MINUTE, h - MINUTE, h + MINUTE, side)]
    data = {"btc": {u: bar(50_000.) for u in (h - MINUTE, h, h + MINUTE)}, "funding": {h: .001}}
    row = market(data, legs[0], CAPITAL, "stress", .5, peak=CAPITAL)
    qty = row["quantity"]
    entry = (50_000 + side * .5) * (1 + side * .0004)
    exit_ = (50_000 - side * .5) * (1 - side * .0004)
    assert qty * entry * 1.00045 <= CAPITAL < (qty + .00001) * entry * 1.00045
    assert row["funding"] == pytest.approx(side * qty * 50)
    assert row["net"] == pytest.approx(qty * (side * (exit_ - entry - 50) - (exit_ + entry) * .00045))
    assert row["net"] == pytest.approx(row["gross"] - sum(row[k] for k in ("fees", "spread", "funding", "slippage")))
    del data["funding"][h]
    with pytest.raises(KeyError):
        evaluate(data, legs, "base", .5)


def test_intrabar_risk_does_not_change_fills_or_read_exit_bar_extremes():
    data = {"btc": {T: bar(50000.), T + MINUTE: bar(51000.)}, "funding": {}}
    trades = [Trade(T - MINUTE, T, T + MINUTE, 1)]
    base = evaluate(data, trades, "stress", .5)
    data["btc"][T + MINUTE] = bar(51000.)._replace(low=1.)
    assert evaluate(data, trades, "stress", .5) == base
    data["btc"][T] = bar(50000.)._replace(high=55000., low=45000.)
    risk = evaluate(data, trades, "stress", .5)
    assert risk["adverse_pct"] > 18 and base["adverse_pct"] < 1
    assert risk["net"] == base["net"] and risk["closed_drawdown"] == 0


def test_dropping_winners_resizes_and_does_not_unlock_other_trades():
    trades = [Trade(t - MINUTE, t, t + MINUTE, 1) for t in range(T, T + 6 * HOUR, HOUR)]
    data = {"btc": {}, "funding": {}}
    for trade in trades:
        data["btc"][trade.entry] = bar(50000.)
        data["btc"][trade.exit] = bar(49000. if trade == trades[-1] else 51000.)
    result = score(data, trades, .5, 0., 0.)
    assert result["stress"]["without_five"] == evaluate(data, trades[-1:], "stress", .5)["net"]
    assert "top_five" in result["failed"] and "sample" in result["failed"]


def test_passive_comparison_includes_expiries_without_conditioning_control():
    t = T + HOUR
    btc = {}
    for stamp in (T, t):
        btc[stamp - 16 * MINUTE] = bar(50200.)
        btc[stamp - MINUTE] = bar(50000.)
        btc[stamp] = bar(49980.)._replace(taker_buy_usd=20.)
        for i in range(1, 16):
            btc[stamp + i * MINUTE] = bar(49980.)
    btc[T + MINUTE] = bar(49980.)._replace(high=50000.)
    btc[t + 15 * MINUTE] = bar(49800.)
    trades = [Trade(u, u + MINUTE, u + 15 * MINUTE, -1) for u in (T, t)]
    taker = evaluate({"btc": btc, "funding": {}}, trades, "base", .5)
    passive = cli.pressure_test(btc, trades, taker, "base")
    assert passive["states"] == {"priced": 1, "expired": 1}
    assert passive["groups"]["expired"]["after_expiry_short_bps"] > 0
    assert passive["selection_usd"] == pytest.approx(-taker["fills"][1]["net"])
    assert passive["selection_usd"] + passive["execution_and_sizing_usd"] == pytest.approx(passive["lift_usd"])


def test_gates_are_strict_and_cash_is_a_real_outcome():
    good = {"trades": 100, "days": 30, "net": 900., "profit_factor": 1.3, "adverse_pct": 8.,
            "return_pct": 9., "without_five": 241., "paired_bands_bps": {"signal": [1., 2.], "lift": [1., 3.]}}
    assert not reasons(good, 240., .5)
    bad = {**good, "profit_factor": 1.25, "adverse_pct": 10., "without_five": 240., "paired_bands_bps": None}
    assert set(reasons(bad, 240., 2.)) == {"factor", "drawdown", "top_five", "uncertainty", "benchmark"}
    rows = {k: {"failed": ["costs"], "stress": {"net": 5000}} for k in RULES}
    assert nominate(rows) == "cash"
    rows["compression"] = {"failed": [], "stress": good}
    assert nominate(rows) == "compression"


def test_archive_gaps_duplicates_and_manifest_tampering(tmp_path):
    def read(stamps):
        stream = BytesIO()
        with ZipFile(stream, "w") as z:
            z.writestr("a.csv", "".join(f"{stamp},8,0.001\n" for stamp in stamps))
        return list(parse(stream.getvalue(), "a.zip", "funding", SETTLEMENT, 0, 2 * SETTLEMENT))

    assert read([3, SETTLEMENT + 2]) == [(0, .001), (SETTLEMENT, .001)]
    for stamps in ([0], [0, 1], [0, SETTLEMENT + MINUTE], [SETTLEMENT]):
        with pytest.raises(ValueError):
            read(stamps)
    (tmp_path / "archives.json").write_bytes(b"{}")
    with pytest.raises(ValueError, match="manifest"):
        load_year(tmp_path, sha256(b"not the manifest").hexdigest(), 2024)


def test_no_switch_to_a_better_later_candidate(tmp_path, monkeypatch):
    out = tmp_path / "results"
    def load(folder, digest, year):
        if year > 2024:
            assert json.loads((out / "decision.json").read_bytes())["nominee"] == "sweep"
        return {}, year, None

    def study(data, year, end, months):
        winner = "sweep" if year == 2024 else "compression"
        return {"rules": {k: {"failed": [] if k == winner else ["costs"], "stress": {"net": 1}} for k in RULES}}

    monkeypatch.setattr(cli, "load_year", load)
    monkeypatch.setattr(cli, "study", study)
    verdict = cli.run(tmp_path, "pin", out)
    assert verdict["verdict"] == "cash" and not verdict["live_approved"] and not verdict["paper_approved"]
    with pytest.raises(FileExistsError):
        cli.run(tmp_path, "pin", out)
