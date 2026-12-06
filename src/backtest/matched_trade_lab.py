"""Matched BTC entry/exit replay, with one independently sized opportunity per UTC day."""
from bisect import bisect_left
from collections import defaultdict
from datetime import UTC, datetime, timedelta
from hashlib import sha256
import json
from math import fsum, isfinite
from pathlib import Path

from src.analysis.scalping_audit import concentration
from src.backtest.candle_exit_replay import (
    BAR_MS, BASE_SLIPPAGE_BPS, HOUR_MS, MAX_HOLD_BARS, POSITION_FRACTION,
    STRESS_SLIPPAGE_BPS, TAKER_FEE, Decision, simulate,
)

DAY_MS = 86_400_000
DAY_BARS = DAY_MS // BAR_MS
WARMUP_BARS = 100
CAPITAL = 1000.
CONFIDENCE = .60
PROTOCOL = "btc-matched-entry-exit-v1"
ARMS = ("baseline", "entry_filter_only", "atr_exit_only", "cash")
SOURCES = (
    "src/analysis/scalping_audit.py",
    "src/backtest/matched_trade_lab.py", "src/backtest/candle_exit_replay.py",
    "src/backtest/candle_backtester.py", "src/signals/alpha_arena.py",
    "scripts/run_matched_trade_lab.py", "scripts/run_hyperliquid_exit_replay.py",
)


def protocol_digest():
    root = Path(__file__).resolve().parents[2]
    return sha256(b"".join(
        name.encode() + b"\0" + (root / name).read_text(encoding="utf-8").encode() + b"\0"
        for name in SOURCES
    )).hexdigest()


def _utc(value):
    parsed = datetime.fromisoformat(value)
    if parsed.utcoffset() != timedelta(0):
        raise ValueError("timestamps must have a UTC offset")
    return parsed.astimezone(UTC)


def _window(start, end):
    duration = end - start
    if any(t != t.replace(hour=0, minute=0, second=0, microsecond=0) for t in (start, end)):
        raise ValueError("comparison windows must use UTC midnight boundaries")
    if not timedelta(days=1) <= duration <= timedelta(days=45):
        raise ValueError("comparison windows must span 1-45 days")


def plan(start, end, *, now):
    start, end = _utc(start), _utc(end)
    _window(start, end)
    if now.utcoffset() is None or start < now + timedelta(days=1):
        raise ValueError("declare the plan at least one full day before the holdout starts")
    return {"protocol": PROTOCOL, "code": protocol_digest(), "frozen_at": now.astimezone(UTC).isoformat(),
            "start": start.isoformat(), "end_exclusive": end.isoformat()}


def encode_plan(document):
    return (json.dumps(document, sort_keys=True, separators=(",", ":")) + "\n").encode("ascii")


def read_plan(path, expected_sha, *, now):
    with Path(path).open("rb") as source:
        raw = source.read(1025)
    if len(raw) > 1024 or sha256(raw).hexdigest() != expected_sha:
        raise ValueError("plan does not match the independently pinned SHA-256")
    doc = json.loads(raw)
    if not isinstance(doc, dict) or set(doc) != {"protocol", "code", "frozen_at", "start", "end_exclusive"}:
        raise ValueError("invalid plan document")
    if doc["protocol"] != PROTOCOL or doc["code"] != protocol_digest():
        raise ValueError("locked protocol or source changed; declare a new holdout")
    start, end, declared = map(_utc, (doc["start"], doc["end_exclusive"], doc["frozen_at"]))
    _window(start, end)
    if start < declared + timedelta(days=1) or end > now:
        raise ValueError("plan was declared too late or holdout is not complete")
    return start, end


def validate_capture(bars, funding, start, end):
    _window(start, end)
    start_ms, end_ms = (int(value.timestamp()) * 1000 for value in (start, end))
    expected = range(start_ms - WARMUP_BARS * BAR_MS, end_ms, BAR_MS)
    if len(bars) != len(expected) or any(b.t != t for b, t in zip(bars, expected)):
        raise ValueError("BTC candle history or warmup is incomplete")
    for bar in bars:
        if (not all(isfinite(p) and p > 0 for p in (bar.open, bar.high, bar.low, bar.close))
                or bar.high < max(bar.open, bar.close) or bar.low > min(bar.open, bar.close)
                or not isfinite(bar.volume) or bar.volume < 0):
            raise ValueError("invalid BTC candle geometry")
    if any(not isfinite(funding.get(t, float("nan"))) or abs(funding[t]) >= 1
           for t in range(start_ms, end_ms, HOUR_MS)):
        raise ValueError("missing or invalid accrued funding rates")


def window_market(bars, funding, start, end):
    stamps = [bar.t for bar in bars]
    first = int(start.timestamp()) * 1000 - WARMUP_BARS * BAR_MS
    last = int(end.timestamp()) * 1000
    selected = bars[bisect_left(stamps, first):bisect_left(stamps, last)]
    validate_capture(selected, funding, start, end)
    return selected


def opportunity(signals):
    """Select the first eligible completed-bar signal without consulting later returns."""
    for index, signal in enumerate(signals[:DAY_BARS-MAX_HOLD_BARS-1]):
        if (signal.side in (-1, 1) and signal.atr_pct is not None
                and isfinite(signal.atr_pct) and signal.atr_pct >= 0
                and isfinite(signal.confidence) and 0 <= signal.confidence <= 1):
            return index
    return None


def compare(bars, decisions, funding, start, end):
    validate_capture(bars, funding, start, end)
    if len(decisions) != len(bars):
        raise ValueError("signals do not match the candle tape")
    daily, samples = [], defaultdict(list)
    for offset in range(WARMUP_BARS, len(bars), DAY_BARS):
        slot, observed = bars[offset:offset+DAY_BARS], decisions[offset:offset+DAY_BARS]
        lead = opportunity(observed)
        signal = observed[lead] if lead is not None else None
        day = datetime.fromtimestamp(slot[0].t / 1000, UTC).date().isoformat()
        row = {"day": day, "signal_available_at_ms": slot[lead].t+BAR_MS if signal else None,
               "confidence": signal.confidence if signal else None, "arms": {}}
        for arm in ARMS:
            eligible = signal is not None and arm != "cash" and (
                arm != "entry_filter_only" or signal.confidence >= CONFIDENCE)
            # Keep completed-bar ATR for stop management without letting later signals re-enter.
            masked = [Decision(0, 0., s.atr_pct, s.regime) for s in observed]
            if eligible:
                masked[lead] = signal
            outcomes = {}
            for label, bps in (("base", BASE_SLIPPAGE_BPS), ("stress", STRESS_SLIPPAGE_BPS)):
                trade = None
                if eligible:
                    trades = simulate(
                        slot, masked, funding, slot[0].t, slot[-1].t+BAR_MS, capital=CAPITAL,
                        policy="atr_2x_tighten" if arm == "atr_exit_only" else "fixed",
                        slip_bps=bps,
                    )["trades"]
                    if len(trades) != 1:
                        raise ValueError("a matched arm did not produce exactly one round trip")
                    trade = trades[0]
                outcomes[label] = trade
                if trade:
                    samples[arm, label].append((day, trade["pnl"]))
            row["arms"][arm] = outcomes
        daily.append(row)
    summary = {arm: {mode: concentration(samples[arm, mode]) for mode in ("base", "stress")} for arm in ARMS}
    for arm in ARMS:
        for mode in ("base", "stress"):
            summary[arm][mode]["net_vs_cash"] = summary[arm][mode]["net"] or 0.
            summary[arm][mode]["matched_delta_vs_baseline"] = fsum(
                (row["arms"][arm][mode] or {}).get("pnl", 0.) -
                (row["arms"]["baseline"][mode] or {}).get("pnl", 0.) for row in daily)
    return {"protocol": PROTOCOL, "asset": "BTC", "modeled_only": True, "live_approved": False,
            "settings": {"capital": CAPITAL, "entry_notional": CAPITAL*POSITION_FRACTION,
                         "filter_confidence": CONFIDENCE, "fee_bps_per_fill": TAKER_FEE*10_000,
                         "slippage_bps_per_fill": [BASE_SLIPPAGE_BPS, STRESS_SLIPPAGE_BPS]},
            "days": len(daily), "opportunity_days": sum(row["confidence"] is not None for row in daily),
            "summary": summary, "trace": daily}
