"""Offline, equal-notional comparisons with one declared opportunity per hour."""
from collections import Counter, defaultdict
from datetime import UTC, datetime
from decimal import Decimal, InvalidOperation
from math import fsum, isfinite
import re

from src.backtest.copy_forward import COSTS, SYMBOLS, Candidate, Quote, match

HOUR = 3600
ENTRY = 900
EXIT = 2400
GRACE = 55
PROTOCOL = "research-intrahour-v1"
SHA = re.compile(r"[a-f0-9]{64}")
PARAMETERS = {"copy_guard": {"confidence_floor": (.60, .65, .70)},
              "kronos_skip": {"forecast_floor_bps": (0, 10, 20)}}


def config(family, params):
    if not isinstance(family, str) or family not in PARAMETERS or not isinstance(params, dict):
        raise ValueError("unsupported research family")
    allowed = PARAMETERS[family]
    if params.keys() != allowed.keys() or any(
        type(value) not in (int, float) or value not in allowed[key] for key, value in params.items()
    ):
        raise ValueError("proposal crosses the research parameter allowlist")
    return {name: next(v for v in values if v == params[name]) for name, values in allowed.items()}


def _number(value):
    if type(value) not in (int, float) or not isfinite(value):
        raise ValueError("number is missing or invalid")
    return value


def _quote(raw, start, *, after):
    if not isinstance(raw, dict):
        raise ValueError("missing quote")
    bid, ask, bid_qty, ask_qty = (Decimal(str(raw[k])) for k in ("bid", "ask", "bid_qty", "ask_qty"))
    received, venue = (raw[k] for k in ("observed_ms", "venue_ms"))
    if (not all(n.is_finite() and n > 0 for n in (bid, ask, bid_qty, ask_qty))
            or not bid <= ask <= bid*Decimal("1.005")
            or type(received) is not int or type(venue) is not int
            or not after < venue <= received <= min(venue+15000, (start+GRACE)*1000)
            or venue < start*1000):
        raise ValueError("quote is stale, wide or not available in order")
    return Quote(bid, ask, bid_qty, ask_qty, received, venue)


def _settle(coin, side, entry, exit_quote, costs):
    slip, fee = (Decimal(n)/10000 for n in costs)
    order = Candidate(coin, side, "strategy", 1., "", "matched")
    fill = match([order], {coin: entry}, with_copy=True, slip=slip, fee=fee, cash=Decimal("75"))
    if fill is None:
        return None
    _, price, qty = fill
    long = side == "long"
    if qty > (exit_quote.bid_qty if long else exit_quote.ask_qty):
        return None
    leave = exit_quote.bid*(1-slip) if long else exit_quote.ask*(1+slip)
    return float((leave-price)*qty*(1 if long else -1)-(price+leave)*qty*fee)


def _slot(family, params, hour, row):
    committed = row.get("decision_ms")
    if type(committed) is not int or not hour*1000 <= committed < (hour+ENTRY)*1000:
        return "missing_decision", None
    if row.get("state") == "no_signal":
        return "no_signal", (False, False, False, None)
    if row.get("state") != "candidate":
        return "missing_decision", None
    coin, side = row.get("coin"), row.get("side")
    if coin not in (SYMBOLS if family == "copy_guard" else ("BTC",)) or side not in ("long", "short"):
        return "malformed_candidate", None
    # A short-circuited guard or unknown downstream gate isn't a counterfactual.
    if row.get("unchanged_gates") == "blocked":
        return "other_gates_blocked", (False, False, False, None)
    if row.get("unchanged_gates") != "passed":
        return "other_gates_unverified", None
    if family == "copy_guard":
        if row.get("source") != "copy_trade" or row.get("guard") not in ("allowed", "underperformance_only"):
            return "guard_unverified", None
        confidence = _number(row.get("confidence"))
        if not 0 <= confidence <= 1:
            return "malformed_candidate", None
        candidate = confidence >= params["confidence_floor"]
        control, simple = candidate and row["guard"] == "allowed", False
    else:
        # These values are model-free and model-based filters recorded before the shared entry.
        control = True
        prediction = row.get("forecast_bps")
        forecast_ms = row.get("forecast_ms")
        if (type(forecast_ms) is not int or not committed <= forecast_ms < (hour+ENTRY)*1000
                or type(row.get("inputs_through_ms")) is not int or row["inputs_through_ms"] > committed
                or not SHA.fullmatch(str(row.get("inputs_sha256", "")))):
            return "forecast_missing_or_late", None
        direction = 1 if side == "long" else -1
        simple = direction*_number(row.get("last_return_bps")) > 0
        candidate = direction*_number(prediction) > params["forecast_floor_bps"]
        committed = forecast_ms

    if not (control or simple or candidate):
        return "filtered", (False, False, False, None)
    try:
        entry = _quote(row.get("entry"), hour+ENTRY, after=committed)
        leave = _quote(row.get("exit"), hour+EXIT, after=entry.observed_ms)
    except (ValueError, KeyError, TypeError, InvalidOperation):
        return "quotes_unmeasured", None
    results = {name: _settle(coin, side, entry, leave, costs) for name, costs in COSTS.items()}
    if any(value is None for value in results.values()):
        return "unfilled_or_unmeasured_depth", None
    return "priced_candidate", (control, candidate, simple, results)


def _totals(pairs, by_exit):
    def metrics(i):
        peak = mark = drawdown = 0.
        for value in (row[i] for row in by_exit):
            mark += value
            peak = max(peak, mark)
            drawdown = max(drawdown, peak-mark)
        values = [row[i] for row in pairs]
        total = fsum(values)
        return {"net": total, "drawdown": drawdown, "without_best_day": total-max((0., *values))}

    result = {name: metrics(i) for i,name in enumerate(("control","candidate","cash","simple"))}
    result["paired_lift_without_best_day"] = {}
    for name,i in (("control",0),("cash",2),("simple",3)):
        lift = [row[1]-row[i] for row in pairs]
        result["paired_lift_without_best_day"][name] = fsum(lift)-max((0.,*lift))
    return result


def evaluate(family, params, start, end, rows, *, forecast_model=None):
    params = config(family, params)
    if family == "kronos_skip" and not SHA.fullmatch(str(forecast_model or "")):
        raise ValueError("Kronos comparisons require the pinned forecast model")
    if (type(start) is not int or type(end) is not int or start % HOUR or end % HOUR
            or not HOUR <= end-start <= 45*24*HOUR or not isinstance(rows, list) or len(rows) > (end-start)//HOUR):
        raise ValueError("invalid bounded hourly window")
    indexed = {}
    for row in rows:
        hour = row.get("hour") if isinstance(row, dict) else None
        if type(hour) is not int or hour % HOUR or not start <= hour < end or hour in indexed:
            raise ValueError("duplicate or out-of-window research slot")
        indexed[hour] = row
    counts, daily, impact, by_exit = Counter(), defaultdict(lambda: [0., 0., 0., 0.]), Counter(), defaultdict(list)
    for hour in range(start, end, HOUR):
        row = indexed.get(hour, {})
        if family == "kronos_skip" and row.get("state") == "candidate" and row.get("model_sha256") != forecast_model:
            status, record = "forecast_model_mismatch", None
        else:
            try:
                status, record = _slot(family, params, hour, row)
            except (ValueError, TypeError, InvalidOperation, OverflowError):
                status, record = "malformed_candidate", None
        counts[status] += 1
        if record is None:
            continue
        counts["measured"] += 1
        control, candidate, simple, pnl = record
        day = datetime.fromtimestamp(hour, UTC).date().isoformat()
        if pnl is not None:
            counts["control_trades"] += control
            counts["candidate_trades"] += candidate
            counts["differing_opportunities"] += control != candidate
            counts["simple_differences"] += family == "kronos_skip" and simple != candidate
        for name in COSTS:
            bucket = daily[day, name]
            amount = pnl[name] if pnl else 0.
            bucket[0] += control*amount
            bucket[1] += candidate*amount
            bucket[3] += simple*amount
            by_exit[name].append((control*amount,candidate*amount,0.,simple*amount))
            if family == "copy_guard" and candidate and not control:
                impact[f"{name}_losses_avoided"] += max(0., -amount)
                impact[f"{name}_winners_missed"] += max(0., amount)
    expected = (end-start)//HOUR
    return {"expected": expected, "counts": dict(counts), "days": len({day for day, _ in daily}),
            "scores": {name: _totals([value for (day, mode), value in sorted(daily.items()) if mode == name],by_exit[name])
                       for name in COSTS} if counts["measured"] else None,
            "guard_impact": dict(impact), "live_approved": False, "paper_approved": False}
