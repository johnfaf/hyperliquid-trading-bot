"""Offline reconciliation of normalized broker records; no trading authority."""
from collections import Counter
from datetime import datetime, timedelta, timezone
from decimal import Decimal, InvalidOperation
from hashlib import sha256
import json
import re


CASH_FLOW = {"cash_in", "cash_out"}
KINDS = CASH_FLOW | {"fill_pnl_gross", "fee", "funding"}
CENT = Decimal("0.01")


def as_utc(value):
    if not isinstance(value, str):
        raise ValueError("timestamps must be ISO-8601 strings with a timezone")
    try:
        stamp = datetime.fromisoformat(value)
    except ValueError:
        raise ValueError("invalid observation timestamp") from None
    if stamp.utcoffset() is None:
        raise ValueError("timestamps must include a timezone")
    return stamp.astimezone(timezone.utc)


def money(value):
    if not isinstance(value, str) or not re.fullmatch(r"-?[0-9]{1,12}(?:\.[0-9]{1,8})?", value):
        raise ValueError("monetary values must be finite decimal strings")
    try:
        return Decimal(value)
    except InvalidOperation:
        raise ValueError("invalid monetary value") from None


def _valuation(row):
    if type(row) is not dict or set(row) != {"at", "equity", "unrealized"}:
        raise ValueError("invalid equity valuation")
    return as_utc(row["at"]), money(row["equity"]), money(row["unrealized"])


def _statement(source):
    if not isinstance(source, dict) or type(source.get("version")) is not int or source["version"] != 1:
        raise ValueError("unsupported statement version")
    if not re.fullmatch(r"[a-f0-9]{64}", str(source.get("account_sha256", ""))):
        raise ValueError("missing account scope")
    if source.get("currency") not in {"USD", "USDC"}:
        raise ValueError("unsupported or mixed valuation currency")
    start, end = as_utc(source.get("start")), as_utc(source.get("end"))
    if not timedelta(0) < end - start <= timedelta(days=366):
        raise ValueError("statement interval must be positive and at most 366 days")
    if (not isinstance(source.get("complete_categories"), list)
            or set(source["complete_categories"]) != KINDS):
        raise ValueError("complete coverage of each cash movement and trading category is required")
    opening, closing = _valuation(source.get("opening")), _valuation(source.get("closing"))
    if opening[0] != start or closing[0] != end or opening[1] <= 0:
        raise ValueError("opening and closing marks must cover the exact statement interval")
    rows, marks = source.get("events"), source.get("marks", [])
    if type(rows) is not list or type(marks) is not list or len(rows) > 200_000 or len(marks) > 100_000:
        raise ValueError("invalid or oversized statement")
    entries = {}
    for row in rows:
        if not isinstance(row, dict) or set(row) != {"id", "at", "kind", "amount"}:
            raise ValueError("event identity, timestamp, type and amount are required")
        key, at, kind, value = row["id"], as_utc(row["at"]), row["kind"], money(row["amount"])
        if not isinstance(key, str) or not 0 < len(key) <= 160 or key != key.strip():
            raise ValueError("invalid event identity")
        if key in entries or kind not in KINDS or not start < at <= end:
            raise ValueError("duplicate, unclassified, or out-of-window event")
        if (kind == "cash_in" and value <= 0) or (kind == "cash_out" and value >= 0):
            raise ValueError("cash movement has the wrong sign")
        entries[key] = (at, kind, value)
    marks = [opening, *map(_valuation, marks), closing]
    if any(a[0] >= b[0] for a, b in zip(marks, marks[1:])):
        raise ValueError("valuation timestamps must be unique and increasing")
    scope = (source["account_sha256"], source["currency"], start, end, opening, closing)
    return scope, entries, marks


def _bridge(scope, events):
    totals = {kind: Decimal(0) for kind in KINDS}
    for _, kind, value in events.values():
        totals[kind] += value
    opening, closing = scope[-2:]
    flows = totals["cash_in"] + totals["cash_out"]
    change = closing[1] - opening[1] - flows
    explained = totals["fill_pnl_gross"] + totals["fee"] + totals["funding"] + closing[2] - opening[2]
    return {"net_external_flow": flows, "net_performance": change, "explained_performance": explained,
            "unexplained": change - explained, **totals}


def reconcile(statement, journal):
    """Compare two complete sources by identity and independently tie out both equity bridges."""
    primary, entries, _ = _statement(statement)
    secondary, recorded, _ = _statement(journal)
    if primary != secondary:
        raise ValueError("sources disagree on account, currency, interval, or endpoint valuations")
    missing = entries.keys() - recorded.keys()
    unexpected = recorded.keys() - entries.keys()
    differences = [k for k in entries.keys() & recorded.keys() if entries[k] != recorded[k]]
    left, right = _bridge(primary, entries), _bridge(secondary, recorded)
    matched = not (missing or unexpected or differences)
    bridged = all(abs(x["unexplained"]) <= CENT for x in (left, right))
    return {"reconciled": matched and bridged, "event_identity_match": matched, "equity_bridge_match": bridged,
            "broker_event_count": len(entries), "journal_event_count": len(recorded),
            "missing": len(missing), "unexpected": len(unexpected), "conflicts": len(differences),
            "broker_categories": dict(Counter(event[1] for event in entries.values())),
            "bridge": {k: str(v) for k, v in sorted(left.items())},
            "journal_unexplained": str(right["unexplained"]), "live_approved": False}


def utc_risk(statement, *, as_of, daily_budget, peak_budget, max_gap_seconds=900):
    """Calculate cash-flow-neutral risk on a fully covered UTC session.

    The sampled peak spans the provided evidence window only. No P&L is
    estimated from lifetime unrealized P&L or a missing midnight valuation.
    """
    scope, events, marks = _statement(statement)
    check = as_utc(as_of)
    if not 1 <= max_gap_seconds <= 3600:
        raise ValueError("invalid valuation gap budget")
    daily_budget, peak_budget = money(daily_budget), money(peak_budget)
    if min(daily_budget, peak_budget) <= 0:
        raise ValueError("risk budgets must be positive")
    _, _, _, end, _, closing = scope
    midnight = check.replace(hour=0, minute=0, second=0, microsecond=0)
    if end > check or (check-end).total_seconds() > max_gap_seconds or end < midnight:
        return {"state": "stale_or_future_mark", "blocked": True}
    if not any(stamp == midnight for stamp, _, _ in marks):
        return {"state": "utc_midnight_mark_missing", "blocked": True}
    if any((b[0] - a[0]).total_seconds() > max_gap_seconds for a, b in zip(marks, marks[1:])):
        return {"state": "valuation_gap", "blocked": True}
    if abs(_bridge(scope, events)["unexplained"]) > CENT:
        return {"state": "equity_bridge_mismatch", "blocked": True}
    flows = iter(sorted((at, value) for at, kind, value in events.values() if kind in CASH_FLOW))
    movement, cumulative, peak, at_midnight = next(flows, None), Decimal(0), None, None
    for stamp, equity, _ in marks:
        while movement is not None and movement[0] <= stamp:
            cumulative += movement[1]
            movement = next(flows, None)
        adjusted = equity - cumulative
        peak = max(peak, adjusted) if peak is not None else adjusted
        if stamp == midnight:
            at_midnight = adjusted
    daily = adjusted - at_midnight
    drawdown = peak - adjusted
    blocked = closing[1] <= 0 or -daily >= daily_budget or drawdown >= peak_budget
    return {"state": "limit_hit" if blocked else "measured_in_window", "blocked": blocked,
            "daily_pnl": str(daily), "sampled_peak_drawdown": str(drawdown),
            "observed_at": end.isoformat(), "peak_window_start": marks[0][0].isoformat(),
            "live_approved": False}


def read_pinned_json(path, expected_sha256, *, limit=64*1024*1024):
    if not re.fullmatch(r"[a-f0-9]{64}", expected_sha256 or ""):
        raise ValueError("expected a SHA-256 digest")
    with path.open("rb") as handle:
        data = handle.read(limit+1)
    if len(data) > limit or sha256(data).hexdigest() != expected_sha256:
        raise ValueError("evidence artifact hash or size mismatch")

    def unique(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError("duplicate JSON field")
            result[key] = value
        return result

    return json.loads(data, object_pairs_hook=unique)
