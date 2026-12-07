"""Interpret frozen paper close gaps without reclassifying their P&L or evidence."""
from src.trading.paper_funding import MAX_HOURS, MODEL, ORACLE_MAX_AGE, RATE_MAX_JITTER, hours_between, millis
from src.trading.paper_reporting import fields


def frozen_missing_hours(trade, meta):
    coverage = fields(meta.get("funding_coverage"))
    closed = millis(trade["closed_at"])
    missing = coverage.get("missing_hours")
    if (meta.get("paper_funding_model") != MODEL or coverage.get("model") != MODEL
            or coverage.get("state") != "incomplete" or coverage.get("through_ms") != closed
            or not isinstance(missing, list) or not 1 <= len(missing) <= MAX_HOURS
            or any(type(hour) is not int for hour in missing)):
        return ()
    expected = hours_between(millis(trade["opened_at"]), closed)
    if expected is None or len(missing) != len(set(missing)) or not set(missing).issubset(expected):
        return ()
    return tuple(sorted(missing))


def settlement_rows(db, coin, first, last):
    """Return oracle timestamps and rate state for a bounded per-coin window."""
    oracle = dict(db.execute("""
        SELECT hour_ms,received_ms FROM paper_oracle_samples
        WHERE coin=? AND hour_ms BETWEEN ? AND ?
    """, (coin, first, last)))
    rates = {hour: (published, received, conflicted) for hour, published, received, conflicted in db.execute("""
        SELECT hour_ms,published_ms,received_ms,conflicted FROM paper_funding_rates
        WHERE coin=? AND hour_ms BETWEEN ? AND ?
    """, (coin, first, last))}
    return oracle, rates


def diagnose_missing(hour, through, observed, oracle, rate):
    if oracle is None:
        return "missing_oracle"
    if type(oracle) is not int or not 0 < hour-oracle <= ORACLE_MAX_AGE:
        return "invalid_oracle"
    if rate is None:
        return "missing_rate"
    published, received, conflicted = rate
    if (type(published) is not int or type(received) is not int
            or not hour <= published <= min(hour+RATE_MAX_JITTER, received) <= received <= observed):
        return "invalid_rate"
    if conflicted:
        return "conflicting_rate"
    if received > through:
        return "rate_arrived_after_close"
    return "not_in_close_receipt"
