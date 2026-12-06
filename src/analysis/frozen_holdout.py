"""Evaluate one frozen, forward holdout after explicit execution and operating costs."""
from datetime import datetime, timedelta, timezone
from decimal import Decimal
import random
import re

from src.trading.account_statement import as_utc, money


def evaluate(plan, observations, *, now=None):
    if not isinstance(plan, dict) or not isinstance(observations, dict):
        raise ValueError("plan and observations must be objects")
    if plan.get("version") != 1 or observations.get("version") != 1:
        raise ValueError("unsupported holdout evidence version")
    strategy = plan.get("strategy_sha256", "")
    if not re.fullmatch(r"[a-f0-9]{64}", strategy) or observations.get("strategy_sha256") != strategy:
        raise ValueError("observations do not match the preregistered strategy")
    freeze, start, end = (as_utc(plan[key]) for key in ("frozen_at", "start", "end"))
    if (freeze >= start or start.time() != end.time() or start.hour or start.minute or start.second
            or start.microsecond or not 30 <= (end-start).days <= 366):
        raise ValueError("holdout must start after the freeze and contain 30-366 complete UTC days")
    if observations.get("evidence_class") not in {"paper_forward", "venue_statement"}:
        raise ValueError("backtests and synthetic replay are not forward evidence")
    observed = as_utc(observations["observed_through"])
    if observed > (now or datetime.now(timezone.utc)):
        raise ValueError("forward evidence cannot be observed in the future")
    if observed < end:
        return {"state": "forward_window_incomplete", "passed": False, "live_approved": False}
    capital = money(plan["starting_capital_usd"])
    extra_bps = money(plan["extra_cost_bps"])
    monthly = money(plan["monthly_operating_usd"])
    if capital <= 0 or not 0 < extra_bps <= 500 or monthly < 0:
        raise ValueError("invalid frozen budget or stress assumption")
    if money(observations["starting_capital_usd"]) != capital:
        raise ValueError("capital base changed")
    daily_ops = monthly * 12 / 365
    days = observations.get("days")
    if not isinstance(days, list) or len(days) != (end-start).days:
        return {"state": "missing_daily_evidence", "passed": False, "live_approved": False}
    base, stress, trades = [], [], 0
    for index, row in enumerate(days):
        if row["utc_day"] != (start + timedelta(days=index)).date().isoformat():
            raise ValueError("missing, duplicate or unsorted UTC trading day")
        gross, turnover, fees, slippage, funding = (money(row[key]) for key in (
            "gross_pnl", "turnover", "fees", "slippage_cost", "funding_cash",
        ))
        if min(turnover, slippage) < 0:
            raise ValueError("invalid execution costs or turnover")
        if fees < 0 and row.get("fee_rebate_receipted") is not True:
            raise ValueError("negative fee cost requires a rebate receipt")
        net = gross - fees - slippage + funding - daily_ops
        base.append(net)
        stress.append(net-turnover*extra_bps/10_000)
        trades += turnover > 0
    if trades < 10:
        return {"state": "too_few_active_days", "passed": False, "active_days": trades, "live_approved": False}

    # Resample consecutive five-day blocks to preserve short-run dependence.
    block, rng = 5, random.Random(277)
    simulated_totals = []
    for _ in range(2000):
        draws = []
        while len(draws) < len(stress):
            begin = rng.randrange(len(stress) - block + 1)
            draws.extend(stress[begin:begin+block])
        simulated_totals.append(sum(draws[:len(stress)]))
    lower = sorted(simulated_totals)[99]
    stressed = sum(stress)
    without_best = stressed - max(stress)
    passed = min(sum(base), stressed, without_best, lower) > Decimal(0)
    return {"state": "passes_frozen_screen" if passed else "fails_frozen_screen", "passed": passed,
            "evidence_class": observations["evidence_class"], "active_days": trades, "days": len(days),
            "base_net_usd": str(sum(base)), "stress_net_usd": str(stressed),
            "stress_without_best_day_usd": str(without_best), "stress_lower_95_usd": str(lower),
            "benchmark": "same starting capital held in non-interest-bearing cash",
            "provenance_requires_independent_review": True, "live_approved": False}
