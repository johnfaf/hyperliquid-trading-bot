"""Supervised mainnet rehearsal. There is deliberately no signer or send command."""
from argparse import ArgumentParser
from decimal import Decimal, ROUND_DOWN
import json
from pathlib import Path

from scripts.check_hyperliquid_execution import Venue, address, number

FIELDS = {"capital_usd", "entry_usd", "total_loss_usd", "agent", "coin"}


def limits(raw):
    if set(raw) != FIELDS or raw["coin"] not in ("BTC", "ETH", "SOL"):
        raise ValueError("exact limits and one approved instrument required")
    capital, entry, loss = [number(raw[key]) for key in ("capital_usd", "entry_usd", "total_loss_usd")]
    if not (10 <= entry <= capital and 0 < loss < entry and loss < capital / 10):
        raise ValueError("invalid unlevered budget or loss limit")
    return capital, entry, loss, address(raw["agent"]), raw["coin"]


def preflight(venue, raw, halted, *, pnl=0):
    if venue.network != "mainnet":
        raise ValueError("mainnet only")
    blockers = ["no_live_release", "forward_validation_pending", "operator_approval_missing"]
    result = {"network": "mainnet", "orders_enabled": False, "orders_sent": 0, "blockers": blockers}
    if halted:
        blockers.append("operator_halt")
        return result
    if raw is None:
        blockers.append("no_agreed_limits")
    if venue.account("userRole")["role"] != "user":
        blockers.append("unverified_account")
        return result
    positions, available = venue.positions()
    if positions or venue.account("openOrders") != []:
        blockers.append("not_flat")
    agents = venue.agents()
    if not agents:
        blockers.append("no_confirmed_named_agent")
    if number(venue.account("userFees")["userCrossRate"]) > Decimal(".00045"):
        blockers.append("fee_above_model")
    if raw:
        capital, entry, loss, agent, coin = limits(raw)
        if agent == venue.user or agent not in agents:
            blockers.append("agent_not_verified")
        if available < capital:
            blockers.append("insufficient_funds")
        if number(pnl) <= -loss:
            blockers.append("loss_limit")
        bid, ask = venue.book(coin)
        if ask / bid > Decimal("1.002"):
            blockers.append("wide_spread")
        step = Decimal(1).scaleb(-venue.assets[coin][1])
        quantity = (entry / (ask * Decimal("1.002"))).quantize(step, rounding=ROUND_DOWN)
        if quantity * bid < 10:
            blockers.append("below_minimum_after_rounding")
        result["illustrative_quantity"] = str(quantity)
    return result


def halt(state):
    state.mkdir(mode=0o700, parents=True, exist_ok=True)
    (state / "HALT").touch(mode=0o600, exist_ok=True)
    return {"operator_halt": True, "orders_enabled": False, "orders_sent": 0}


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("status", "halt", "rehearse"))
    parser.add_argument("--state", type=Path, required=True)
    parser.add_argument("--account")
    parser.add_argument("--limits", type=Path)
    args = parser.parse_args()
    if args.action == "halt":
        report = halt(args.state)
    else:
        if not args.account:
            parser.error("public account required")
        proposed = json.loads(args.limits.read_bytes()) if args.limits else None
        if args.action == "rehearse" and proposed is None:
            parser.error("rehearsal needs proposed limits")
        venue = Venue("mainnet", args.account)
        report = preflight(venue, proposed, (args.state / "HALT").exists(),
                           pnl=-limits(proposed)[2] if args.action == "rehearse" else 0)
    print(json.dumps(report, sort_keys=True))
