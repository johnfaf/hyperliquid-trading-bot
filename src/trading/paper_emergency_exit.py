"""Independent reduce-only paper drill. Does not import the strategy or signer."""
from contextlib import closing
from datetime import timedelta
from decimal import Decimal
from hashlib import sha256
from pathlib import Path
import re
import sqlite3

from src.trading.account_statement import as_utc, money


def _bounded_id(value):
    return isinstance(value, str) and bool(re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.:-]{0,127}", value))


def _view(broker, target, pin, now):
    snapshot = broker.observe(target)
    if (snapshot.get("paper_only") is not True or snapshot.get("account_sha256") != pin
            or not timedelta(0) <= now-as_utc(snapshot["at"]) <= timedelta(seconds=15)):
        raise ValueError("paper account identity or fresh inventory not confirmed")
    qty = money(snapshot["quantity"])
    orders = snapshot["orders"]
    if not isinstance(orders, list) or any(type(o) is not dict or not _bounded_id(o.get("id")) for o in orders):
        raise ValueError("open-order inventory unavailable")
    if len({o["id"] for o in orders}) != len(orders):
        raise ValueError("duplicate open-order identities")
    protections = {o["id"] for o in orders if o.get("reduce_only") is True and o.get("protective") is True}
    possible_entries = any(o.get("reduce_only") is not True for o in orders)
    return qty, protections, possible_entries


def _reserve(path, incident, pin, target, quantity):
    with closing(sqlite3.connect(path, timeout=5)) as db, db:
        db.execute("PRAGMA synchronous=FULL")
        db.execute("""CREATE TABLE IF NOT EXISTS paper_exits (
            incident TEXT PRIMARY KEY, account TEXT NOT NULL, target TEXT NOT NULL,
            quantity TEXT NOT NULL, client_id TEXT NOT NULL
        )""")
        db.execute("BEGIN IMMEDIATE")
        row = db.execute("SELECT account,target,client_id FROM paper_exits WHERE incident=?", (incident,)).fetchone()
        if row:
            if row[:2] != (pin, target):
                raise ValueError("incident already bound to a different account or instrument")
            return row[2], False
        cid = "paper-exit-" + sha256(f"{incident}/{pin}/{target}".encode()).hexdigest()[:24]
        db.execute("INSERT INTO paper_exits VALUES (?,?,?,?,?)", (incident, pin, target, str(quantity), cid))
        return cid, True


def emergency_exit(broker, path: Path, *, incident, paper_account_sha256, target, as_of):
    """Submit at most one paper reduction per incident, then independently verify."""
    if not _bounded_id(incident) or not _bounded_id(target) or not re.fullmatch(r"[a-f0-9]{64}", paper_account_sha256):
        raise ValueError("incident, instrument, and explicit paper account pin are required")
    if broker.paper_only is not True or broker.reduction_is_venue_enforced is not True:
        raise ValueError("paper transport with enforced reduction required")
    now = as_utc(as_of)
    try:
        qty, protections, _ = _view(broker, target, paper_account_sha256, now)
    except (KeyError, OSError, TypeError, ValueError):
        return {"state": "inventory_unknown", "flat_verified": False}
    if qty:
        cid, first = _reserve(path, incident, paper_account_sha256, target, qty)
        if first:
            try:
                broker.reduce(symbol=target, side="sell" if qty > 0 else "buy",
                              quantity=str(abs(qty)), client_id=cid, reduce_only=True)
            except (OSError, ValueError):
                # A timeout may hide a fill. Never send again under this incident.
                pass
    try:
        remaining, current_protections, entries = _view(broker, target, paper_account_sha256, now)
    except (KeyError, OSError, TypeError, ValueError):
        return {"state": "exit_unconfirmed", "flat_verified": False}
    if remaining:
        retained = bool(protections) and protections <= current_protections
        return {"state": "residual_protection_retained" if retained else "residual_protection_unverified",
                "flat_verified": False, "remaining": str(remaining)}
    flat_verified = not entries
    return {"state": "flat_verified" if flat_verified else "entry_inventory_unresolved",
            "flat_verified": flat_verified, "remaining": str(Decimal(0))}
