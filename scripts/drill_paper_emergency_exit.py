"""Run independent emergency-exit scenarios with a local simulated broker only."""
from argparse import ArgumentParser
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.trading.paper_emergency_exit import emergency_exit


PIN = "9" * 64


class SimulatedPaperBroker:
    paper_only = True
    reduction_is_venue_enforced = True

    def __init__(self, at, scenario):
        self.scenario = scenario
        self.at = at
        self.remaining = "2"
        self.submissions = 0

    def observe(self, target):
        if self.scenario == "snapshot_failure":
            raise TimeoutError()
        orders = [{"id": "paper-stop", "protective": True, "reduce_only": True}] if self.remaining != "0" else []
        if self.scenario == "pending_entry":
            orders.append({"id": "paper-entry", "protective": False, "reduce_only": False})
        return {"at": self.at, "paper_only": True, "account_sha256": PIN,
                "quantity": self.remaining, "orders": orders}

    def reduce(self, *, symbol, side, quantity, client_id, reduce_only):
        if not (symbol == "BTC" and side == "sell" and quantity == self.remaining and reduce_only is True):
            raise ValueError("invalid paper reduction")
        self.submissions += 1
        self.remaining = "1" if self.scenario == "partial" else "0"
        if self.scenario == "ack_lost":
            raise TimeoutError()


def run():
    now = datetime.now(timezone.utc).isoformat()
    scenarios = {
        "ack_lost": ("flat_verified", 1),
        "partial": ("residual_protection_retained", 1),
        "pending_entry": ("entry_inventory_unresolved", 1),
        "snapshot_failure": ("inventory_unknown", 0),
    }
    rows = {}
    with TemporaryDirectory(prefix="paper-exit-drill-") as directory:
        for name, (expected, submits) in scenarios.items():
            broker = SimulatedPaperBroker(now, name)
            db = Path(directory) / f"{name}.sqlite3"
            scope = {"incident": name, "paper_account_sha256": PIN, "target": "BTC", "as_of": now}
            first = emergency_exit(broker, db, **scope)
            restarted = emergency_exit(broker, db, **scope)
            rows[name] = {"initial_state": first["state"], "restarted_state": restarted["state"],
                          "submissions": broker.submissions,
                          "passed": first["state"] == expected == restarted["state"] and broker.submissions == submits}
    return {"evidence_class": "local_synthetic_paper_drill", "observed_at": now, "scenarios": rows,
            "passed": all(row["passed"] for row in rows.values()), "live_approved": False}


if __name__ == "__main__":
    ArgumentParser(description=__doc__).parse_args()
    result = run()
    print(json.dumps(result, indent=2))
    raise SystemExit(0 if result["passed"] else 1)
