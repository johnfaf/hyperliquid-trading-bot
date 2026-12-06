"""Read-only dashboard data for paper activity and the BTC scalping audit."""
from contextlib import closing
from datetime import datetime, timedelta, timezone
from pathlib import Path
import sqlite3

from src.analysis.scalping_audit import audit
from src.data.decision_coverage import open_readonly, read_report
from src.trading.copy_shadow_report import clean_close
from src.trading.live_trader_helpers import make_cloid
from src.trading.paper_reporting import fields, timestamp
from src.ui.v2.desk import host_status

MAX_CLOSES = 12_000


def paper_closes(path, now):
    try:
        with closing(open_readonly(path)) as db:
            rows = db.execute("""
                SELECT metadata FROM paper_trades WHERE status='closed'
                AND julianday(closed_at)>=julianday(?) AND julianday(closed_at)<julianday(?) LIMIT ?
            """, ((now-timedelta(hours=24)).isoformat(), now.isoformat(), MAX_CLOSES+1)).fetchall()
        if len(rows) <= MAX_CLOSES:
            return sum(clean_close(fields(row["metadata"])) for row in rows)
    except (OSError, sqlite3.Error):
        pass
    return None


def _venue_entries(path, now):
    # The order journal has no creation timestamp. Scope by exact decision-linked
    # client IDs, then use current journal status, not the absence of a paper trade.
    try:
        with closing(open_readonly(path)) as ledger:
            decisions = ledger.execute("""
                SELECT decision_id FROM decision_snapshots
                WHERE julianday(created_at)>=julianday(?) AND julianday(created_at)<julianday(?) LIMIT ?
            """, ((now-timedelta(hours=24)).isoformat(), now.isoformat(), MAX_CLOSES+1)).fetchall()
        if not decisions or len(decisions) > MAX_CLOSES:
            return None
        seen, unfilled = 0, 0
        with closing(open_readonly(path.with_suffix(".orders.sqlite3"))) as orders:
            orders.execute("BEGIN")
            for index in range(0, len(decisions), 300):
                ids = [make_cloid("entry", row[0]) for row in decisions[index:index+300]]
                params = ",".join("?" for _ in ids)
                for row in orders.execute(f"""
                    SELECT o.status,o.venue_id,
                           EXISTS(SELECT 1 FROM fills f WHERE f.account=o.account AND f.order_id=o.venue_id) AS has_fill
                    FROM orders o WHERE o.account LIKE 'hyperliquid:%' AND o.entry=1 AND o.client_id IN ({params})
                """, ids):
                    seen += 1
                    # Without a venue ID, a cancellation cannot rule out a missing fill.
                    unfilled += not row["has_fill"] and (
                        row["status"] == "rejected" or (row["status"] == "canceled" and bool(row["venue_id"]))
                    )
        if seen:
            return {"linked": seen, "terminal_without_recorded_fill": unfilled}
    except (OSError, sqlite3.Error):
        pass
    return None


def quality(path, *, restored=None, now=None):
    now = now or datetime.now(timezone.utc)
    if restored is not None:
        return {"crypto": None, "crypto_orders": None, "closes": None, "stock": None, "stock_is_fresh": False,
                "stock_round_trips": None, "audit": audit(restored, now=now, immutable=True)}
    path = Path(path)
    crypto = read_report(paper_path=path, now=now)
    host = host_status(path.with_name("dashboard_ops.json"), now)
    pilot = host.get("stock_pilot") or {}
    stock = pilot.get("activity")
    latest = timestamp(stock.get("latest_at")) if stock else None
    stock_is_fresh = latest is not None and 0 <= (now-latest).total_seconds() <= 750
    execution = pilot.get("execution") or {}
    return {"crypto": crypto, "crypto_orders": _venue_entries(path, now), "closes": paper_closes(path, now), "stock": stock,
            "stock_is_fresh": stock_is_fresh,
            "stock_round_trips": execution.get("round_trips_24h") if stock_is_fresh else None,
            "audit": audit(path, now=now)}
