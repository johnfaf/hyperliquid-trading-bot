"""Smoke-test the actual paper dashboard against a mounted restored ledger."""
from contextlib import closing
import json
import os
from pathlib import Path
import re
import secrets
import sqlite3
import sys

from fastapi.testclient import TestClient


def probe(revision):
    if not re.fullmatch(r"[a-f0-9]{40}", revision):
        raise ValueError("expected the known build revision")
    if (os.getenv("BOT_RUN_MODE") != "paper" or os.getenv("DB_BACKEND") != "sqlite"
            or os.getenv("BOT_BUILD_REVISION") != revision or os.getenv("PYTHON_DOTENV_DISABLED") != "1"
            or os.getenv("HL_AGENT_PRIVATE_KEY") or os.getenv("LIGHTER_PRIVATE_KEY")
            or os.getenv("STOCK_PAPER_KEY") or os.getenv("STOCK_PAPER_SECRET")):
        raise ValueError("unsafe restore drill environment")
    import config
    from src.ui.v2.app import create_app

    if config.LIVE_TRADING_ENABLED or config.LIGHTER_LIVE_TRADING_ENABLED:
        raise ValueError("live mode cannot participate in a restore drill")
    ledger = Path(config.DB_PATH).resolve(strict=True)
    with closing(sqlite3.connect(ledger.as_uri()+"?mode=ro&immutable=1", uri=True)) as db:
        account = db.execute("SELECT count(*) FROM paper_account WHERE id=1").fetchone()[0]
        rows = db.execute("SELECT count(*) FROM paper_trades").fetchone()[0]
        last_trade = db.execute("SELECT max(id) FROM paper_trades").fetchone()[0]
    if account != 1:
        raise ValueError("restored paper account missing")
    os.environ["DASHBOARD_AUTH_TOKEN"] = secrets.token_urlsafe(32)
    with TestClient(create_app(restored_ledger=ledger), base_url="https://restore.test",
                    headers={"Origin": "https://restore.test"}) as client:
        health = client.get("/api/health")
        if (health.status_code != 200 or health.json()["version"]["commit"] != revision
                or any(client.get(page, follow_redirects=False).status_code != 303
                       for page in ("/trades", "/trade-quality"))):
            raise ValueError("restored dashboard failed revision or private access check")
        authenticated = client.post("/api/auth/login", data={"token": os.environ["DASHBOARD_AUTH_TOKEN"]},
                                    follow_redirects=False)
        if authenticated.status_code != 303:
            raise ValueError("restored dashboard login failed")
        response = client.get("/trades?scope=all", follow_redirects=False)
        if (response.status_code != 200 or "Trade review" not in response.text
                or "Paper trade history is unavailable." in response.text):
            raise ValueError("restored trade dashboard failed")
        if last_trade is not None and client.get(f"/trades/{last_trade}").status_code != 200:
            raise ValueError("restored trade detail failed")
        quality = client.get("/trade-quality")
        if (quality.status_code != 200 or "BTC scalping audit" not in quality.text
                or "Paper ledger unavailable." in quality.text):
            raise ValueError("restored trade quality page could not read its ledger")
    return {"passed": True, "check": "restored_dashboard_smoke", "revision": revision, "trade_rows": rows,
            "worker_started": False, "broker_connectivity_tested": False, "live_approved": False}


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("Usage: python -m scripts.paper_restore_service_probe EXPECTED_REVISION")
    print(json.dumps(probe(sys.argv[1])))
