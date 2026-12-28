"""Real migrations and close/credit contracts against a disposable Postgres database."""
from datetime import datetime, timedelta, timezone
import os

import pytest

import config
from src.data import database as db
from src.data.db import migrations, postgres
from src.trading.paper_funding import FundingLedger, HOUR, ledger_path, millis, verified_cost
from src.trading.paper_trader import PaperTrader


@pytest.fixture
def dsn(tmp_path, monkeypatch):
    dsn = os.getenv("HL_AUDIT_POSTGRES_DSN")
    if not dsn:
        pytest.skip("requires the disposable Postgres integration service")
    from psycopg import connect
    from psycopg.conninfo import conninfo_to_dict

    if conninfo_to_dict(dsn).get("dbname") != "hl_audit_integration":
        pytest.fail("integration test only runs in the dedicated test database")
    postgres._close_pool()
    with connect(dsn) as pg:        # Every test starts with an empty database.
        pg.execute("DROP SCHEMA public CASCADE")
        pg.execute("CREATE SCHEMA public")
    monkeypatch.setattr(config, "POSTGRES_DSN", dsn)
    monkeypatch.setattr(config, "DB_PATH", str(tmp_path / "bot.db"))
    monkeypatch.setattr(config, "DB_BACKEND", "dualwrite")
    yield dsn
    postgres._close_pool()


def test_old_rows_leave_both_databases(dsn, tmp_path, monkeypatch):
    from psycopg import connect

    from src.data import housekeeping

    monkeypatch.setattr(housekeeping, "STEP_ROWS", 10)
    monkeypatch.setattr(housekeeping, "LOG_BYTES", 1)       # It empties the log of SQLite again and again
    db.init_db()
    health, prices, now = "data_source_health_history", "polymarket_price_points", datetime.now(timezone.utc)
    with db.get_connection(for_read=True) as conn:      # The databases of older versions have this table.
        conn.execute(f"CREATE TABLE {prices} (token_id TEXT, timestamp_ms INTEGER, price REAL)")
    with db.get_connection() as conn:
        for n in range(30):
            conn.execute(f"INSERT INTO {prices} (token_id, timestamp_ms, price) VALUES ('old', ?, .5)", (millis(now) - 60_000 + n,))
            conn.execute(f"INSERT INTO {health} (observed_at, source_name, status) VALUES (?, 'old', 'UP')",
                         ((now - timedelta(days=9, seconds=n)).isoformat(),))
        conn.execute(f"INSERT INTO {health} (observed_at, source_name, status) VALUES (?, 'new', 'UP')", (now.isoformat(),))
    with connect(dsn) as pg:    # The copy has kept rows that the bot's own database no longer has.
        for n in range(5):
            pg.execute(f"INSERT INTO {prices} (token_id, timestamp_ms, price) VALUES ('kept', %s, .5)", (millis(now) - 9 * 86_400_000 + n,))

    deleted = housekeeping.tidy()

    assert (deleted[prices], deleted[f"{prices} in Postgres"]) == (30, 35)
    assert deleted[health] == deleted[f"{health} in Postgres"] == 30
    with connect(dsn) as pg, db.get_connection(for_read=True) as conn:
        for place in (pg, conn):
            assert place.execute(f"SELECT token_id FROM {prices}").fetchall() == []
            assert [tuple(row) for row in place.execute(f"SELECT source_name FROM {health}").fetchall()] == [("new",)]


def test_a_wallet_search_leaves_the_same_rows_in_both_databases(dsn):
    from psycopg import connect

    from src.discovery import golden_wallet

    db.init_db()
    golden_wallet.init_golden_tables()
    now, wallets = millis(datetime.now(timezone.utc)), ["0x" + digit * 40 for digit in "123"]
    fills = [{"coin": "BTC", "side": side, "price": price, "size": 1., "time": now - 80 * HOUR + n * HOUR, "start_position": str(n % 2),
              "closed_pnl": price - 100, "fee": .1, "is_liquidation": False, "direction": ""}
             for n, (side, price) in enumerate([("buy", 100.), ("sell", 102.)] * 12)]
    copies = golden_wallet.copied_trades(fills)

    def strategy(wallet, kind):
        return {"name": kind, "description": "", "strategy_type": kind, "total_pnl": 1., "trade_count": 12, "win_rate": 1., "sharpe_ratio": 1.,
                "parameters": {"source_wallet": wallet, "coins": ["BTC"], "direction": "long"}}

    for search in (1, 2):
        for wallet in wallets:
            db.upsert_trader(wallet, total_pnl=24., trade_count=12, metadata={"copies": len(copies)})
            db.save_position_snapshot(wallet, "BTC", "long", 1., 100.)
            golden_wallet.store(wallet, fills, copies, now + search)
        db.replace_found_strategies([strategy(wallets[0], "breakout"), strategy(wallets[search], "swing_trading")])
    assert db.leave_trader_out(wallets[2], "it is a vault")
    assert db.retire_traders(datetime.now(timezone.utc).isoformat()) == 2
    golden_wallet.forget("address = ?", wallets[1])

    with connect(dsn) as pg, db.get_connection(for_read=True) as conn:
        def both(question):
            ours, copy = ([tuple(row) for row in place.execute(question).fetchall()] for place in (conn, pg))
            assert ours == copy
            return ours

        assert both("SELECT address, active, trade_count FROM traders ORDER BY address") == [(wallet, False, 12) for wallet in wallets]
        assert both("SELECT strategy_type, active, id FROM strategies ORDER BY id") == [
            ("breakout", True, 1), ("swing_trading", False, 2), ("swing_trading", False, 3)]
        assert both("SELECT address, is_golden, total_fills FROM golden_wallets ORDER BY address") == [
            (wallets[0], True, 24), (wallets[2], True, 24)]
        assert len(both("SELECT id, wallet_address, coin, side, closed_pnl, is_liquidation FROM wallet_fills ORDER BY id")) == 48
        assert len(both("SELECT id, trader_address, coin FROM position_snapshots ORDER BY id")) == 6


def test_a_copy_out_of_step_is_filled_again(dsn, capsys):
    from psycopg import connect

    from scripts import backfill_postgres, check_dualwrite_parity

    db.init_db()
    db.init_paper_account(1000.)
    wallets = ["0x" + digit * 40 for digit in "456"]
    for wallet in wallets:
        db.upsert_trader(wallet, total_pnl=1.)
        db.save_position_snapshot(wallet, "BTC", "long", 1., 100.)
    with db.get_connection() as conn:
        for details in ('{"mean": NaN}', "no JSON"):
            conn.execute("INSERT INTO research_logs (timestamp, cycle_type, summary, details) VALUES ('2026-12-27T10:00:00', 'odd', '', ?)", (details,))
    with connect(dsn) as pg:        # What an outage and an old copy leave behind.
        pg.execute("DELETE FROM position_snapshots WHERE trader_address = %s", (wallets[1],))
        pg.execute("DELETE FROM traders WHERE address = %s", (wallets[1],))
        pg.execute("INSERT INTO traders (address, first_seen, last_updated) VALUES ('gone', now(), now())")
        pg.execute("SELECT setval('position_snapshots_id_seq', 1, false)")

    assert check_dualwrite_parity.main([]) == 1
    assert "  position_snapshots: 3 in SQLite" in capsys.readouterr().out
    assert backfill_postgres.main() == 0
    assert check_dualwrite_parity.main([]) == 0
    assert "Both databases are equal." in capsys.readouterr().out
    with connect(dsn) as pg:
        assert [row[0] for row in pg.execute("SELECT address FROM traders ORDER BY address")] == wallets
        assert [tuple(row) for row in pg.execute("SELECT details, timestamp FROM research_logs ORDER BY id")] == [
            (details, datetime(2026, 12, 27, 10, tzinfo=timezone.utc)) for details in ({"mean": None}, {})]
        assert pg.execute("SELECT nextval('position_snapshots_id_seq')").fetchone() == (4,)


def test_a_copy_that_fails_leaves_everything_as_it_was(dsn):
    from psycopg import connect

    from scripts import backfill_postgres

    db.init_db()
    wallet = "0x" + "7" * 40
    db.upsert_trader(wallet, total_pnl=1.)
    db.save_position_snapshot(wallet, "BTC", "long", 1., 100.)
    with db.get_connection(for_read=True) as conn:       # Only in SQLite: a time that is none.
        conn.execute("UPDATE position_snapshots SET timestamp = 'at noon'")
    with connect(dsn) as pg:
        before = pg.execute("SELECT count(*) FROM traders").fetchone()
    with pytest.raises(Exception, match="at noon") as error:
        backfill_postgres.main()
    assert "position_snapshots" in error.value.__notes__[0]
    with connect(dsn) as pg:
        assert pg.execute("SELECT count(*) FROM traders").fetchone() == before
        assert pg.execute("SELECT count(*) FROM position_snapshots WHERE trader_address = %s", (wallet,)).fetchone() == (1,)


def test_funded_close_is_atomic_in_dualwrite(dsn, tmp_path, monkeypatch):
    from psycopg import connect

    path = tmp_path / "bot.db"
    now = datetime(2026, 1, 1, 12, 5, tzinfo=timezone.utc)
    opened = now - timedelta(minutes=20)
    monkeypatch.setattr(config, "PAPER_FUNDING_LEDGER_ENABLED", True)
    monkeypatch.setattr(config, "PAPER_TRADING_FUNDING_ENABLED", True)
    monkeypatch.setattr(config, "PAPER_PORTFOLIO_GUARD_ENABLED", False)
    monkeypatch.setattr(config, "PAPER_TRADING_TAKER_FEE_BPS", 0)
    monkeypatch.setattr(PaperTrader, "_sync_fee_tier", lambda self: None)
    monkeypatch.setattr(PaperTrader, "_apply_slippage", staticmethod(lambda price, *a, **kw: price))
    monkeypatch.setattr("src.core.clock_provider.utc_now", lambda: opened)
    db.init_db()
    assert migrations.run_migrations() == 0
    db.init_paper_account(1000.)
    trade_id = db.open_paper_trade(None, "BTC", "long", 100., 1., leverage=2., stop_loss=95.)
    ledger = FundingLedger(ledger_path(path))
    hour = millis(now) // HOUR * HOUR
    ledger.record(observed_ms=hour-30_000, oracle_prices={"BTC": 100})
    ledger.record(observed_ms=hour+20_000, rates=[{"coin": "BTC", "time": hour, "fundingRate": ".001"}])
    monkeypatch.setattr("src.core.clock_provider.utc_now", lambda: now)
    trader = PaperTrader()
    trade, = db.get_open_paper_trades()
    assert trader._close_trade(trade, 105., "take_profit")["pnl"] == pytest.approx(9.8)
    assert trader._close_trade(trade, 105., "take_profit") is None
    with connect(dsn) as pg:
        assert pg.execute("SELECT balance,total_trades FROM paper_account").fetchone() == (1009.8, 1)
        status, pnl, meta = pg.execute("SELECT status,pnl,metadata FROM paper_trades WHERE id=%s", (trade_id,)).fetchone()
        assert status == "closed" and pnl == pytest.approx(9.8)
        assert verified_cost({**trade, "closed_at": now}, meta["funding_coverage"]) == pytest.approx(.2)

    second_id = db.open_paper_trade(None, "ETH", "long", 100., 1., stop_loss=95.)
    with connect(dsn) as pg:
        # Force a PostgreSQL-only rejection between trade and balance updates.
        pg.execute("ALTER TABLE paper_trades ADD CHECK (NOT (metadata ? 'integration_reject'))")
    assert db.close_paper_trade_and_credit_account(
        second_id, 101., 1., metadata_updates={"integration_reject": True}
    )
    assert db.get_paper_account()["balance"] == pytest.approx(1010.8)
    with connect(dsn) as pg:
        assert pg.execute("SELECT status FROM paper_trades WHERE id=%s", (second_id,)).fetchone() == ("open",)
        assert pg.execute("SELECT balance,total_trades FROM paper_account").fetchone() == (1009.8, 1)
