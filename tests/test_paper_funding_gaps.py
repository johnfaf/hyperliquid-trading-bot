from contextlib import closing
from datetime import UTC, datetime, timedelta
import json
import sqlite3

from scripts.capture_paper_funding import capture
from src.trading.paper_funding import FundingLedger, MODEL, ledger_path, millis, verified_cost
from src.trading.paper_funding_health import funding_health

HOUR = datetime(2026, 12, 7, 11, tzinfo=UTC)
START = HOUR-timedelta(minutes=10)
CLOSE = HOUR+timedelta(seconds=10)
PROBE = HOUR+timedelta(seconds=25)


def ledger(path, *, oracle=()):
    funding = FundingLedger(ledger_path(path))
    funding.record(observed_ms=millis(HOUR)-30000, oracle_prices={coin: 100 for coin in oracle})
    with closing(sqlite3.connect(path)) as db, db:
        db.executescript("""
            CREATE TABLE paper_trades(
                coin TEXT,side TEXT,size REAL,leverage REAL,opened_at TEXT,closed_at TEXT,metadata TEXT,status TEXT,pnl REAL
            );
        """)
    return funding


def add_closed(path, funding, coin, *, opened=START, ended=CLOSE, model=True, source="strategy", corrupt=False):
    position = {"coin": coin, "side": "long", "size": 1, "leverage": 1,
                "opened_at": opened.isoformat(), "closed_at": ended.isoformat()}
    metadata = {"strategy_type": "scalping", "source": source, "close_reason": "stop_loss",
                "gross_pnl_before_fees": 10., "total_fees_paid": 0., "funding_accrued": 0.}
    if model:
        metadata["paper_funding_model"] = MODEL
        metadata["funding_coverage"] = funding.position(position, now=ended)
        if corrupt:
            metadata["funding_coverage"]["missing_hours"] = [millis(HOUR)+1]
    with closing(sqlite3.connect(path)) as db, db:
        db.execute("INSERT INTO paper_trades VALUES (?, 'long', 1, 1, ?, ?, ?, 'closed', 10)",
                   (coin, opened.isoformat(), ended.isoformat(), json.dumps(metadata)))
    return position, metadata


def test_late_rate_is_observed_once_and_original_close_stays_unverified(tmp_path):
    path = tmp_path/"paper.db"
    funding = ledger(path, oracle=("BTC",))
    position, metadata = add_closed(path, funding, "BTC")
    before = path.read_bytes()
    calls = []

    def send(request):
        calls.append(request)
        return [{"coin": "BTC", "time": millis(HOUR)+8000, "fundingRate": ".001"}]

    initial = funding_health(path, PROBE)
    assert initial["unverified_closes"] == 1
    assert initial["close_gap_hours"] == {"missing_rate": 1}
    observed = [PROBE, PROBE+timedelta(seconds=1)]
    result = capture(path, send=send, clock=lambda: observed.pop(0))
    assert result["late_receipt_requests"] == 1 and result["published_rate_rows"] == 1
    assert calls == [{"type": "fundingHistory", "coin": "BTC", "startTime": millis(HOUR),
                      "endTime": millis(PROBE)}]
    again = capture(path, send=send, clock=lambda: PROBE+timedelta(minutes=1))
    assert again["published_rate_rows"] == 0 and len(calls) == 1
    after = funding_health(path, PROBE+timedelta(minutes=1))
    assert after["close_gap_hours"] == {"rate_arrived_after_close": 1}
    assert after["verified_closes"] == 0 and after["unverified_closes"] == 1
    assert verified_cost(position, metadata["funding_coverage"]) is None
    assert funding.position(position, now=CLOSE)["state"] == "incomplete"
    assert funding.position(position, now=PROBE+timedelta(minutes=1))["receipts"][0]["received_ms"] == millis(PROBE)+1000
    assert path.read_bytes() == before


def test_recovery_ignores_legacy_missing_oracle_old_and_malformed_closes(tmp_path):
    path = tmp_path/"paper.db"
    funding = ledger(path, oracle=("BTC", "DOGE", "SOL"))
    add_closed(path, funding, "BTC", model=False)
    add_closed(path, funding, "ETH")
    add_closed(path, funding, "DOGE", corrupt=True)
    add_closed(path, funding, "SOL", opened=START-timedelta(hours=3), ended=CLOSE-timedelta(hours=3))
    capture(path, send=lambda _: (_ for _ in ()).throw(AssertionError("unexpected request")), clock=lambda: PROBE)
    report = funding_health(path, PROBE)
    assert report["legacy_cross_hour_closes"] == 1
    assert report["verified_closes"] == 0 and report["unverified_closes"] == 3
    assert report["close_gap_hours"] == {"missing_oracle": 2}


def test_modeled_cohort_does_not_pool_routes_or_count_no_hour_as_failure(tmp_path):
    path = tmp_path/"paper.db"
    funding = ledger(path)
    add_closed(path, funding, "BTC", model=False)
    add_closed(path, funding, "BTC", opened=HOUR+timedelta(seconds=2))
    add_closed(path, funding, "BTC", source="arena_champion")
    add_closed(path, funding, "ETH")
    direct = funding_health(path, PROBE, days=30, coin="BTC", strategy_type="scalping", source="strategy")
    assert direct["legacy_cross_hour_closes"] == 1
    assert direct["modeled_closes"] == direct["no_settlement_due_closes"] == 1
    assert direct["cross_hour_closes"] == direct["unverified_closes"] == 0
    assert not funding_health(tmp_path/"missing.db", PROBE)["available"]


def test_capture_prioritizes_open_positions_and_caps_extra_assets(tmp_path):
    from scripts.capture_paper_funding import MAX_LATE_ONLY_ASSETS

    path = tmp_path/"paper.db"
    closed = [f"LATE{i}" for i in range(MAX_LATE_ONLY_ASSETS+2)]
    funding = ledger(path, oracle=closed)
    for coin in closed:
        add_closed(path, funding, coin)
    with closing(sqlite3.connect(path)) as db, db:
        db.execute("INSERT INTO paper_trades VALUES ('ZZZ','long',1,1,?,NULL,?,'open',NULL)",
                   (START.isoformat(), json.dumps({"paper_funding_model": MODEL})))
    calls = []

    def send(request):
        calls.append(request["coin"])
        return []

    result = capture(path, send=send, clock=lambda: PROBE)
    assert calls == ["ZZZ", *closed[:MAX_LATE_ONLY_ASSETS]]
    assert result["late_receipt_requests"] == MAX_LATE_ONLY_ASSETS
