"""The stored prices of Polymarket questions, which bridge a restart."""
import contextlib
import json
import sqlite3

import pytest

from src.data import database as db
from src.data.polymarket_history import latest_price_points_before, store_prices
from src.data.polymarket_snapshot_codec import BLOB, SIZE, encode, raw_text
from src.learning.schema import ensure_sqlite_schema

BOOK = {"tokens": [{"token_id": "yes", "price": 0.55}, {"token_id": "no", "price": 0.45}, {"token_id": "none"}, "junk"]}
GAMMA = {"clobTokenIds": '["up","down"]', "outcomePrices": '["0.61","0.39"]'}


@pytest.fixture
def conn(monkeypatch):
    conn = sqlite3.connect(":memory:")
    conn.row_factory = sqlite3.Row
    ensure_sqlite_schema(conn)

    @contextlib.contextmanager
    def connection(for_read=False):
        yield conn
        conn.commit()

    monkeypatch.setattr(db, "get_connection", connection)
    return conn


def test_the_prices_of_both_formats_are_kept(conn):
    assert store_prices([BOOK, GAMMA, {"tokens": []}, None, "junk"], 1_000) == 4
    assert store_prices([], 1_000) == 0

    rows = conn.execute("SELECT token_id, price, timestamp_ms FROM polymarket_price_points").fetchall()
    assert {row["token_id"]: row["price"] for row in rows} == {"yes": 0.55, "no": 0.45, "up": 0.61, "down": 0.39}
    assert {row["timestamp_ms"] for row in rows} == {1_000}


def test_only_the_prices_are_kept(conn):
    store_prices([{**BOOK, "question": "Will it rain?", "description": "long " * 1000}], 1_000)
    stored = "".join(str(tuple(row)) for row in conn.execute("SELECT * FROM polymarket_price_points"))
    assert "rain" not in stored and "long" not in stored


def test_the_last_price_before_a_moment(conn):
    for at, price in ((1_000, 0.5), (2_000, 0.6), (3_000, 0.7)):
        store_prices([{"tokens": [{"token_id": "yes", "price": price}]}], at)

    assert latest_price_points_before(["yes", "other"], before_ms=3_000)["yes"]["price"] == 0.6
    assert latest_price_points_before(["yes"], before_ms=3_000, max_age_ms=500) == {}
    assert latest_price_points_before([], before_ms=3_000) == {}


def test_a_stored_question_of_older_versions_is_read_back_exactly():
    plain = json.dumps({"description": "State recorded at the source. " * 300, "outcomes": ["Yes", "No"], "cents": 0.42})
    compressed = encode(plain)
    envelope = json.loads(compressed)
    assert len(compressed) < len(plain) // 4 and BLOB in envelope
    assert raw_text(compressed) == plain == raw_text(plain)
    assert encode('{"small":"packet"}') == '{"small":"packet"}'
    with pytest.raises(ValueError, match="length"):
        raw_text(json.dumps({**envelope, SIZE: 192}))
    with pytest.raises(ValueError, match="stream"):
        raw_text(json.dumps({**envelope, BLOB: "invalid!"}))
