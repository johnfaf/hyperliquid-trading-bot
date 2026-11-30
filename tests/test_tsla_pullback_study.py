from contextlib import closing
from hashlib import sha256
import sqlite3
import zlib

import pytest

from scripts import run_tsla_pullback_study as runner


def test_tsla_research_is_bound_to_separate_market_endpoints_and_folds():
    with closing(sqlite3.connect(":memory:")) as db:
        manifest = runner.definition(db)
        assert manifest["symbol"] == "TSLA" and manifest["quote_feed"] == "sip"
        assert (
            manifest["windows"]["calibration"][2] == manifest["windows"]["holdout"][1]
        )
        assert runner.definition(db) == manifest
        assert all("/orders" not in endpoint for endpoint in runner.ENDPOINTS.values())
        assert runner.ENDPOINTS["quotes"].endswith("/TSLA/quotes")


def test_compressed_tsla_quotes_keep_unavailable_different_from_empty():
    with closing(sqlite3.connect(":memory:")) as db:
        runner.definition(db)
        raw = b"[]"
        db.execute(
            "INSERT INTO quote_windows VALUES(?,?,?)",
            (1, zlib.compress(raw), sha256(raw).hexdigest()),
        )
        windows = runner.QuoteWindows(db, {"captured": 1})
        assert "captured" in windows and "not_captured" not in windows
        assert windows.get("captured") == [] and windows.get("not_captured") is None
        db.execute("UPDATE quote_windows SET checksum='bad' WHERE slot=1")
        with pytest.raises(ValueError, match="changed"):
            windows.get("captured")
