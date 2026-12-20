from contextlib import closing
import json
import sqlite3

import pytest

from scripts import export_tradingview as export


def example(**changes):
    return {"opened_at": "2026-12-07T00:05:00.456789Z", "closed_at": "2026-12-07T12:05:00+00:00",
            "coin": "BTC", "entry_price": 100, "exit_price": 110, "side": "long", "status": "closed",
            "pnl": 9.7, "strategy": "test", "reason": "take_profit", "copied": 0, **changes}


def test_paper_entries_separate_from_results_and_sorted():
    closed = example()
    opened = example(opened_at="2026-12-07T10:05:00+00:00", closed_at=None, exit_price=None, status="open")
    rows = list(export.paper_trades([opened, closed]))
    events = export.records(rows)["BTC"].split(";")
    assert events == ["1796601900456|LONG|100|1|test", "1796637900000|LONG|100|2|test",
                      "1796645100000|EXIT|110|1|take_profit|9.7|100|LONG"]
    rendered = export.render(rows, [], "2026-12-20")
    assert 'input.string("Paper log", "Source"' in rendered
    assert "packed +=" not in export.TEMPLATE.read_text(encoding="utf-8")
    assert "strategy.entry" not in rendered and "strategy.exit" not in rendered


def test_read_only_projection_omits_live_mirrors_and_unrelated_fields(tmp_path):
    path = tmp_path / "paper.db"
    with closing(sqlite3.connect(path)) as db, db:
        db.execute("""CREATE TABLE paper_trades (id INTEGER PRIMARY KEY, opened_at, closed_at, coin,
                     side, entry_price, exit_price, pnl, status, metadata)""")
        for idx, meta in enumerate([{"source_trader": "private-source"}, {"live_mirror": True}]):
            db.execute("INSERT INTO paper_trades VALUES(?,?,?,?,?,?,?,?,?,?)",
                       (idx, "2026-12-01T00:00:00Z", None, "BTC", "short", 10, None, 0, "open", json.dumps(meta)))
    rows = export.paper_rows(path)
    assert len(rows) == 1
    assert "private-source" not in json.dumps(rows)
    assert export.records(export.paper_trades(rows))["BTC"].endswith("|SHORT|10|1|paper")


@pytest.mark.parametrize("changes", [
    {"entry_price": float("nan")}, {"exit_price": 0}, {"opened_at": "2026-12-07T00:00:00"},
    {"coin": 'BTC"\nalert()'}, {"strategy": 'test"\nalert()'}, {"reason": "a;b"},
    {"closed_at": None}, {"closed_at": "2026-01-01T00:00:00Z"},
])
def test_bad_data_fails_closed(changes):
    with pytest.raises(ValueError):
        export.records(export.paper_trades([example(**changes)]))


def test_hedge_is_never_labeled_as_a_naked_short(tmp_path, monkeypatch):
    from hashlib import sha256
    trade = {"symbol": "ETH", "side": -1, "reason": "basis", "weight": .2, "entry": 99,
             "exit": 101, "spot_entry": 98, "spot_exit": 100, "net": 1.25,
             "signal": "2026-12-07T00:00:00Z", "exit_time": "2026-12-13T23:55:00Z"}
    path = tmp_path / "joined.json"
    path.write_text(json.dumps({"results": {"eth": {"billed": {"trades": 1, "fills": [trade]}}}}))
    manifest = tmp_path / "evidence.json"
    manifest.write_text(json.dumps({"hashes": {"joined": sha256(path.read_bytes()).hexdigest()}}))
    monkeypatch.setattr(export, "PIN", sha256(manifest.read_bytes()).hexdigest())
    events = export.records(export.study_trades(tmp_path))["ETH"]
    assert events.startswith("1796601900000|HEDGE|99|1|") and "spot exit at 100" in events
    path.write_text("{}")
    with pytest.raises(ValueError, match="changed"):
        list(export.study_trades(tmp_path))


def test_maximum_history_budget():
    with pytest.raises(ValueError, match="250"):
        export.records(export.paper_trades([example()] * 251))
