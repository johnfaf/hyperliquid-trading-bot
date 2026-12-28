import src.data.hyperliquid_client as hl


def test_get_all_mids_returns_parsed_floats(monkeypatch):
    monkeypatch.setattr(
        hl,
        "_post",
        lambda payload, priority=None, retries=3, force_fresh=False: {
            "BTC": "123.45",
            "ETH": "oops",
            "SOL": "250.0",
        },
    )

    mids = hl.get_all_mids()

    assert mids == {"BTC": 123.45, "SOL": 250.0}
    assert isinstance(mids["BTC"], float)


def test_get_user_state_warns_once_for_invalid_address(monkeypatch, caplog):
    hl._WARNED_INVALID_ADDRESSES.clear()

    with caplog.at_level("WARNING"):
        assert hl.get_user_state("not-an-address") is None
        assert hl.get_user_state("not-an-address") is None

    warnings = [record.message for record in caplog.records if "skipping malformed address" in record.message]
    assert len(warnings) == 1


def test_get_user_state_returns_negative_equity_state(monkeypatch, caplog):
    monkeypatch.setattr(
        hl,
        "_post",
        lambda payload, priority=None, retries=3, force_fresh=False: {
            "assetPositions": [],
            "marginSummary": {
                "accountValue": "-123.45",
                "totalMarginUsed": "50",
                "totalNtlPos": "200",
            },
            "withdrawable": "-5",
        },
    )

    with caplog.at_level("WARNING"):
        state = hl.get_user_state("0x1234567890abcdef1234567890abcdef12345678")

    assert state is not None
    assert state["account_value"] == -123.45
    assert state["account_status"] == "negative_equity"
    assert state["liquidation_risk"] is True
    assert "negative account_value" in caplog.text


def test_get_user_state_skips_positions_with_invalid_entry_price(monkeypatch, caplog):
    hl._WARNED_INVALID_ENTRY_PRICES.clear()
    monkeypatch.setattr(
        hl,
        "_post",
        lambda payload, priority=None, retries=3, force_fresh=False: {
            "assetPositions": [
                {
                    "position": {
                        "coin": "BTC",
                        "szi": "1.5",
                        "entryPx": None,
                        "leverage": {"value": "3"},
                        "unrealizedPnl": "10",
                        "returnOnEquity": "0.1",
                        "marginUsed": "25",
                    }
                }
            ],
            "marginSummary": {"accountValue": "1000", "totalMarginUsed": "25", "totalNtlPos": "100"},
            "withdrawable": "900",
        },
    )

    with caplog.at_level("WARNING"):
        state = hl.get_user_state("0x1234567890abcdef1234567890abcdef12345678")

    assert state is not None
    assert state["positions"] == []
    assert "entryPx" in caplog.text


def test_get_user_fills_normalizes_hyperliquid_side_codes(monkeypatch):
    monkeypatch.setattr(
        hl,
        "_post",
        lambda payload, priority=None, retries=3: [
            {
                "coin": "BTC",
                "side": "B",
                "px": "50000",
                "sz": "0.1",
                "time": "1",
                "fee": "0.01",
                "dir": "Open Long",
                "closedPnl": "0",
                "hash": "h1",
            },
            {
                "coin": "BTC",
                "side": "A",
                "px": "50100",
                "sz": "0.1",
                "time": "2",
                "fee": "0.01",
                "dir": "Close Long",
                "closedPnl": "10",
                "hash": "h2",
            },
        ],
    )

    fills = hl.get_user_fills("0x1234567890abcdef1234567890abcdef12345678")

    assert [f["side"] for f in fills] == ["buy", "sell"]


def exchange(times, asked):
    """Answers like the real one: "userFills" ignores a start time, "userFillsByTime" gives 2,000 at a time, oldest first."""
    def post(payload, priority=None):
        asked.append(payload)
        rows = [{"coin": "BTC", "side": "B", "px": "1", "sz": "1", "dir": "Open Long", "time": at} for at in times]
        if payload["type"] == "userFills":
            return rows[-2000:][::-1]
        return [row for row in rows if row["time"] >= payload["startTime"]][:2000]
    return post


def test_trades_since_a_day_are_only_those_since_that_day(monkeypatch):
    wallet, asked = "0x" + "1" * 40, []
    monkeypatch.setattr(hl, "_post", exchange(range(1, 5001), asked))
    assert [fill["time"] for fill in hl.get_user_fills(wallet)] == list(range(3001, 5001))
    assert [fill["time"] for fill in hl.get_user_fills(wallet, start_time=4990)] == list(range(4990, 5001))
    assert [fill["time"] for fill in hl.get_user_fills(wallet, start_time=500)] == list(range(500, 5001))
    assert [request.get("startTime") for request in asked] == [None, 4990, 500, 2500, 4500]
    asked.clear()
    assert len(hl.get_user_fills(wallet, start_time=1, most=1000)) == 2000 and len(asked) == 1      # Too many to care


def test_no_answer_is_not_the_same_as_no_trades(monkeypatch):
    wallet = "0x" + "1" * 40
    answers = iter([[], None, [{"time": at} for at in range(2000)], None])
    monkeypatch.setattr(hl, "_post", lambda payload, priority=None: next(answers))
    assert hl.get_user_fills(wallet) == [] and hl.get_user_fills(wallet) is None
    assert hl.get_user_fills(wallet, start_time=1) is None               # The second page is missing


def test_get_user_state_can_skip_the_cache(monkeypatch):
    asked = []

    class Manager:
        def post(self, payload, **kwargs):
            asked.append(kwargs["force_fresh"])
            return {"assetPositions": [], "marginSummary": {}}
    monkeypatch.setattr(hl, "get_manager", Manager)

    hl.get_user_state("0x1234567890abcdef1234567890abcdef12345678")
    hl.get_user_state("0x1234567890abcdef1234567890abcdef12345678", force_fresh=True)

    assert asked == [False, True]
