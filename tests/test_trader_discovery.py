"""The daily search on a made-up exchange."""
from datetime import datetime, timedelta, timezone
import json
from types import SimpleNamespace

import pytest

import config
from src.analysis.strategy_identifier import StrategyIdentifier
from src.core.cycles.research_cycle import run_discovery
from src.data import database as db
from src.data import hyperliquid_client as hl
from src.discovery import golden_wallet, trader_discovery
from src.discovery.trader_discovery import TraderDiscovery, analyze_fills, analyze_positions, candidates

PERSON, BUSY, MACHINE, WIDE, SILENT, OLD, HAND = ("0x" + f"{n:02x}" * 20 for n in range(0xa1, 0xa8))
NOW = datetime.now(timezone.utc)
MINUTE, DAY = 60_000, 86_400_000


def listed(address, account=100_000, week=50_000, month=300_000, volume=5_000_000, profit=50_000):
    windows = {"day": (0, 0), "week": (0, week), "month": (0, month), "allTime": (profit, volume)}
    return {"ethAddress": address, "accountValue": str(account), "displayName": None,
            "windowPerformances": [[name, {"pnl": str(pnl), "roi": "0", "vlm": str(vlm)}] for name, (pnl, vlm) in windows.items()]}


def fill(minutes_ago, side, price, size=1.0, held=0.0, closed=0.0, coin="BTC"):
    return {"coin": coin, "side": side, "price": price, "size": size, "time": int(NOW.timestamp() * 1000) - int(minutes_ago * MINUTE),
            "fee": 0.0, "is_liquidation": False, "start_position": str(held), "direction": "", "closed_pnl": closed}


def round_trips(count, every_minutes, gain=1.0):
    fills = []
    for i in range(count):
        start = 5 + every_minutes * (count - i)
        fills += [fill(start, "buy", 100.0), fill(start - every_minutes / 2, "sell", 100.0 + gain, held=1.0, closed=gain)]
    return fills


def position(coin="BTC", side="long", size=1.0, entry=100.0):
    return {"coin": coin, "side": side, "size": size, "entry_price": entry, "leverage": 3, "unrealized_pnl": 5.0, "margin_used": 30.0}


@pytest.fixture
def exchange(tmp_path, monkeypatch):
    """Which wallets the leaderboard names, and what the exchange tells about each.  None is no answer."""
    monkeypatch.setattr(config, "DB_PATH", str(tmp_path / "bot.db"))
    monkeypatch.setattr(db, "_DB_PATH", config.DB_PATH)
    db.init_db()
    golden_wallet.init_golden_tables()
    world = SimpleNamespace(board=[], held={}, fills={}, asked=[])

    def state(address):
        world.asked.append(address)
        held = world.held.get(address, [])
        return None if held is None else {"positions": held, "account_value": 0.0, "total_margin_used": 0.0}

    monkeypatch.setattr(hl, "get_leaderboard", lambda: {"leaderboardRows": world.board} if world.board else None)
    monkeypatch.setattr(hl, "get_user_state", state)
    monkeypatch.setattr(hl, "get_user_fills", lambda address, start_time=None, most=0: world.fills.get(address, []))
    monkeypatch.setattr(hl, "get_asset_contexts", lambda: {"BTC": {"mark_price": 101.0}})
    return world


def wallets():
    with db.get_connection(for_read=True) as conn:
        return {row["address"]: {**dict(row), "metadata": json.loads(row["metadata"])} for row in conn.execute("SELECT * FROM traders")}


@pytest.mark.parametrize("change", [
    {"account": 9_000}, {"volume": 900_000}, {"profit": 0}, {"profit": -5_000}, {"week": 0},
    {"month": 5_000_000}, {"month": 40_000},
])
def test_only_wallets_that_trade_like_a_person_and_made_money_are_looked_at(change):
    better, good = listed(OLD, profit=80_000), listed(PERSON.upper().replace("0X", "0x"))
    assert [w["address"] for w in candidates({"leaderboardRows": [good, listed(BUSY, **change), {"ethAddress": SILENT}, better]})] == [OLD, PERSON]


def test_no_leaderboard_has_no_candidates():
    assert candidates(None) == candidates([]) == candidates({}) == []


def test_a_search_keeps_people_and_sorts_out_machines(exchange):
    exchange.board = [listed(address) for address in (PERSON, BUSY, MACHINE, WIDE)]
    exchange.held = {PERSON: [position()], WIDE: [position(coin=f"C{n}") for n in range(16)]}
    exchange.fills = {
        PERSON: round_trips(12, 24 * 60) + [fill(1, "buy", 5.0, coin="@107"), fill(1, "buy", 5.0, coin="xyz:TSLA")],
        BUSY: [fill(n, "buy", 100.0) for n in range(trader_discovery.MAX_FILLS + 1)], MACHINE: round_trips(400, 10)}
    people = TraderDiscovery().run_discovery_cycle()

    assert [person["address"] for person in people] == [PERSON]
    assert people[0]["trade_analysis"]["total_trades"] == 12 and people[0]["position_analysis"]["bias"] == "strongly_long"
    found = wallets()
    assert {address: row["active"] for address, row in found.items()} == {PERSON: 1, BUSY: 0, MACHINE: 0, WIDE: 0}
    person = found[PERSON]
    assert (person["trade_count"], person["win_rate"], person["total_pnl"]) == (12, 1.0, 12.0)
    assert person["account_value"] == 100_000        # The exchange says 0 when the money lies outside the perpetuals.
    assert (person["metadata"]["status"], person["metadata"]["copies"], person["metadata"]["raw_fill_count"]) == ("active_candidate", 12, 24)
    assert found[BUSY]["metadata"]["bot_detector"]["reason"] == "More than 4,000 trades in 60 days"
    assert found[WIDE]["metadata"]["bot_detector"]["reason"] == "16 positions at a time"
    assert found[MACHINE]["metadata"]["bot_detector"]["score"] == 1.0
    assert all(found[bot]["metadata"]["status"] == "bot_detected" for bot in (BUSY, MACHINE, WIDE))
    assert db.get_known_bot_addresses() == {BUSY, MACHINE, WIDE}

    with db.get_connection() as conn:
        held = [row["trader_address"] for row in conn.execute("SELECT trader_address FROM position_snapshots")]
        assert [tuple(row) for row in conn.execute("SELECT address, is_golden FROM golden_wallets")] == [(PERSON, 1)]
    assert held.count(PERSON) == 1
    assert person["metadata"]["copies_result"] == pytest.approx(12 * (0.01 - 0.003))
    assert [row["address"] for row in db.get_copyable_traders(valid_only=True)] == [PERSON]


def test_who_is_not_found_again_is_dropped_but_is_no_bot(exchange):
    for address, days, meta in ((OLD, 5, {"copies": 3}), (HAND, 5, {"copies": 3}), (SILENT, 1, {"copies": 3}), (MACHINE, 0, {}),
                                ("0x" + "11" * 20, 0, {"venue": "lighter"})):
        db.upsert_trader(address, total_pnl=100.0, trade_count=20, metadata={"status": "active_candidate", **meta})
        with db.get_connection() as conn:
            conn.execute("UPDATE traders SET last_updated = ? WHERE address = ?", ((NOW - timedelta(days=days)).isoformat(), address))
    db.leave_trader_out(HAND, "it is a vault")
    exchange.board, exchange.held = [listed(address) for address in (PERSON, HAND, SILENT)], {SILENT: None}
    TraderDiscovery().run_discovery_cycle()

    assert exchange.asked == [PERSON, SILENT]               # Not the one that was left out by hand.
    found = wallets()
    assert {address: row["active"] for address, row in found.items() if address != PERSON} == {
        OLD: 0, HAND: 0, SILENT: 1, MACHINE: 0, "0x" + "11" * 20: 1}    # MACHINE is from a version that tested no copies.
    assert found[OLD]["metadata"]["status"] == db.NOT_FOUND and found[SILENT]["total_pnl"] == 100.0
    assert db.get_known_bot_addresses() == {HAND}


def test_a_wallet_taken_for_a_bot_gets_another_chance_after_a_month(exchange):
    exchange.board, exchange.fills = [listed(MACHINE)], {MACHINE: round_trips(400, 10)}
    search = TraderDiscovery()
    search.run_discovery_cycle()
    exchange.board.append(listed(PERSON))
    search.run_discovery_cycle()
    assert exchange.asked == [MACHINE, PERSON]
    with db.get_connection() as conn:
        conn.execute("UPDATE traders SET last_updated = ? WHERE address = ?", ((NOW - timedelta(days=31)).isoformat(), MACHINE))
    exchange.fills = {}
    search.run_discovery_cycle()
    assert wallets()[MACHINE]["active"] == 1


def test_a_search_without_an_answer_raises_and_changes_nothing(exchange):
    db.upsert_trader(OLD, total_pnl=100.0, trade_count=20, metadata={"copies": 3})
    with db.get_connection() as conn:
        conn.execute("UPDATE traders SET last_updated = ?", ((NOW - timedelta(days=9)).isoformat(),))
    with pytest.raises(RuntimeError, match="no leaderboard"):
        TraderDiscovery().run_discovery_cycle()
    exchange.board = [listed("0x" + f"{n:040x}") for n in range(1, 60)]
    exchange.held = {row["ethAddress"]: None for row in exchange.board}
    with pytest.raises(RuntimeError, match="did not answer"):
        TraderDiscovery().run_discovery_cycle()
    assert len(exchange.asked) < 30 and wallets()[OLD]["active"] == 1


def test_what_a_wallet_does_becomes_a_strategy_and_each_search_replaces_them(exchange):
    def strategies(**which):
        rows = db.get_active_strategies(**which)
        return {(row["strategy_type"], json.loads(row["parameters"])["direction"], row["id"]) for row in rows}

    db.save_strategy("found long ago", "", "breakout", {"source_wallet": OLD, "coins": ["ETH"], "direction": "long"}, trade_count=500)
    db.save_strategy("from the other exchange", "", "lighter_volume_leader", {"venue": "lighter", "source_trader": SILENT, "coins": ["ETH"], "direction": "long"})
    exchange.board, exchange.fills = [listed(PERSON)], {PERSON: round_trips(12, 24 * 60)}
    exchange.held = {PERSON: [position(size=900.0)]}
    bot = SimpleNamespace(discovery=TraderDiscovery(), identifier=StrategyIdentifier())
    run_discovery(bot)
    first = strategies()
    mine = {row for row in first if row[0] != "lighter_volume_leader"}
    assert mine and {side for _kind, side, _id in mine} == {"long"} and "breakout" not in {kind for kind, _side, _id in first}
    assert len(first) == len(mine) + 1

    exchange.held = {PERSON: [position(side="short", size=900.0, entry=102.0)]}
    run_discovery(bot)
    second = {row for row in strategies() if row[0] != "lighter_volume_leader"}
    assert {side for _kind, side, _id in second} == {"short"}
    assert all(place in {row[2] for row in mine} for kind, _side, place in second if kind in {row[0] for row in mine})
    assert db.recover_valid_inactive_strategies(limit=50) == []         # What was replaced stays away.


def test_the_figures_of_a_wallet():
    fills = [fill(2 * 24 * 60, "buy", 100.0, size=2), fill(60, "sell", 110.0, closed=20.0), fill(30, "sell", 95.0, closed=-5.0)]
    figures = analyze_fills(fills)
    assert (figures["total_trades"], figures["winning_trades"], figures["win_rate"]) == (2, 1, 0.5)
    assert (figures["total_closed_pnl"], figures["avg_win"], figures["avg_loss"], figures["profit_factor"]) == (15.0, 20.0, -5.0, 4.0)
    assert figures["avg_roi"] == pytest.approx(15.0 / (405.0 / 3 * 2)) and figures["trading_frequency"] == "position_trader"
    assert analyze_fills(fills[:2])["profit_factor"] is None            # Nobody knows it without a loss.
    assert analyze_fills([])["trading_frequency"] == "inactive"

    placed = analyze_positions([position(size=3.0), position(coin="ETH", side="short")])
    assert (placed["bias"], placed["num_longs"], placed["num_shorts"], placed["long_pct"]) == ("strongly_long", 1, 1, 0.75)
    assert (placed["total_notional"], placed["avg_leverage"], placed["coins"], placed["concentration"]) == (400.0, 3, ["BTC", "ETH"], "concentrated")
    assert analyze_positions([])["bias"] == "neutral"
