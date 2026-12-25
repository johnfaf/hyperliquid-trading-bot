"""The verdict: passes a real edge, fails luck, costs, and a strategy that stopped working."""
import hashlib
import io
import json
import zipfile

import numpy as np
import pytest

from scripts import strategy_check as command
from src.backtest import history as archive
from src.backtest.simulator import DAY_MS, HOUR_MS, Costs, Exits, Limits, Market, Order
from src.backtest.strategy_check import check, flip_blocks, runs_needed, shift_dates

BAR = 900_000
DAYS = 240


@pytest.fixture(scope="module")
def world():
    """Three coins sharing a market factor, and what each will do over the next 12 hours."""
    rng = np.random.default_rng(5)
    bars = DAYS * 96
    common = rng.normal(0, 0.0015, bars)
    markets, future = {}, {}
    for coin in ("A", "B", "C"):
        close = 100 * np.exp(np.cumsum(common + rng.normal(0, 0.0015, bars)))
        open_ = np.r_[100, close[:-1]]
        markets[coin] = Market(np.arange(bars) * BAR, open_, np.maximum(open_, close), np.minimum(open_, close), close,
                               funding=(np.arange(0, bars * BAR, 8 * HOUR_MS), np.zeros(DAYS * 3)))
        future[coin] = np.sign(np.r_[close[48:] - close[:-48], np.ones(48)])
    return markets, future


def orders_with_skill(world, skill, seed=1):
    """One order per coin and day whose direction is right with probability ``skill(day)``."""
    markets, future = world
    rng = np.random.default_rng(seed)
    exits = Exits(stop_pct=0.10, max_hold_ms=12 * HOUR_MS)
    return [
        Order(coin, int(future[coin][day * 96] * (1 if rng.random() < skill(day) else -1)), day * DAY_MS, 0.3, exits)
        for day in range(1, DAYS - 1) for coin in markets
    ]


def judge(world, orders, **kwargs):
    return check(world[0], orders, start=0, holdout=DAYS // 2 * DAY_MS, end=DAYS * DAY_MS, limits=Limits(10, 2.0),
                 **{"runs": 100, **kwargs})


def test_a_real_edge_passes(world):
    report = judge(world, orders_with_skill(world, lambda day: 0.65))

    assert report["passed"] is True and report["failures"] == []
    for kind in ("flipped", "shifted"):
        assert report["random_copies"][kind]["beaten"] == 100
        assert report["random_copies"][kind]["chance"] == pytest.approx(1 / 101, abs=1e-4)


def test_random_runs_stop_once_failure_is_certain_but_never_before_a_pass(world):
    hopeless = judge(world, orders_with_skill(world, lambda day: 0.45), runs=2_000)
    good = judge(world, orders_with_skill(world, lambda day: 0.65), runs=300)

    assert {c["runs"] for c in hopeless["random_copies"].values()} <= set(range(100, 200)) and not hopeless["passed"]
    assert {c["runs"] for c in good["random_copies"].values()} == {300} and good["passed"]


def test_a_profitable_edge_that_costs_eat_fails(world):
    orders = orders_with_skill(world, lambda day: 0.65)

    report = judge(world, orders, costs=Costs(fee_bps=60))

    assert report["passed"] is False
    assert any("lost money" in reason for reason in report["failures"])


def test_an_edge_that_stopped_working_fails(world):
    report = judge(world, orders_with_skill(world, lambda day: 0.75 if day < DAYS // 2 else 0.5))

    assert report["selection"]["return_pct"] > 10
    assert report["passed"] is False


def test_an_edge_only_in_the_holdout_fails(world):
    report = judge(world, orders_with_skill(world, lambda day: 0.42 if day < DAYS // 2 else 0.70))

    assert report["holdout"]["return_pct"] > 0
    assert all(copies["beaten"] == copies["runs"] for copies in report["random_copies"].values())
    assert report["failures"] == [f"lost money in the selection period ({report['selection']['return_pct']:+.1f}%)"]


def test_picking_good_days_with_no_view_on_direction_is_not_enough():
    """On every other day price swings both ways, so a trade in either direction reaches its target."""
    swing = np.r_[np.linspace(0, 0.02, 24), np.linspace(0.02, -0.02, 48), np.linspace(-0.02, 0, 24)]
    close = 100 * (1 + np.concatenate([swing if day % 2 else np.zeros(96) for day in range(DAYS)]))
    open_ = np.r_[100, close[:-1]]
    markets = {"A": Market(np.arange(DAYS * 96) * BAR, open_, np.maximum(open_, close), np.minimum(open_, close), close)}
    sides = np.random.default_rng(0).choice([-1, 1], DAYS)
    orders = [Order("A", int(sides[day]), day * DAY_MS, 0.5, Exits(0.1, 0.01, max_hold_ms=20 * HOUR_MS))
              for day in range(1, DAYS - 1, 2)]

    report = check(markets, orders, start=0, holdout=DAYS // 2 * DAY_MS, end=DAYS * DAY_MS, runs=100,
                   block_days=1, limits=Limits(10, 2.0))

    assert report["holdout"]["return_pct"] > 0 and report["selection"]["return_pct"] > 0
    assert [reason.split(" did")[0] for reason in report["failures"] if "did as well" in reason][0] == "random directions"
    assert report["passed"] is False


def test_always_long_in_a_rising_market_is_not_skill():
    bars = DAYS * 96
    close = 100 * np.exp(np.linspace(0, 1.5, bars) + np.cumsum(np.random.default_rng(3).normal(0, 0.001, bars)))
    open_ = np.r_[100, close[:-1]]
    markets = {"A": Market(np.arange(bars) * BAR, open_, np.maximum(open_, close), np.minimum(open_, close), close)}
    orders = [Order("A", 1, day * DAY_MS, 0.5, Exits(0.2, max_hold_ms=20 * HOUR_MS)) for day in range(1, DAYS - 1)]

    report = check(markets, orders, start=0, holdout=DAYS // 2 * DAY_MS, end=DAYS * DAY_MS, runs=100,
                   costs=Costs(0, 0, 0), limits=Limits(10, 2.0))

    assert report["selection"]["return_pct"] > 20 and report["holdout"]["return_pct"] > 20
    assert report["random_copies"]["flipped"]["beaten"] == 100   # Random directions alone would be fooled.
    assert report["passed"] is False
    assert any("random dates" in reason for reason in report["failures"])


def test_too_few_trades_cannot_pass(world):
    orders = [o for o in orders_with_skill(world, lambda day: 1.0) if o.time // DAY_MS % 14 == 0 and o.coin == "A"]

    report = judge(world, orders)

    assert report["passed"] is False
    assert any("trades in the holdout" in reason for reason in report["failures"])


def test_checking_more_strategies_raises_the_bar(world):
    orders = orders_with_skill(world, lambda day: 0.65)

    alone, batch = judge(world, orders), judge(world, orders, checked_together=14)

    assert (alone["chance_allowed"], batch["chance_allowed"]) == (0.05, pytest.approx(0.05 / 14, abs=1e-5))
    assert alone["passed"] and not batch["passed"]   # 100 random runs cannot show odds this long...
    assert judge(world, orders, checked_together=14, runs=runs_needed(14))["passed"]   # ...but enough runs can.


def test_same_seed_gives_the_same_report(world):
    orders = orders_with_skill(world, lambda day: 0.55)
    assert judge(world, orders, seed=3) == judge(world, list(reversed(orders)), seed=3)


def test_holdout_must_be_inside_the_window(world):
    with pytest.raises(ValueError):
        check(world[0], [], start=0, holdout=0, end=DAY_MS)


def test_blocks_flip_all_coins_together():
    exits = Exits(0.1)
    orders = [Order(coin, 1, day * DAY_MS, 0.1, exits) for day in range(60) for coin in "AB"]
    flipped = [Order(o.coin, -1, o.time, o.fraction, exits) for o in orders]

    out = flip_blocks(orders, flipped, np.random.default_rng(0), 3 * DAY_MS)

    sides = {}
    for o in out:
        sides.setdefault(o.time // (3 * DAY_MS), set()).add(o.side)
    assert all(len(s) == 1 for s in sides.values())
    assert set.union(*sides.values()) == {1, -1}


def test_shifting_moves_everything_together_and_stays_in_the_window():
    orders = [Order("A", side, day * DAY_MS, 0.1, Exits(0.1)) for day, side in ((100, 1), (101, 1), (150, -1))]

    for seed in range(20):
        moved = shift_dates(orders, np.random.default_rng(seed), 3 * DAY_MS, 100 * DAY_MS, 200 * DAY_MS)
        assert all(100 * DAY_MS <= o.time < 200 * DAY_MS for o in moved)
        assert len({(m.time - o.time) % (100 * DAY_MS) for o, m in zip(orders, moved)}) == 1
        assert abs(moved[0].time - orders[0].time) >= 3 * DAY_MS
        assert [o.side for o in moved] == [1, 1, -1]


# --- history archives ---------------------------------------------------------------------

def zipped(name, rows, header):
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as z:
        z.writestr(name.replace(".zip", ".csv"), "\n".join([header, *(",".join(map(str, r)) for r in rows)]))
    return buffer.getvalue()


@pytest.fixture
def fake_archive(monkeypatch):
    """Two small months of BTC, served as the real archive would."""
    files = {}
    start = {"2026-01": 1_767_225_600_000, "2026-02": 1_769_904_000_000}
    for month, t0 in start.items():
        bars = [(t0 + i * 300_000, 100 + i, 102 + i, 99 + i, 101 + i, 5, 0) for i in range(24)]
        funding = [(t0 + i * 8 * HOUR_MS + 3, 8, 0.0001) for i in range(3)]
        for name, rows, header in (
            (f"BTCUSDT-5m-{month}.zip", bars, "open_time,open,high,low,close,volume,close_time"),
            (f"BTCUSDT-fundingRate-{month}.zip", funding, "calc_time,funding_interval_hours,last_funding_rate"),
        ):
            files[name] = zipped(name, rows, header)
            files[name + ".CHECKSUM"] = f"{hashlib.sha256(files[name]).hexdigest()}  {name}\n".encode()

    def get(session, url, timeout):
        body = files.get(url.rsplit("/", 1)[1])
        response = archive.requests.Response()
        response.status_code, response._content = (200, body) if body is not None else (404, b"")
        return response
    monkeypatch.setattr(archive.requests.Session, "get", get)
    return files


def test_download_verifies_stores_and_reloads(fake_archive, tmp_path):
    archive.download("BTC", "2025-12", "2026-02", tmp_path)   # December predates the listing.

    history = archive.load("BTC", tmp_path)
    assert len(history.time) == 48 and history.funding_time.tolist()[1] - history.funding_time.tolist()[0] == 8 * HOUR_MS
    assert len(json.loads((tmp_path / "BTC.json").read_text())["sha256"]) == 4
    hourly = history.bars(HOUR_MS)
    assert hourly["open"].tolist() == [100, 112, 100, 112]
    assert hourly["high"].tolist() == [113, 125, 113, 125]
    assert hourly["volume"].tolist() == [60] * 4


def test_corrupt_archive_is_refused(fake_archive, tmp_path):
    fake_archive["BTCUSDT-5m-2026-02.zip"] += b"x"
    with pytest.raises(ValueError, match="checksum mismatch"):
        archive.download("BTC", "2026-01", "2026-02", tmp_path)
    assert not (tmp_path / "BTC.npz").exists()


def test_hole_in_the_middle_of_history_is_refused(fake_archive, tmp_path):
    with pytest.raises(ValueError, match="missing archives for BTC"):
        archive.download("BTC", "2026-01", "2026-03", tmp_path)


def test_incomplete_bars_are_dropped():
    keep = np.r_[0:12, 13:24]   # One 5-minute bar of the second hour is missing.
    prices = np.full(23, 100.0)
    history = archive.History("X", keep * 300_000, *[prices] * 4, np.ones(23), np.array([0]), np.array([0.0]))
    assert history.bars(HOUR_MS)["time"].tolist() == [0]


@pytest.mark.parametrize("coin,expected", [("BTC", "BTCUSDT"), ("kPEPE", "1000PEPEUSDT"), ("KAS", "KASUSDT")])
def test_symbols(coin, expected):
    assert archive.symbol(coin) == expected


# --- the command --------------------------------------------------------------------------

@pytest.fixture
def folder(tmp_path):
    rng = np.random.default_rng(2)
    for coin in ("BTC", "ETH"):
        bars = 288 * 40
        close = 100 * np.exp(np.cumsum(rng.normal(0, 0.002, bars)))
        open_ = np.r_[100, close[:-1]]
        settled = np.arange(0, bars * 300_000, 8 * HOUR_MS)
        np.savez(tmp_path / f"{coin}.npz", time=np.arange(bars) * 300_000, open=open_, close=close,
                 high=np.maximum(open_, close), low=np.minimum(open_, close), volume=rng.uniform(1, 9, bars),
                 funding_time=settled, funding_rate=np.full(len(settled), 1e-4))
    return tmp_path


def test_command_judges_strategies_and_agents(folder, capsys):
    out = folder / "report.json"

    assert command.main(["run", "--folder", str(folder), "--strategies", "breakout,agent:momentum_long",
                         "--runs", "20", "--workers", "1", "--json", str(out)]) == 0

    saved = json.loads(out.read_text())
    assert [r["strategy"] for r in saved["reports"]] == ["breakout", "agent:momentum_long"]
    assert all(r["holdout"]["trades"] > 0 and r["holdout"]["fees"] > 0 for r in saved["reports"])
    assert all(r["checked_together"] == 2 for r in saved["reports"])
    printed = capsys.readouterr().out
    assert "not Hyperliquid's" in printed and "0 of 2 passed" in printed


def test_command_expands_groups_and_rejects_unknown_names():
    assert len(command.expand("all")) == 14 and len(command.expand("agents,agent:breakout")) == 10
    with pytest.raises(SystemExit, match="unknown strategy nope"):
        command.expand("nope")
