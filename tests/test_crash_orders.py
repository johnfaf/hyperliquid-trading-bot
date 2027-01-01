"""Test orders of the crash buyer: whatever goes wrong on the way, the books match the exchange and nothing is bought twice."""
import argparse
import json
import random
import sqlite3
import subprocess
import sys
from collections import Counter, defaultdict
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace

import pytest
import requests
from eth_account import Account
from eth_account.messages import encode_typed_data

from scripts import crash_buyer as command
from src.core import email_alarm
from src.signals.crash_dips import Rule
from src.trading import hyperliquid_account, testnet
from src.trading.crash_buyer import CrashBuyer, path_for, status
from src.trading.crash_orders import OrderBuyer, drill

KEY = "0x" + "11" * 32
AGENT = Account.from_key(KEY).address.lower()
OWNER = "0x" + "a" * 40
MINUTE = 60_000


class Clock:
    """The exchange's time.  This computer's own may be wrong by ``error``."""
    ms, error = 1_800_000_000_000, 0

    def wait(self, seconds):
        self.ms += int(seconds * 1000)


class Exchange:
    """Hyperliquid as its documentation and its public order histories show it.

    ``fault(kind)`` may break a request.  Its kind is "order", or the type of a question.
    """

    def __init__(self, clock, network="test"):
        self.clock, self.network = clock, network
        self.url, self.source = {"test": ("https://api.hyperliquid-testnet.xyz", "b"), "real": ("https://api.hyperliquid.xyz", "a")}[network]
        self.price = {"BTC": Decimal("49500"), "ETH": Decimal("1591.7"), "kPEPE": Decimal("0.003929"),
                      "SOL": Decimal("61.147"), "GONE": Decimal("1"), "ISO": Decimal("1")}
        self.decimals = {"BTC": 5, "ETH": 4, "kPEPE": 0, "SOL": 2, "GONE": 0, "ISO": 0}
        self.names, self.depth = list(self.price), Decimal("1e9")   # Dollars offered at the best price
        self.delisted = {"GONE"}
        self.roles = {"test": {}, "real": {}, network: {AGENT: {"role": "agent", "data": {"user": OWNER}}}}
        self.mode, self.perps, self.spot, self.ends = "default", "1000", "0", None   # Money, and when the key ends
        self.isolated = set()
        self.position, self.fills, self.orders, self.nonces = defaultdict(Decimal), [], {}, set()
        self.travelling, self.delay, self.fault = [], 8_000, lambda kind: None
        self.lag = 0, 0                         # How long the two parts of a trade are missing from the list of fills
        self.slip = Decimal(0)                  # How far prices move against an order while it is on its way

    def post(self, url, body):
        if self.network == "test" and url == testnet.REAL_INFO:
            assert body["type"] == "userRole", "the real exchange may only be asked about a key"
            return self.roles["real"].get(body["user"], {"role": "missing"})
        assert url in {f"{self.url}/info", f"{self.url}/exchange"}
        self.deliver()
        if url.endswith("/info"):
            if self.fault(body["type"]):
                raise RuntimeError("venue HTTP 502")
            return json.loads(json.dumps(self.info(**body)))
        fault = self.fault("order")
        if fault == "never arrives":
            raise requests.ConnectionError("no route")
        if fault == "refused":
            return {"status": "err", "response": f"User or API Wallet {AGENT} does not exist."}
        if fault == "arrives late":
            self.travelling.append((self.clock.ms + self.delay, body))
            raise requests.Timeout("no reply")
        reply = self.exchange(body)
        if fault == "reply lost":
            raise requests.Timeout("no reply")
        if fault == "arrives twice":       # Something on the way repeated the request, and this is the second answer
            return {"status": "err", "response": f"Invalid nonce: duplicate nonce {body['nonce']}"}
        return reply

    def deliver(self):
        due = [(t, b) for t, b in self.travelling if t <= self.clock.ms]
        self.travelling = [(t, b) for t, b in self.travelling if t > self.clock.ms]
        for arrived, body in due:
            self.exchange(body, arrived)

    def info(self, type, user=None, oid=None, coin=None, startTime=0):
        if type == "userRole":
            return self.roles[self.network].get(user, {"role": "missing"})
        if type == "allMids":
            return {c: str(p) for c, p in self.price.items()}
        if type in ("meta", "metaAndAssetCtxs"):
            universe = [{"name": c, "szDecimals": self.decimals[c], **({"isDelisted": True} if c in self.delisted else {}),
                         **({"onlyIsolated": True} if c == "ISO" else {})} for c in self.names]
            contexts = [{"funding": "0.0000125", "oraclePx": str(self.price[c]), "dayNtlVlm": str(100 - i)}
                        for i, c in enumerate(self.names)]
            return {"universe": universe} if type == "meta" else [{"universe": universe}, contexts]
        if type == "l2Book":
            bid, ask = self.quotes(coin)
            size = str(self.depth / ask)
            return {"coin": coin, "levels": [[{"px": str(bid), "sz": size}], [{"px": str(ask), "sz": size}]]}
        assert user == OWNER, "account questions need the account's address, not the API wallet's"
        if type == "orderStatus":
            return {"status": "order", "order": self.orders[oid]} if oid in self.orders else {"status": "unknownOid"}
        if type == "userFillsByTime":
            shown = [f for f in self.fills if f["time"] >= startTime and f["listed"] <= self.clock.ms]
            return shown + shown[-1:]                      # The same fill can be listed twice
        if type == "userAbstraction":
            return self.mode
        if type == "spotClearinghouseState":
            return {"balances": [{"coin": "HYPE", "total": "7"}, {"coin": "USDC", "total": self.spot, "hold": "0"}]}
        if type == "activeAssetData":
            return {"coin": coin, "leverage": {"type": "isolated" if coin in self.isolated else "cross", "value": 5}}
        if type == "extraAgents":
            return [{"name": "old", "address": "0x" + "c" * 40, "validUntil": 1}] + (
                [{"name": "bot", "address": AGENT.upper().replace("0X", "0x"), "validUntil": self.ends}] if self.ends else [])
        assert type == "clearinghouseState"
        return {"assetPositions": [{"position": {"coin": c, "szi": str(q)}} for c, q in self.position.items() if q],
                "marginSummary": {"accountValue": self.perps}, "time": self.clock.ms}

    def quotes(self, coin):
        return self.price[coin] * Decimal("0.999"), self.price[coin] * Decimal("1.001")

    def exchange(self, body, arrived=None):
        now = arrived or self.clock.ms
        action, nonce, expires = body["action"], body["nonce"], body["expiresAfter"]
        agent = {"source": self.source, "connectionId": testnet.SandboxSigner._action_hash(action, None, nonce, expires)}
        domain = {"chainId": 1337, "name": "Exchange", "verifyingContract": "0x" + "0" * 40, "version": "1"}
        types = {"Agent": [{"name": "source", "type": "string"}, {"name": "connectionId", "type": "bytes32"}]}
        signed = encode_typed_data(domain, types, agent)
        signer = Account.recover_message(signed, vrs=tuple(int(str(body["signature"][k]), 0) for k in "vrs")).lower()
        if self.roles[self.network].get(signer, {}).get("role") != "agent":
            return {"status": "err", "response": f"User or API Wallet {signer} does not exist."}
        assert nonce not in self.nonces and abs(nonce - now) < 86_400_000
        self.nonces.add(nonce)
        if expires < now:
            return {"status": "err", "response": "Action expired"}
        (order,) = action["orders"]
        assert order["c"] not in self.orders, "the same order was sent twice"
        return {"status": "ok", "response": {"type": "order", "data": {"statuses": [self.match(order)]}}}

    def match(self, order):
        coin, limit, size = self.names[order["a"]], Decimal(order["p"]), Decimal(order["s"])
        if coin in self.delisted:
            return {"error": "Trading is halted."}
        digits = len(limit.as_tuple().digits) if limit % 1 else 0
        assert size % Decimal(1).scaleb(-self.decimals[coin]) == 0 and size > 0
        assert digits <= 5 and -limit.as_tuple().exponent <= 6 - self.decimals[coin], f"price {limit} is off the grid"
        assert order["t"] == {"limit": {"tif": "Ioc"}} and order["r"] is not order["b"]
        if order["b"] and limit * size < 10:
            return {"error": "Order must have minimum value of $10."}
        if order["r"] and self.position[coin] <= 0:
            return {"error": "Reduce only order would increase position."}
        if order["r"] and size < self.position[coin] and limit * size < 10:
            return {"error": "Order must have minimum value of $10."}      # Only a whole position may be smaller
        price = self.quotes(coin)[1 if order["b"] else 0]
        price *= 1 + self.slip if order["b"] else 1 - self.slip
        far = limit < price if order["b"] else limit > price
        room = 0 if far else (self.depth / price).quantize(Decimal(1).scaleb(-self.decimals[coin]), rounding="ROUND_DOWN")
        traded = min(size, room, self.position[coin]) if order["r"] else min(size, room)
        # Asked to sell more than is held, the real exchange sells what there is and calls the order filled.
        rest = Decimal(0) if order["r"] and traded == self.position[coin] else size - traded
        oid = 1000 + len(self.orders)
        record = {"oid": oid, "cloid": order["c"], "coin": coin, "origSz": str(size), "sz": str(rest)}
        self.orders[order["c"]] = {"order": record, "status": "filled" if not rest else "canceled" if traded else "iocCancelRejected"}
        if not traded:
            return {"error": "Order could not immediately match against any resting orders."}
        first = (traded / 3).quantize(Decimal(1).scaleb(-self.decimals[coin]), rounding="ROUND_DOWN")
        for n, part in enumerate(p for p in (first, traded - first) if p):       # Two sellers, or two buyers
            self.fills.append({"tid": 10 * oid + n, "oid": oid, "coin": coin, "side": "B" if order["b"] else "A", "sz": str(part),
                               "px": str(price), "fee": str(part * price * Decimal("0.00045")), "time": self.clock.ms,
                               "startPosition": str(self.position[coin]), "listed": self.clock.ms + self.lag[n]})
            self.position[coin] += part if order["b"] else -part
        return {"filled": {"totalSz": str(size - rest), "avgPx": str(price), "oid": oid}}

    def by_hand(self, coin, size, price, buy=False):
        self.position[coin] += Decimal(size) if buy else -Decimal(size)
        self.fills.append({"tid": -len(self.fills), "oid": 5, "coin": coin, "side": "B" if buy else "A", "sz": size, "px": price,
                           "fee": "0.01", "time": self.clock.ms, "listed": self.clock.ms + self.lag[1]})

    def bought(self):
        """How many orders bought each coin."""
        return Counter(coin for coin, _ in {(f["coin"], f["oid"]) for f in self.fills if f["side"] == "B"})


@pytest.fixture(autouse=True)
def quick_disk(monkeypatch):
    """Do not wait for the disk after each of the thousands of made-up minutes."""
    connect = CrashBuyer._connect

    def quick(self):
        db = connect(self)
        db.execute("PRAGMA synchronous = OFF")
        return db
    monkeypatch.setattr(CrashBuyer, "_connect", quick)


@pytest.fixture
def clock():
    return Clock()


@pytest.fixture
def exchange(monkeypatch, clock):
    exchange = Exchange(clock)
    monkeypatch.setattr(hyperliquid_account, "post", exchange.post)
    return exchange


@pytest.fixture
def venue(exchange):
    return testnet.Testnet(OWNER, KEY)


class RealMarket:
    """The real market's calm hours, and its crash once ``fallen`` is set."""
    fallen = False

    def get_all_mids(self):
        return {c: (90.0 if c == "BTC" else 70.0) if self.fallen else 100.0 for c in ("BTC", "ETH", "SOL", "GONE", "ISO", "NEW")}

    def get_asset_contexts(self):
        return {c: {"day_volume": 1.0} for c in self.get_all_mids()}

    def get_candles(self, coin, interval, start_time, end_time=None):
        step = 3_600_000 if interval == "1h" else MINUTE
        return [{"t": t, "c": 100.0 + (t // step % 2 if interval == "1h" else 0), "v": 1.0}
                for t in range(start_time - start_time % step, end_time or start_time + 3_600_000, step)]


@pytest.fixture
def running(venue, tmp_path, clock):
    """A buyer that knows the market, and a function that lets minutes pass in both clocks."""
    market = RealMarket()

    def start():
        return OrderBuyer(tmp_path / "account.sqlite3", venue, rule=Rule(), feed=market)

    def minutes(buyer, count):
        for _ in range(count):
            for second in range(16 if count < 5 else 1):     # The other seconds only load history
                buyer.tick(clock.ms + clock.error + second)
            clock.ms += MINUTE
    buyer = start()
    clock.ms -= clock.ms % 86_400_000 - 43_200_000   # Noon, so that no day changes
    minutes(buyer, 2)
    return buyer, market, minutes, start


def books(buyer):
    return {t["coin"]: t["quantity"] for t in status(buyer.path)["trades"] if not t["closed_ms"]}


def held(exchange):
    return {c: float(q) for c, q in exchange.position.items() if q}


# --- the whole chain ----------------------------------------------------------------------

def test_the_drill_passes_on_a_healthy_exchange(venue, exchange, clock, tmp_path, capsys):
    assert drill(venue, tmp_path / "drill.sqlite3", 4, clock.wait) is True
    printed = capsys.readouterr().out
    assert "DRILL PASSED: 8 orders, 0 traded nothing" in printed and "FAIL" not in printed
    assert exchange.bought() == {"BTC": 1, "ETH": 1, "kPEPE": 1, "SOL": 1} and held(exchange) == {}


def test_a_drill_that_cannot_sell_says_what_is_left(venue, exchange, clock, tmp_path):
    said = []

    def say(line):
        said.append(line)
        if "bought" in line:
            exchange.slip = Decimal("0.1")          # From now on prices run away from every order
    assert drill(venue, tmp_path / "drill.sqlite3", 2, clock.wait, say) is False
    assert "Still held on the test network: {'BTC': 0.0005, 'ETH': 0.0156}" in said[-2] and "DRILL FAILED" in said[-1]
    with pytest.raises(ValueError, match="already holds something"):
        drill(venue, tmp_path / "another.sqlite3", 2, clock.wait)


@pytest.mark.parametrize("seed", range(30))
def test_the_books_match_whatever_goes_wrong(venue, exchange, clock, tmp_path, seed):
    luck, said = random.Random(seed), []
    exchange.depth = Decimal(luck.choice([14, 30, 1e9]))

    def fault(kind):
        if kind != "order":
            return luck.random() < 0.1
        return luck.choice([None, None, None, "never arrives", "arrives late", "reply lost", "arrives twice"])
    exchange.fault = fault
    exchange.lag = luck.choice([(0, 0), (0, 40_000), (40_000, 40_000)])
    exchange.delay = luck.choice([3_000, 9_900, 10_100, 30_000])
    if drill(venue, tmp_path / "drill.sqlite3", 4, clock.wait, said.append):
        assert held(exchange) == {}
    exchange.fault = lambda kind: None
    buyer = OrderBuyer(tmp_path / "drill.sqlite3", venue, feed=RealMarket())
    for _ in range(5):       # A few quiet minutes later everything is known
        clock.wait(60)
        buyer.tick(status(buyer.path)["seen_ms"] + MINUTE)
    assert max(exchange.bought().values(), default=0) <= 1, "a coin was bought twice"
    assert books(buyer) == held(exchange)
    assert not status(buyer.path)["orders"].get("sent")
    assert not [line for line in said if "FAIL  " in line and "bought" not in line]   # It may miss coins, no more


# --- one failure at a time ----------------------------------------------------------------

def test_a_crash_buys_on_the_test_network_what_it_can(running, exchange):
    buyer, market, minutes, _ = running
    market.fallen = True
    minutes(buyer, 1)
    assert held(exchange) == books(buyer) == {"BTC": 0.0005, "ETH": 0.0156, "SOL": 0.4}   # GONE, ISO and NEW cannot be traded
    first = status(buyer.path)["trades"][0]
    assert first["entry"] == pytest.approx(49500 * 1.001) and first["fees"] == pytest.approx(0.0005 * first["entry"] * 0.00045)
    minutes(buyer, 24 * 60)
    done = status(buyer.path)
    assert held(exchange) == {} and done["closed"] == 3 and done["orders"] == {"done": 6}


@pytest.mark.parametrize("fault", ["reply lost", "arrives twice"])
def test_a_lost_reply_is_looked_up_not_repeated(running, exchange, fault):
    buyer, market, minutes, _ = running
    market.fallen, exchange.fault = True, lambda kind: fault if kind == "order" else None
    minutes(buyer, 1)
    assert books(buyer) == {} and len(held(exchange)) == 3
    minutes(buyer, 1)
    assert books(buyer) == held(exchange) and exchange.bought() == {"BTC": 1, "ETH": 1, "SOL": 1}


def test_an_order_that_never_arrived_is_given_up_only_when_it_no_longer_can(running, exchange, clock):
    buyer, market, minutes, _ = running
    market.fallen, exchange.fault = True, lambda kind: "never arrives" if kind == "order" else None
    buyer.tick(clock.ms)
    exchange.fault = lambda kind: None
    clock.ms += 60_000
    buyer.tick(clock.ms)
    assert status(buyer.path)["orders"] == {"sent": 3} and not exchange.fills       # 60 seconds: not sure yet
    clock.ms += 60_000
    buyer.tick(clock.ms)
    assert status(buyer.path)["orders"] == {"refused": 3, "done": 3}                # Then given up, and bought afresh
    assert books(buyer) == held(exchange) and max(exchange.bought().values()) == 1


def test_an_order_that_arrives_late_is_found(running, exchange):
    buyer, market, minutes, _ = running
    market.fallen, exchange.fault = True, lambda kind: "arrives late" if kind == "order" else None
    minutes(buyer, 1)
    exchange.fault = lambda kind: None
    minutes(buyer, 1)
    assert books(buyer) == held(exchange) and exchange.bought() == {"BTC": 1, "ETH": 1, "SOL": 1}


@pytest.mark.parametrize("error", [-7_200_000, 7_200_000])
def test_a_wrong_clock_on_this_computer_does_no_harm(running, exchange, clock, error):
    buyer, market, minutes, start = running
    clock.error, buyer = error, start()
    with sqlite3.connect(buyer.path) as db:
        db.execute("UPDATE account SET seen_ms = 0, funded_hour = 0")
    minutes(buyer, 2)
    market.fallen, exchange.fault = True, lambda kind: "reply lost" if kind == "order" else None
    minutes(buyer, 2)
    market.fallen = False
    assert books(buyer) == held(exchange) and exchange.bought() == {"BTC": 1, "ETH": 1, "SOL": 1}
    exchange.by_hand("ETH", "0.0156", "1600")
    minutes(buyer, 60)
    assert books(buyer) == held(exchange) == {"BTC": 0.0005, "SOL": 0.4}
    minutes(buyer, 24 * 60)
    assert books(buyer) == held(exchange) == {} and status(buyer.path)["orders"] == {"done": 5}


@pytest.mark.parametrize("lag", [(0, 200_000), (200_000, 200_000)])
def test_fills_that_are_listed_late_are_waited_for(running, exchange, lag):
    """At first the list has only a part of what an order traded, or nothing."""
    buyer, market, minutes, _ = running
    exchange.by_hand("SOL", "0.13", "61", buy=True)         # As much as the first part of its own buy
    market.fallen, exchange.lag = True, lag
    minutes(buyer, 4)
    assert books(buyer) == {} and len(held(exchange)) == 3
    minutes(buyer, 1)
    assert books(buyer) == {"BTC": 0.0005, "ETH": 0.0156, "SOL": 0.4} == {**held(exchange), "SOL": 0.4}
    market.fallen = False
    minutes(buyer, 24 * 60 - 1)
    assert len(books(buyer)) == 3 and held(exchange) == {"SOL": 0.13}
    minutes(buyer, 4)
    done = status(buyer.path)
    assert books(buyer) == {} and done["closed"] == 3 and done["orders"] == {"done": 6}


def test_a_sale_with_an_unknown_fate_is_not_repeated(running, exchange):
    buyer, market, minutes, _ = running
    market.fallen = True
    minutes(buyer, 1)
    market.fallen = False
    minutes(buyer, 24 * 60 - 1)
    exchange.depth = Decimal(15)                            # Sells only a part, so a second order would sell more
    exchange.fault = lambda kind: {"order": "reply lost", "orderStatus": True}.get(kind)
    minutes(buyer, 4)
    assert len(exchange.orders) == 6 and status(buyer.path)["orders"] == {"done": 3, "sent": 3}
    exchange.fault = lambda kind: None
    minutes(buyer, 4)
    assert held(exchange) == {} == books(buyer) and status(buyer.path)["orders"] == {"done": 9}


@pytest.mark.parametrize("slip, trades", [("0.008", True), ("0.02", False)])
def test_buys_follow_the_price_a_little_but_not_far(running, exchange, slip, trades):
    buyer, market, minutes, _ = running
    market.fallen, exchange.slip = True, Decimal(slip)
    minutes(buyer, 1)
    assert books(buyer) == held(exchange) and bool(held(exchange)) is trades


@pytest.mark.parametrize("slip, trades", [("0.025", True), ("0.04", False)])
def test_sales_follow_the_price_a_little_but_not_far(running, exchange, slip, trades):
    buyer, market, minutes, _ = running
    market.fallen = True
    minutes(buyer, 1)
    market.fallen = False
    minutes(buyer, 24 * 60 - 1)
    exchange.slip = Decimal(slip)
    minutes(buyer, 3)
    assert books(buyer) == held(exchange) and bool(held(exchange)) is not trades


def test_without_prices_the_account_keeps_its_last_value(running, exchange, clock):
    buyer, market, minutes, start = running
    market.fallen = True
    minutes(buyer, 1)
    market.fallen = False
    exchange.price["BTC"] /= 2
    minutes(buyer, 1)
    value = status(buyer.path)["value"]
    assert value < 990
    exchange.fault = lambda kind: kind == "allMids"
    minutes(buyer, 1)
    assert status(buyer.path)["value"] == value
    again = start()                                         # It has never seen a price
    minutes(again, 60)
    with sqlite3.connect(buyer.path) as db:
        assert not db.execute("SELECT * FROM equity WHERE hour = ?", (clock.ms // 3_600_000,)).fetchall()
    exchange.fault = lambda kind: None
    minutes(again, 1)
    with sqlite3.connect(buyer.path) as db:
        assert db.execute("SELECT value FROM equity ORDER BY hour DESC").fetchone()[0] == pytest.approx(value, abs=0.01)


@pytest.mark.parametrize("moment", ["_bought", "_sold"])
def test_dying_between_the_exchange_and_the_books(running, exchange, monkeypatch, moment):
    buyer, market, minutes, start = running
    if moment == "_sold":
        market.fallen = True
        minutes(buyer, 1)
        market.fallen = False
        minutes(buyer, 24 * 60 - 1)

    def die(*args):
        raise SystemExit("power cut")
    monkeypatch.setattr(OrderBuyer, moment, die)
    market.fallen = moment == "_bought"
    with pytest.raises(SystemExit):
        minutes(buyer, 2)
    monkeypatch.undo()
    monkeypatch.setattr(hyperliquid_account, "post", exchange.post)
    exchange.clock.ms += MINUTE
    again = start()
    again.tick(exchange.clock.ms)
    assert books(again) == held(exchange) and max(exchange.bought().values()) == 1
    assert not status(again.path)["orders"].get("sent")


def test_a_thin_market_is_sold_in_parts(running, exchange):
    buyer, market, minutes, _ = running
    market.fallen = True
    minutes(buyer, 1)
    exchange.depth = Decimal(9)          # Less than one position is wanted at a time
    minutes(buyer, 24 * 60 + 5)
    done = status(buyer.path)
    assert held(exchange) == {} == books(buyer) and done["closed"] > 3
    cash = sum((1 if f["side"] == "A" else -1) * float(f["sz"]) * float(f["px"]) - float(f["fee"]) for f in exchange.fills)
    assert sum(t["net"] + t["funding"] for t in done["trades"]) == pytest.approx(cash)


def test_what_the_exchange_no_longer_holds_is_closed_in_the_books(running, exchange, caplog):
    buyer, market, minutes, _ = running
    market.fallen = True
    minutes(buyer, 1)
    market.fallen = False
    exchange.by_hand("ETH", "0.0156", "1600")
    exchange.by_hand("SOL", "0.1", "60")
    exchange.position["kPEPE"] = Decimal(500)                    # Bought by hand
    minutes(buyer, 60)
    assert books(buyer) == {"BTC": 0.0005, "SOL": 0.3}
    exchange.by_hand("SOL", "0.2", "50")
    minutes(buyer, 60)
    sold = [(t["coin"], t["quantity"], t["exit"]) for t in status(buyer.path)["trades"] if t["closed_ms"]]
    assert sorted(sold) == [("ETH", 0.0156, 1600), ("SOL", 0.1, 60), ("SOL", 0.2, 50)]
    assert "has 500 kPEPE that is not the bot's" in caplog.text
    minutes(buyer, 24 * 60)
    assert held(exchange) == {"kPEPE": 500.0}


@pytest.mark.parametrize("late", ["neither", "by hand", "its own"])
@pytest.mark.parametrize("size, own", [("0.3", {61.085853: 0.1}), ("0.4", {})])
def test_a_sale_by_hand_just_before_its_own(running, exchange, late, size, own):
    """The exchange then refuses, or sells less than asked but says it was all of it."""
    buyer, market, minutes, _ = running
    market.fallen = True
    minutes(buyer, 1)
    market.fallen = False
    minutes(buyer, 24 * 60 - 1)
    exchange.lag = 0, 50_000 * (late == "by hand")
    exchange.by_hand("SOL", size, "60")
    exchange.lag = 0, 50_000 * (late == "its own")
    minutes(buyer, 4)
    assert held(exchange) == {} == books(buyer)
    assert {t["exit"]: t["quantity"] for t in status(buyer.path)["trades"] if t["coin"] == "SOL"} == {60: float(size), **own}


@pytest.mark.parametrize("noticed", [True, False])
def test_a_coin_that_is_taken_off_the_market_does_not_hold_up_the_others(running, exchange, venue, noticed):
    buyer, market, minutes, _ = running
    market.fallen = True
    minutes(buyer, 1)
    market.fallen = False
    minutes(buyer, 24 * 60 - 1)
    exchange.delisted.add("BTC")
    if noticed:
        venue._markets = (0.0, {})          # The list of markets is an hour old at most
    minutes(buyer, 3)
    assert held(exchange) == {"BTC": 0.0005} == books(buyer)
    exchange.position["BTC"] = Decimal(0)                   # A wrong answer: the refusals say nothing about that
    minutes(buyer, 3)
    assert books(buyer) == {"BTC": 0.0005}


def test_a_short_made_by_hand_is_left_alone(running, exchange, caplog):
    buyer, market, minutes, _ = running
    market.fallen = True
    minutes(buyer, 1)
    market.fallen = False
    exchange.by_hand("SOL", "1.4", "60")
    minutes(buyer, 60)
    assert books(buyer) == {"BTC": 0.0005, "ETH": 0.0156} and exchange.position["SOL"] == -1
    assert "has -1 SOL that is not the bot's" in caplog.text
    sold, = (t for t in status(buyer.path)["trades"] if t["closed_ms"])
    assert sold["fees"] == pytest.approx(0.4 * 61.147 * 1.001 * 0.00045 + 0.01 * 0.4 / 1.4)


def test_only_sales_of_its_own_coins_count(running, exchange):
    """The owner trades the same coin by hand, before and after the bot buys it."""
    buyer, market, minutes, _ = running
    exchange.by_hand("SOL", "0.4", "90", buy=True)
    exchange.by_hand("SOL", "0.4", "80")
    minutes(buyer, 2)
    market.fallen = True
    minutes(buyer, 1)
    market.fallen = False
    exchange.by_hand("SOL", "0.1", "70", buy=True)
    exchange.by_hand("SOL", "0.3", "60")
    minutes(buyer, 60)
    assert books(buyer)["SOL"] == 0.2 == float(exchange.position["SOL"])
    assert [t["exit"] for t in status(buyer.path)["trades"] if t["closed_ms"]] == [60]


def test_a_test_network_that_starts_afresh_does_not_leave_ghosts(running, exchange, caplog):
    """Its positions and past trades are gone, so no sale explains it."""
    buyer, market, minutes, _ = running
    market.fallen = True
    minutes(buyer, 1)
    market.fallen = False
    exchange.position.clear()
    exchange.fills.clear()
    with sqlite3.connect(buyer.path) as db:
        db.execute("UPDATE trades SET due_ms = due_ms - 7200000 WHERE coin = 'BTC'")
    minutes(buyer, 60)
    assert len(books(buyer)) == 3 and "no sale explains it" in caplog.text
    minutes(buyer, 21 * 60 + 30)
    assert books(buyer) == {"ETH": 0.0156, "SOL": 0.4}      # The refusal to sell Bitcoin says nothing about the others
    minutes(buyer, 2 * 60)
    assert books(buyer) == {} and status(buyer.path)["closed"] == 3


def test_one_wrong_answer_does_not_make_it_forget_a_position(running, exchange, caplog):
    buyer, market, minutes, _ = running
    market.fallen = True
    minutes(buyer, 1)
    market.fallen = False
    before, exchange.position = exchange.position, defaultdict(Decimal)     # "You hold nothing"
    minutes(buyer, 60)
    assert books(buyer) == {"BTC": 0.0005, "ETH": 0.0156, "SOL": 0.4} and "no sale explains it" in caplog.text
    exchange.position = before
    minutes(buyer, 24 * 60)
    assert held(exchange) == {} == books(buyer)


def test_close_sells_everything_for_good(running, exchange, capsys):
    buyer, market, minutes, _ = running
    market.fallen = True
    minutes(buyer, 1)
    assert command.main(["status", "--test-orders", "--file", str(buyer.path)]) == 0
    assert "Test-network account" in (printed := capsys.readouterr().out) and "Orders: 3 traded" in printed
    assert command.main(["close", "--test-orders", "--file", str(buyer.path)]) == 0
    assert "sells everything" in capsys.readouterr().out
    exchange.fault = lambda kind: "refused" if kind == "order" else None
    minutes(buyer, 1)
    command.main(["status", "--test-orders", "--file", str(buyer.path)])
    assert "The last one that traded nothing: SOL" in (printed := capsys.readouterr().out) and "does not exist" in printed
    exchange.fault = lambda kind: None
    minutes(buyer, 3)
    assert held(exchange) == {} and exchange.bought() == {"BTC": 1, "ETH": 1, "SOL": 1}


# --- keys ---------------------------------------------------------------------------------

def test_only_a_key_that_cannot_touch_real_money_is_accepted(venue, exchange, monkeypatch, tmp_path):
    venue.check_key()
    exchange.roles["real"][AGENT] = {"role": "agent", "data": {"user": OWNER}}
    with pytest.raises(ValueError, match="real exchange knows this key"):
        venue.check_key()
    with pytest.raises(ValueError, match="does not know"):
        testnet.Testnet("0x" + "b" * 40, KEY).check_key()
    with pytest.raises(ValueError, match="takes the address of your account here"):
        testnet.Testnet(AGENT, KEY).check_key()
    exchange.roles["test"][AGENT] = {"role": "user"}
    with pytest.raises(ValueError, match="key of the account itself"):
        testnet.Testnet(AGENT, KEY).check_key()


def test_setup_keeps_the_key_private(exchange, monkeypatch, tmp_path, capsys):
    path = tmp_path / "key.json"
    monkeypatch.setattr("builtins.input", lambda prompt: OWNER)
    monkeypatch.setattr(command.getpass, "getpass", lambda prompt: KEY)
    assert command.main(["test-setup", "--key", str(path)]) == 0
    assert path.stat().st_mode & 0o777 == 0o600 and hyperliquid_account.load_key(path) == (OWNER, KEY)
    assert KEY[2:] not in capsys.readouterr().out
    path.chmod(0o644)
    with pytest.raises(SystemExit, match="can be read by other users"):
        command.main(["run", "--test-orders", "--key", str(path)])
    assert command.main(["test-setup", "--key", str(path)]) == 0 and path.stat().st_mode & 0o777 == 0o600
    monkeypatch.setattr(command.getpass, "getpass", lambda prompt: KEY[:-2] + "zz")
    with pytest.raises(SystemExit) as told:
        command.main(["test-setup", "--key", str(path)])
    assert "cannot be used" in str(told.value) and KEY[2:20] not in str(told.value) + capsys.readouterr().out
    assert hyperliquid_account.load_key(path) == (OWNER, KEY)           # The good one is kept
    with pytest.raises(SystemExit, match="test-setup"):
        command.main(["run", "--test-orders", "--key", str(tmp_path / "none.json")])


def test_orders_are_worthless_on_the_real_exchange(venue):
    assert venue.url == "https://api.hyperliquid-testnet.xyz" and type(venue.signer) is testnet.SandboxSigner
    assert testnet.SandboxSigner.SOURCE == "b" and testnet.SandboxSigner.DOMAIN["chainId"] == 1337
    code = "".join((Path(testnet.__file__).parent / name).read_text() for name in ("testnet.py", "crash_orders.py", "hyperliquid_account.py"))
    assert code.count("https://api.hyperliquid.xyz") == 1 and "api.hyperliquid.xyz/exchange" not in code


def test_paper_needs_no_signing_packages():
    code = "import sys; import scripts.crash_buyer; print(any(m.split('.')[0] in ('eth_account', 'msgpack') for m in sys.modules))"
    ran = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=Path(command.__file__).parent.parent)
    assert ran.stdout.strip() == "False", ran.stderr


def test_every_kind_of_money_has_files_of_its_own(monkeypatch):
    monkeypatch.setattr(command.config, "DB_PATH", "/data/bot.db")
    kinds = [argparse.Namespace(file=None, key=None, kind=kind) for kind in ("paper", "test", "real")]
    assert [command.account_file(k).name for k in kinds] == ["bot.crash_buyer.sqlite3", "bot.crash_test.sqlite3", "bot.crash_real.sqlite3"]
    assert [command.key_file(k).name for k in kinds[1:]] == ["testnet_key.json", "real_key.json"]
    assert command.account_file(kinds[0]) == path_for() and {command.account_file(k).parent for k in kinds} == {Path("/data")}


def silent(exchange):
    exchange.fault = lambda kind: "silent"


def key_ran_out(exchange):
    exchange.roles["test"] = {}


def key_question_lost(exchange):
    exchange.fault = lambda kind: kind == "userRole"


@pytest.mark.parametrize("trouble, words", [
    (silent, "the test network does not answer"),
    (key_ran_out, "the key of its API wallet no longer works"),
    (key_question_lost, None),
])
def test_the_alarm_tells_when_the_test_network_or_the_key_fails(running, exchange, monkeypatch, trouble, words):
    buyer, _, minutes, _ = running
    signals, asked, answer = [], Counter(), exchange.post

    def signal(url, data, timeout):
        signals.append((url.rsplit("/", 1)[1], " ".join(data.decode().split())))
        return SimpleNamespace(status_code=200, text="OK")

    def post(url, body):
        asked[body.get("type")] += 1
        return answer(url, body)
    monkeypatch.setattr(email_alarm.requests, "post", signal)
    monkeypatch.setattr(hyperliquid_account, "post", post)
    buyer.alarm.file.write_text("https://hc-ping.com/an-address")

    minutes(buyer, 170)
    assert asked["userRole"] == 2 * 3                # Once an hour on each network, not every minute
    healthy = exchange.fault, exchange.roles["test"]
    trouble(exchange)
    minutes(buyer, 20)                               # Not long enough for an email, though the key is looked at just then
    exchange.fault, exchange.roles["test"] = healthy
    minutes(buyer, 120)
    assert "fail" not in {event for event, _ in signals} and "all is well" in signals[-1][1]

    trouble(exchange)
    minutes(buyer, 120)
    said = {text.split(": ")[1] for event, text in signals if event == "fail"}
    assert said == ({f"{words}. What to do about an alarm"} if words else set())


def test_an_older_paper_account_still_opens(tmp_path, exchange):
    buyer = CrashBuyer(tmp_path / "paper.sqlite3", feed=RealMarket())
    with sqlite3.connect(buyer.path) as db:
        assert not db.execute("SELECT 1 FROM sqlite_master WHERE name = 'orders'").fetchone()
    assert status(buyer.path)["orders"] is None
