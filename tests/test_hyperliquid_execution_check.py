from decimal import Decimal
from types import SimpleNamespace

import pytest
import requests

from scripts import check_hyperliquid_execution as drill
from src.trading.order_journal import OrderJournal

OWNER = "0x" + "1" * 40
AGENT = "0x" + "2" * 40


class Exchange:
    network = "testnet"
    user = OWNER
    assets = {"BTC": (0, 5)}

    def __init__(self, *, partial=False):
        self.orders = []
        self.fills = []
        self.inventory = Decimal(0)
        self.partial = partial

    def agents(self):
        return {AGENT}

    def positions(self):
        return ({"BTC": self.inventory} if self.inventory else {}), Decimal("100")

    def book(self, coin):
        return Decimal("50000"), Decimal("50001")

    def account(self, kind, **kwargs):
        if kind == "userRole":
            return {"role": "user"}
        if kind == "orderStatus":
            for record in self.orders:
                if record["order"]["cloid"] == kwargs["oid"]:
                    return {"status": "order", "order": record}
            return {"status": "unknownOid"}
        if kind == "userFills":
            return self.fills + self.fills
        assert kind == "openOrders"
        return []

    def send(self, url, payload):
        assert url == "https://api.hyperliquid-testnet.xyz/exchange"
        assert payload["expiresAfter"] > payload["nonce"]
        order, = payload["action"]["orders"]
        assert order["t"]["limit"]["tif"] == "Ioc"
        side = "B" if order["b"] else "A"
        assert order["r"] == (side == "A")
        qty = Decimal(order["s"])
        if side == "B":
            assert 10 <= qty * Decimal(order["p"]) <= 15
        else:
            assert qty == self.inventory
        oid = len(self.orders) + 1
        filled = Decimal(".0001") if self.partial and side == "B" else qty
        self.inventory += filled if side == "B" else -filled
        self.fills.append(dict(oid=oid, tid=oid, side=side, coin="BTC", sz=str(filled), px=order["p"]))
        self.orders.append({"order": dict(oid=oid, cloid=order["c"], coin="BTC", side=side,
                                          origSz=str(qty), sz=str(qty - filled)),
                            "status": "filled" if qty == filled else "canceled"})
        raise requests.Timeout("reply lost after exchange fill")


def fake_agent():
    agent = drill.SandboxSigner.__new__(drill.SandboxSigner)
    agent.address = AGENT
    agent.sign_action = lambda *args, **kwargs: {}
    return agent


@pytest.mark.parametrize("partial", [True, False])
def test_reconciliation_and_restart(monkeypatch, tmp_path, partial):
    venue = Exchange(partial=partial)
    path = tmp_path / "test.db"
    monkeypatch.setattr(drill, "post", venue.send)
    result = drill.drill(venue, path, "BTC", fake_agent())
    assert result["flat"] and result["round_trip"] and result["matched"]
    assert len(venue.orders) == 2 and not OrderJournal(path, OWNER).inventory()
    with pytest.raises(FileExistsError):
        drill.drill(venue, path, "BTC", fake_agent())
    assert len(venue.orders) == 2


def test_unresolved_never_retried(monkeypatch, tmp_path):
    venue = Exchange()
    path = tmp_path / "test.db"
    sent = []
    monkeypatch.setattr(drill, "post", lambda url, payload: sent.append(url))
    monkeypatch.setattr(drill, "sleep", lambda s: None)
    with pytest.raises(RuntimeError, match="unresolved"):
        drill.drill(venue, path, "BTC", fake_agent())
    assert len(sent) == len(OrderJournal(path, OWNER).unresolved()) == 1
    with pytest.raises(FileExistsError):
        drill.drill(venue, path, "BTC", fake_agent())
    assert len(sent) == 1


@pytest.mark.parametrize("bad", ["network", "owner", "position", "unapproved", "balance", "spread"])
def test_refuses_invalid_drill(monkeypatch, tmp_path, bad):
    venue = Exchange()
    agent = fake_agent()
    monkeypatch.setattr(drill, "post", lambda *args: pytest.fail("unapproved dispatch"))
    if bad == "network":
        venue.network = "mainnet"
    elif bad == "owner":
        agent.address = OWNER
    elif bad == "position":
        venue.inventory = Decimal(".1")
    elif bad == "unapproved":
        venue.agents = lambda: set()
    elif bad == "balance":
        venue.positions = lambda: ({}, 0)
    else:
        venue.book = lambda coin: (Decimal(100), Decimal(101))
    with pytest.raises(ValueError):
        drill.drill(venue, tmp_path / "test.db", "BTC", agent)


def test_testnet_domain_and_stale_quotes(monkeypatch):
    assert drill.SandboxSigner.DOMAIN["chainId"] == 1337
    assert drill.SandboxSigner.SOURCE == "b"
    sample = SimpleNamespace(info=lambda *a, **kw: {"coin": "BTC", "time": drill.now() - 10001})
    with pytest.raises(ValueError, match="stale"):
        drill.Venue.book(sample, "BTC")
    monkeypatch.setattr(drill, "post", lambda *args: pytest.fail("mainnet dispatch"))
    with pytest.raises(ValueError):
        drill.submit(SimpleNamespace(network="mainnet"), None, fake_agent(), "BTC")
