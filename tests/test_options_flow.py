"""Large option trades on Deribit: which of them count as a bet, and which way they lean together."""
from types import SimpleNamespace

import pytest
import requests

from src.core.data_source_registry import DataSourceRegistry
from src.data import options_flow
from src.data.options_flow import OptionsFlowScanner, bet_of, flow_confidence

NOW = 1_798_416_000_000
HOUR = 3_600_000
CALL, PUT = "BTC-29JAN27-60000-C", "BTC-29JAN27-40000-P"


def trade(number, hours_ago, dollars=20_000.0, contract=CALL, direction="buy", amount=10.0):
    return {"trade_id": str(number), "timestamp": NOW - int(hours_ago * HOUR), "instrument_name": contract, "amount": amount,
            "direction": direction, "price": dollars / amount / 50_000, "index_price": 50_000.0}


class Deribit:
    """Answers like Deribit's public addresses."""

    def __init__(self):
        self.trades, self.open, self.asked, self.refuse = {"BTC": [], "ETH": []}, {CALL: 100.0, PUT: 100.0}, [], {}

    def get(self, url, params, timeout):
        what = url.rsplit("/", 1)[1]
        self.asked.append((what, params))
        if self.refuse.get(what):
            self.refuse[what] -= 1
            return SimpleNamespace(status_code=429)
        if what == "get_index_price":
            result = {"index_price": 50_000.0}
        elif what == "get_book_summary_by_currency":
            result = [{"instrument_name": name, "open_interest": number} for name, number in self.open.items()]
        else:
            found = sorted((t for t in self.trades[params["currency"]]
                            if params["start_timestamp"] <= t["timestamp"] <= params["end_timestamp"]), key=lambda t: t["timestamp"])
            result = {"trades": found[:params["count"]], "has_more": len(found) > params["count"]}
        return SimpleNamespace(status_code=200, json=lambda: {"result": result})

    def requests(self, what):
        return [params for asked, params in self.asked if asked == what]


@pytest.fixture
def clock(monkeypatch):
    now = SimpleNamespace(ms=NOW, seconds=1_000.0)
    monkeypatch.setattr(options_flow.clock_provider, "unix_ms", lambda: now.ms)
    monkeypatch.setattr(options_flow, "time", SimpleNamespace(sleep=lambda seconds: None, monotonic=lambda: now.seconds))
    return now


@pytest.fixture
def deribit():
    return Deribit()


@pytest.fixture
def scanner(clock, deribit, monkeypatch):
    monkeypatch.setattr(options_flow.signal_log, "record", lambda *args, **kwargs: 0)
    scanner = OptionsFlowScanner(source_registry=DataSourceRegistry())
    scanner.session = deribit
    return scanner


def lean(scanner, coin="BTC"):
    return next((look for look in scanner.top_convictions if look["ticker"] == coin), None)


def test_every_large_trade_of_the_last_day_counts_from_the_first_look_on(scanner, deribit):
    """Only the last 500 trades were asked for, and of more than 500 large ones the largest were thrown away."""
    deribit.trades["BTC"] = ([trade(f"put{n}", 20, 1_000_000, PUT) for n in range(3)]
                             + [trade(f"call{n}", 23 - n / 100, 20_000) for n in range(700)]
                             + [trade(f"small{n}", n / 100, 9_000) for n in range(1_800)] + [trade("old", 25, 5_000_000)])
    scanner.scan_flow()

    look = lean(scanner)
    assert (look["total_prints"], look["bullish_notional"], look["bearish_notional"]) == (
        703, pytest.approx(14_000_000), pytest.approx(3_000_000))
    assert look["direction"] == "BULLISH" and look["conviction_pct"] == 64.7
    assert len(deribit.requests("get_last_trades_by_currency_and_time")) == 3 + 1        # Three pages for Bitcoin.


def test_the_next_look_asks_only_for_what_is_new(scanner, deribit, clock):
    deribit.trades["BTC"] = [trade(1, 2), trade(2, 1, contract=PUT)]
    scanner.scan_flow()
    clock.ms += 120_000
    deribit.trades["BTC"].append(trade(3, -0.02))
    deribit.asked.clear()

    assert scanner.scan_flow()["trades_seen"] == 2      # The last one of the first look comes again, and counts once.

    assert deribit.requests("get_last_trades_by_currency_and_time")[0]["start_timestamp"] == NOW - HOUR
    assert lean(scanner)["total_prints"] == 3 and lean(scanner)["bullish_notional"] == pytest.approx(40_000)
    assert not deribit.requests("get_book_summary_by_currency")     # The open contracts are ten minutes old at most.


def test_a_bet_counts_for_a_day(scanner, deribit, clock):
    deribit.trades["BTC"] = [trade(1, 23.5), trade(2, 1)]
    scanner.scan_flow()
    assert lean(scanner)["total_prints"] == 2
    clock.ms += HOUR
    scanner.scan_flow()
    assert lean(scanner)["total_prints"] == 1
    clock.ms += 24 * HOUR
    scanner.scan_flow()
    assert lean(scanner) is None


@pytest.mark.parametrize("contract, direction, sign", [
    (CALL, "buy", 1), (PUT, "sell", 1), (CALL, "sell", -1), (PUT, "buy", -1)])
def test_which_way_a_trade_bets(contract, direction, sign):
    assert bet_of(trade(1, 0, 20_000, contract, direction), 100.0) == pytest.approx(sign * 20_000)


def test_only_a_trade_that_is_large_beside_the_open_contracts_is_a_new_bet():
    assert bet_of(trade(1, 0, amount=8.0), 100.0) and not bet_of(trade(1, 0, amount=7.9), 100.0)
    assert bet_of(trade(1, 0), 0.0)         # The first trade of a new contract.
    assert bet_of(trade(1, 0), None) == 0   # Nobody knows how many are open.


def test_a_failed_question_for_the_open_contracts_makes_no_trade_a_bet(scanner, deribit):
    """It was kept as "no open contracts" for ten minutes, and then every trade was a new bet."""
    deribit.trades["BTC"] = [trade(n, 1, contract=PUT, amount=5.0) for n in range(60)]
    deribit.refuse["get_book_summary_by_currency"] = 3
    scanner.scan_flow()
    assert lean(scanner) is None and scanner.get_flow_signal("BTC") is None

    deribit.open[PUT] = 50.0
    scanner.scan_flow()                     # The next look begins at the same trade again.
    assert lean(scanner)["total_prints"] == 60 and scanner.get_flow_signal("BTC") == {"side": "short", "confidence": 1.0}


def test_a_new_contract_is_asked_for_after_a_minute(scanner, deribit, clock):
    deribit.trades["BTC"] = [trade(1, 1)]
    scanner.scan_flow()
    new = "BTC-5FEB27-50000-C"
    deribit.trades["BTC"].append(trade(2, 0, contract=new))
    deribit.open[new] = 0.0
    clock.ms, clock.seconds = clock.ms + 120_000, clock.seconds + 120
    scanner.scan_flow()
    assert lean(scanner)["total_prints"] == 2 and len(deribit.requests("get_book_summary_by_currency")) == 2


def test_a_refused_request_is_made_again(scanner, deribit):
    deribit.trades["BTC"] = [trade(1, 1)]
    deribit.refuse["get_last_trades_by_currency_and_time"] = 2
    scanner.scan_flow()
    assert lean(scanner)["total_prints"] == 1


def test_a_coin_without_an_answer_has_no_lean(scanner, deribit, monkeypatch):
    deribit.trades["BTC"] = [trade(n, 1) for n in range(50)]
    scanner.scan_flow()
    assert scanner.get_flow_signal("BTC")["side"] == "long"
    state = scanner.source_registry.snapshot()["options_flow"]
    assert state["state"] == "UP" and state["metadata"]["leans"] == {"BTC": "50 bets, 100% net up", "ETH": "0 bets, 0% net up"}

    def broken(*args, **kwargs):
        raise requests.ConnectionError("no network")

    monkeypatch.setattr(deribit, "get", broken)
    scanner.scan_flow()
    assert scanner.top_convictions == [] and scanner.get_flow_signal("BTC") is None
    state = scanner.source_registry.snapshot()["options_flow"]
    assert (state["state"], state["reason"]) == ("DOWN", "Deribit did not answer for 2 of 2 coins.")


def test_a_weak_or_balanced_lean_is_no_signal(scanner):
    look = {"ticker": "BTC", "direction": "BEARISH", "conviction_pct": 45.0, "total_prints": 50}
    for change, wanted in (({}, {"side": "short", "confidence": 0.45}), ({"conviction_pct": 29.9}, None),
                           ({"direction": "NEUTRAL"}, None), ({"ticker": "ETH"}, None)):
        scanner.top_convictions = [{**look, **change}]
        assert scanner.get_flow_signal("BTC") == wanted


@pytest.mark.parametrize("prints, wanted", [(0, 0.0), (1, 0.1414), (13, 0.5099), (50, 1.0), (500, 1.0), (None, 0.0)])
def test_a_lone_print_is_no_conviction(prints, wanted):
    """One $13,800 trade is always 100% one-sided.  It was traded as a certainty."""
    assert flow_confidence(100, prints) == wanted


def test_an_options_idea_uses_the_sample_size():
    from src.signals.signal_schema import signal_from_options_flow

    lone = {"ticker": "BTC", "direction": "BEARISH", "conviction_pct": 100.0, "net_flow": -13_800, "total_prints": 1}
    many = {**lone, "net_flow": -4_000_000, "total_prints": 60}

    def direct(flow):
        return signal_from_options_flow(ticker="BTC", direction=flow["direction"], net_flow=flow["net_flow"],
                                        prints=flow["total_prints"], conviction_pct=flow["conviction_pct"]).confidence

    assert direct(lone) == pytest.approx(0.1414) and direct(many) == 1.0
