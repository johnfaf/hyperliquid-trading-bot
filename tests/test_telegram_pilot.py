"""No network, signing keys or real Telegram messages."""
from dataclasses import replace
from decimal import Decimal as D
import json
from types import SimpleNamespace

import pytest

from scripts import pilot_execution as orders
from scripts import pilot_forward as forward
from scripts import pilot_signals as signals
from scripts import pilot_telegram as inbox
from scripts import telegram_pilot as pilot
from src.backtest.lower_turnover import Candle

USER = "0x" + "1" * 40
AGENT = "0x" + "2" * 40
W = signals.MONDAY + 2900 * signals.WEEK
T = W + 2 * signals.STEP
PLAN = dict(week=W, side=1, coin="BTC", weight=.2, votes=5, anchor=50000, unit=500, multiple=1.)
POLICY = orders.Policy(USER, "100", "12", "20")
REVIEWED = replace(POLICY, total_loss_usd="3", agent=AGENT, coin="BTC")


class Chat(inbox.Telegram):
    def __init__(self):
        self.bot, self.chat = 42, 77
        self.sent, self.batch, self.edits = [], [], []
        self.peer = {"id": self.chat, "type": "private"}
        self.human = {"id": self.chat, "is_bot": False}

    def call(self, method, **kwargs):
        if method == "getUpdates":
            return self.batch
        if method == "editMessageText":
            self.edits.append(kwargs["text"])
        if method == "sendMessage":
            msg = {**kwargs, "message_id": len(self.sent) + 1, "chat": self.peer,
                   "from": {"id": self.bot, "is_bot": True}}
            self.sent.append(msg)
            return msg

    def tap(self, index=0, button=0):
        msg = self.sent[index]
        data = msg["reply_markup"]["inline_keyboard"][0][button]["callback_data"]
        assert len(data.encode()) <= 64
        return {"message": msg, "id": str(index), "from": self.human, "data": data}

    def command(self, text):
        return {"message": {"chat": self.peer, "from": self.human, "text": text}}


class Market:
    network, user = "mainnet", USER
    assets = {"BTC": (0, 5), "ETH": (1, 4), "SOL": (5, 2)}
    prices = (D("50000"), D("50001"))

    def book(self, _):
        return self.prices

    def info(self, kind, coin):
        assert kind == "l2Book"
        return dict(coin=coin, time=orders.now(), levels=[[dict(px=str(px), sz="10")] for px in self.prices])


@pytest.fixture
def worker(tmp_path, monkeypatch):
    clock = SimpleNamespace(at=T)
    for module in (orders, inbox, pilot):
        monkeypatch.setattr(module, "now", lambda: clock.at)
    # A clock jump for ticket expiry can also make a forward checkpoint due.
    # Feed that independent observer a fixed bar state, never the public API.
    monkeypatch.setattr(forward, "follow", lambda plan, prior, at: prior)
    monkeypatch.setattr(inbox.requests.Session, "request", lambda *a, **kw: pytest.fail("unexpected HTTP request"))
    monkeypatch.setattr("scripts.run_portfolio_shadow.urlopen", lambda *a, **kw: pytest.fail("unexpected candle request"))
    monkeypatch.setattr(orders, "post", lambda *_: pytest.fail("unexpected exchange call"))
    monkeypatch.setattr(pilot, "candidates", lambda w: [PLAN])
    service = pilot.Worker(tmp_path, Chat(), Market(), POLICY)
    service.clock = clock
    yield service
    service.box.db.close()


def test_entry_exit_and_replay(worker):
    worker.tick()
    worker.tick()
    assert len(worker.tg.sent) == 1
    assert "REHEARSAL" in worker.tg.sent[0]["text"]
    assert not worker.box.get("active")
    q = worker.tg.tap()
    worker.callback(q)
    worker.callback(q)
    active = worker.box.get("active")
    assert active["qty"] == "0.00023"
    assert len(worker.tg.edits) == 1
    worker.propose_exit(active, "weekly", 1)
    assert worker.box.get("active") == active
    assert "EXIT (reduce only)" in worker.tg.sent[1]["text"]
    worker.callback(worker.tg.tap(1))
    assert not worker.box.get("active")
    worker.callback(q)
    assert not worker.box.get("active")


def test_private_origin_and_exact_message(worker):
    worker.tick()
    q = worker.tg.tap()
    msg = q["message"]
    for change in ({"from": {"id": 100, "is_bot": False}}, {"from": {"id": 77, "is_bot": True}},
                   {"data": "yes"}, {"inline_message_id": "other"}):
        assert worker.box.claim({**q, **change}) is None
    for change in ({"text": "approve"}, {"message_id": 88}, {"chat": {"type": "group", "id": 77}},
                   {"chat": {"type": "private", "id": 88}}, {"forward_origin": True},
                   {"from": {"is_bot": True, "id": 3}}):
        assert worker.box.claim({**q, "message": {**msg, **change}}) is None
    with worker.box.db as db:
        db.execute("UPDATE tickets SET payload=replace(payload,'0.00023','0.00923')")
    assert worker.box.claim(q) is None


@pytest.mark.parametrize("case", ["reject", "expired", "moved", "halt", "expired_tick"])
def test_denials_are_final(worker, case):
    worker.tick()
    if case.startswith("expired"):
        worker.clock.at += orders.TTL
        if case == "expired_tick":
            worker.tick()
    elif case == "moved":
        worker.venue.prices = (D(50200), D(50201))
    elif case == "halt":
        pilot.halt(worker.state)
    worker.callback(worker.tg.tap(button=int(case == "reject")))
    worker.callback(worker.tg.tap())
    assert not worker.box.get("active")
    assert len(worker.tg.edits) == 1


def test_restart_does_not_replay_claim(worker):
    worker.tick()
    q = worker.tg.tap()
    assert worker.box.claim(q)
    assert not worker.box.claim(q)
    again = pilot.Worker(worker.state, worker.tg, worker.venue, POLICY)
    assert again.halted and not again.box.claim(q)
    again.box.db.close()


def test_same_batch_halt_wins_and_test_never_trades(worker):
    worker.test(0)
    worker.callback(worker.tg.tap())
    assert not worker.box.get("active")
    worker.tick()
    worker.tg.batch = [dict(update_id=1, callback_query=worker.tg.tap(1)),
                       dict(update_id=2, **worker.tg.command("/pilot_halt"))]
    worker.poll()
    assert worker.halted and not worker.box.get("active")
    assert worker.box.get("offset") == 3


def test_telegram_errors_do_not_leak_url(monkeypatch):
    def fail(*args, **kwargs):
        raise inbox.requests.RequestException("https://private_url/token")

    monkeypatch.setattr(inbox.requests.Session, "post", fail)
    with pytest.raises(RuntimeError, match="Telegram operation failed") as err:
        inbox.Telegram("123:private", 77)
    assert not err.value.__context__


def test_health_requires_successful_poll(worker, monkeypatch):
    marker = worker.state / "last-poll"
    worker.poll()
    assert marker.is_file()
    marker.unlink()

    def unavailable(*a, **kw):
        raise RuntimeError("unavailable")

    monkeypatch.setattr(worker.tg, "call", unavailable)
    with pytest.raises(RuntimeError):
        worker.poll()
    assert not marker.exists()


def transport(monkeypatch, replies):
    calls = []
    tg = inbox.Telegram.__new__(inbox.Telegram)
    tg._url = "secret"
    tg.blocked_until = 0

    def post(url, **kw):
        calls.append(kw["json"])
        response = replies.pop(0)
        if isinstance(response, Exception):
            raise response
        return SimpleNamespace(status_code=response[0], json=lambda: response[1])

    tg.client = SimpleNamespace(post=post, close=lambda: None)
    monkeypatch.setattr(inbox, "sleep", lambda _: None)
    return tg, calls


@pytest.mark.parametrize("failure", [inbox.requests.Timeout("secret"), inbox.requests.ConnectionError("secret"),
                                     (502, {}), (503, {})])
def test_only_poll_can_retry_with_same_offset(monkeypatch, failure, capsys):
    tg, calls = transport(monkeypatch, [failure, (200, {"ok": True, "result": []}), failure])
    assert tg.call("getUpdates", offset=123) == []
    assert calls == [dict(offset=123), dict(offset=123)]
    with pytest.raises(inbox.TelegramFailure) as exc:
        tg.call("sendMessage", text="secret")
    assert len(calls) == 3 and not exc.value.__context__
    assert "secret" not in str(exc.value) + capsys.readouterr().out


@pytest.mark.parametrize("code,delay", [(429, 37), (409, 60), (401, 60), (403, 60)])
def test_poll_respects_backoff(monkeypatch, code, delay):
    tg, calls = transport(monkeypatch, [(code, {"parameters": {"retry_after": 37}})])
    with pytest.raises(inbox.TelegramFailure) as exc:
        tg.call("getUpdates", offset=4)
    assert exc.value.retry_after == delay
    if code == 429:
        with pytest.raises(inbox.TelegramFailure, match="rate_limited"):
            tg.call("sendMessage", text="no request")
    assert len(calls) == 1


def test_practice_callback_and_separate_fresh_exit_after_restart(worker):
    worker.clock.at -= signals.DAY
    (worker.state / "REQUEST_DRILL").touch()
    worker.tick()
    assert not (worker.state / "REQUEST_DRILL").exists()
    assert "1/2 BUY BTC" in worker.tg.sent[0]["text"]
    assert not worker.box.get("practice")
    worker.venue.prices = (D("50002"), D("50003"))
    worker.callback(worker.tg.tap())
    worker.callback(worker.tg.tap())
    assert worker.box.get("practice")["price"] == "50003"
    assert len(worker.tg.sent) == 2
    assert "2/2 SELL BTC" in worker.tg.sent[1]["text"] and "50002" in worker.tg.sent[1]["text"]
    again = pilot.Worker(worker.state, worker.tg, worker.venue, POLICY)
    worker.venue.prices = (D("50010"), D("50011"))
    again.callback(worker.tg.tap(1))
    again.callback(worker.tg.tap(1))
    receipt = again.box.get("last_practice")
    assert receipt["exit"]["price"] == "50010"
    assert D(receipt["net"]) == D(".00023") * (7 - 100013 * orders.FEE)
    assert again.box.get("practice") is None and not again.box.get("active")
    assert not again.box.get("week") and again.forward.totals() == (0, 0)
    assert not (worker.state / "orders.sqlite").exists()
    assert len(worker.tg.edits) == 2
    again.box.db.close()


@pytest.mark.parametrize("case", ["reject", "expired", "stale", "halted", "moved", "live"])
def test_practice_blocks_unsafe_entry(worker, case):
    worker.practice(1)
    with pytest.raises(orders.Blocked):
        orders.wire(dict(drill=True, live=True))
    if case == "expired":
        worker.clock.at += 600_000
    if case == "stale":
        worker.venue.info = lambda *a, **kw: {}
    if case == "moved":
        worker.venue.prices = (D(52000), D(52001))
    if case == "halted":
        pilot.halt(worker.state)
    if case == "live":
        worker.live = True
    worker.callback(worker.tg.tap(button=int(case == "reject")))
    assert not worker.box.get("practice") and len(worker.tg.sent) == 1


def test_practice_rejected_exit_refreshes_only_same_size(worker):
    worker.tg.batch = [dict(update_id=3, **worker.tg.command("/pilot_drill"))]
    worker.poll()
    worker.callback(worker.tg.tap())
    worker.callback(worker.tg.tap(1, 1))
    assert worker.box.get("practice")
    worker.practice(4, "SOL")
    assert "2/2 SELL BTC" in worker.tg.sent[2]["text"]
    worker.callback(worker.tg.tap(2))
    assert worker.box.get("last_practice")["exit"]["qty"] == "0.00023"


def test_unapproved_forward_pick_settles_and_separates_costs(worker, monkeypatch):
    worker.tick()
    worker.callback(worker.tg.tap(button=1))
    assert not worker.box.get("active")
    monkeypatch.setattr(forward, "follow", lambda *args: dict(due=T, reason="trail"))
    worker.clock.at += 30_000
    worker.tick()
    assert worker.forward.totals()[0] == 1
    assert worker.forward.totals()[1] < 0
    assert not worker.box.get("forward_open")
    assert "Forward model only" in worker.tg.sent[-1]["text"]
    t = orders.quote(worker.venue, POLICY, PLAN)
    stamp = W + forward.HOUR
    with pytest.raises(ValueError):
        forward.settle(t, D("50100"), stamp + 10, {})
    result = forward.settle(t, D("50100"), stamp + 10, {stamp: (stamp, ".001")})
    assert D(result["funding"]) == D(t["qty"]) * D(t["limit"]) * D(".001")


def test_two_loss_bounds_and_forward_failure_closed(worker):
    assert POLICY.rehearsal_cutoff == D("9.99") and POLICY.total_loss_usd == "20"
    assert REVIEWED.rehearsal_cutoff == 3
    ticket = orders.quote(worker.venue, POLICY, PLAN)
    worker.forward.allow(ticket)
    with worker.box.db as db:
        db.execute("INSERT INTO forward_weeks(week,status,outcome) VALUES (?,'closed',?)",
                   (W - signals.WEEK, json.dumps({"net": "-9.90"})))
    with pytest.raises(orders.Blocked, match="Cumulative"):
        worker.forward.allow(ticket)
    worker.clock.at += 120_000
    worker.tick()
    assert "1 gaps" in worker.forward.status()
    with pytest.raises(orders.Blocked, match="incomplete"):
        worker.forward.allow(ticket)


@pytest.mark.parametrize("side", [1, -1])
def test_sizing_and_wire(worker, side):
    plan = dict(PLAN, side=side)
    t = orders.quote(worker.venue, POLICY, plan)
    action = orders.wire(t)
    parent, child = action["orders"]
    assert action["grouping"] == "normalTpsl"
    assert parent["b"] == (side == 1) and not parent["r"]
    assert child["b"] != parent["b"] and child["r"] and child["t"]["trigger"]["tpsl"] == "sl"
    assert list(child["t"]["trigger"]) == ["isMarket", "triggerPx", "tpsl"]
    assert child["s"] == parent["s"] and parent["c"] != child["c"]
    assert 10 <= D(parent["p"]) * D(parent["s"]) <= 12
    assert orders.wire(t) == action
    with pytest.raises(orders.Blocked):
        orders.quote(worker.venue, replace(POLICY, entry_usd="10"), plan)
    with pytest.raises(orders.Blocked):
        orders.quote(worker.venue, POLICY, dict(plan, weight=.08))
    with pytest.raises(orders.Blocked):
        orders.recheck(t, POLICY, worker.venue, None, True)
    with pytest.raises(orders.Blocked):
        orders.recheck(dict(t, qty=".1"), POLICY, worker.venue, None, False)
    closing = orders.quote(worker.venue, POLICY, plan, closing=t)
    exit_order, = orders.wire(closing)["orders"]
    assert exit_order["r"] and exit_order["b"] is not parent["b"]


def test_no_backfill_and_only_closed_bars(monkeypatch):
    assert not signals.window(T - 1) and signals.window(T)
    assert not signals.window(T + 120_000)
    assert signals.monday(T) == W

    def bar(i):
        base = 50000 + 200 * i
        return Candle(base, base + 5, base - 1, base)

    def fetch(coin, end, step, count):
        assert end <= (T if step == signals.STEP else W)
        return [bar(i) for i in range(count)]

    monkeypatch.setattr(signals, "candles", fetch)
    monkeypatch.setattr(signals, "spot_days", lambda c, w: {W - (31 - i) * signals.DAY: bar(i) for i in range(31)})
    plans = signals.candidates(W)
    assert {p["coin"] for p in plans} == {"BTC", "ETH", "SOL"}
    assert all(p["side"] == 1 and p["votes"] == 6 for p in plans)
    assert signals.follow(PLAN, {}, T)["next"] == T
    monkeypatch.setattr(signals, "candles", lambda *a: [Candle(50000, 50000, 49000, 49000)])
    exit_plan = signals.follow(dict(PLAN, coin="SOL"), {}, T)
    assert exit_plan == {"reason": "early", "due": T + signals.STEP}
    assert signals.follow(dict(PLAN, coin="ETH"), {}, W + signals.WEEK)["reason"] == "weekly"


def test_no_live_bypass(worker, tmp_path, monkeypatch):
    assert "loss cutoff" in worker.status()
    with pytest.raises(ValueError):
        replace(REVIEWED, total_loss_usd="20").live_limits()
    release = dict(operator=77, bot=42, policy=orders.asdict(REVIEWED), expires=T + 200000,
                   strategy_review=True, execution_review=True, one_attempt=True)
    monkeypatch.setattr(orders, "guarded_file", lambda path: json.dumps(release))
    with pytest.raises(orders.Blocked, match="Strategy"):
        orders.Mainnet(worker.venue, REVIEWED, tmp_path, tmp_path, 77, 42)
    assert not worker.broker


def fake_broker(worker, monkeypatch):
    # A future reviewed release, using fake addresses, an inert signer and a fake venue.
    v = worker.venue
    release = dict(operator=77, bot=42, policy=orders.asdict(REVIEWED), expires=T + 200000,
                   strategy_review=True, execution_review=True, one_attempt=True)
    monkeypatch.setattr(orders.strategy_evidence, "live_entry_hold", lambda **kw: None)
    monkeypatch.setattr(orders, "guarded_file", lambda path: json.dumps(release))
    monkeypatch.setattr(orders, "HyperliquidSigner", lambda key: SimpleNamespace(
        address=AGENT, SOURCE="a", DOMAIN={"chainId": 1337}, sign_action=lambda *a, **kw: {}))
    monkeypatch.setattr(orders, "sleep", lambda _: None)
    broker = orders.Mainnet(v, REVIEWED, worker.state, worker.state, 77, 42)
    v.agents = lambda: {AGENT}
    v.positions = lambda: (v.inventory, D(100))
    v.inventory, v.resting, v.fills, v.responses, v.sent = {}, [], [], {}, []
    v.account = lambda k, **kw: {
        "userRole": {"role": "user"}, "openOrders": v.resting, "frontendOpenOrders": v.resting,
        "userFees": {"userCrossRate": ".00045"}, "userFills": v.fills,
        "orderStatus": v.responses.get(kw.get("oid"), {}), "activeAssetData": {"leverage": {"type": "isolated", "value": 1}},
        "clearinghouseState": dict(time=T, assetPositions=[], marginSummary=dict(accountValue="100"), withdrawable="100")
    }[k]
    return broker


@pytest.mark.parametrize("scenario", ["protected", "partial", "missing_stop", "timeout", "wrong_stop"])
def test_recover_by_identity_without_retry(worker, monkeypatch, scenario):
    broker = fake_broker(worker, monkeypatch)
    v = worker.venue
    ticket = orders.quote(v, REVIEWED, PLAN, live=True)
    worker.box.propose("live-fixture", ticket)
    tap = worker.tg.tap()
    ref = tap["data"].split(":")[1]
    with pytest.raises(orders.Blocked, match="Telegram"):
        broker.execute(ref, ticket, None)
    assert not broker.journal.orders()
    assert worker.box.claim(tap) == (ref, ticket, "claimed")
    with pytest.raises(orders.Blocked, match="Telegram"):
        broker.execute(ref, dict(ticket, qty="0.00024"), None)

    def post(url, payload):
        v.sent.append(payload)
        assert url == "https://api.hyperliquid.xyz/exchange" and payload["expiresAfter"] <= ticket["expires"]
        parent, child = payload["action"]["orders"]
        if scenario == "timeout":
            raise TimeoutError()
        qty = parent["s"]
        partial = scenario == "partial"
        filled = D(qty) / 2 if partial else D(qty)
        v.inventory = {"BTC": filled}
        v.fills = [dict(tid=3, oid=4, coin="BTC", sz=str(filled), side="B", px="50001")]
        order = dict(oid=4, coin="BTC", side="B", origSz=qty, sz=str(D(qty)-filled), cloid=parent["c"])
        v.responses[parent["c"]] = dict(status="order", order=dict(order=order, status="canceled" if partial else "filled"))
        if scenario != "missing_stop":
            stop = dict(oid=5, coin="BTC", side="A", origSz=qty, sz=qty, cloid=child["c"], isTrigger=True,
                        orderType="Stop Market", triggerPx=child["p"], reduceOnly=scenario != "wrong_stop")
            v.responses[child["c"]] = dict(status="order", order=dict(order=stop, status="open"))
            v.resting = [stop]
        raise TimeoutError()  # Even if the response is lost, fills must reconcile.

    monkeypatch.setattr(orders, "post", post)
    if scenario == "protected":
        assert broker.execute(ref, ticket, None) == "protected"
    else:
        with pytest.raises((RuntimeError, KeyError)):
            broker.execute(ref, ticket, None)
    with pytest.raises(orders.Blocked):
        broker.execute(ref, ticket, None)
    assert len(v.sent) == 1


def test_release_review_binding_and_evidence(tmp_path, monkeypatch):
    from src.learning import pilot_review
    hold = orders.strategy_evidence.live_entry_hold
    code = tmp_path / ("a" * 40)
    code.mkdir()
    review = tmp_path / "review"
    review.mkdir()
    monkeypatch.setattr(pilot_review, "CODE", code)
    monkeypatch.setattr(pilot_review, "RELEASES", tmp_path)
    monkeypatch.setattr(pilot_review, "REVIEW", review)
    monkeypatch.setattr(pilot_review, "trusted", lambda *a: None)
    monkeypatch.setattr(pilot_review, "os", SimpleNamespace(name="posix"))
    binding = "b" * 64
    assert hold() and hold(pilot_binding=binding)
    data = dict(decision="approve-single-telegram-mainnet-pilot", commit=code.name, reviewer="test",
                authorization_sha256=binding, expires=10**14)
    for kind in ("strategy", "execution"):
        (review / (kind + ".md")).write_bytes(kind.encode())
        data[kind + "_sha256"] = pilot_review.sha256(kind.encode()).hexdigest()
    (review / "approval.json").write_text(json.dumps(data))
    assert hold() and hold(pilot_binding="c" * 64)
    assert hold(pilot_binding=binding) is None
    (review / "execution.md").write_bytes(b"changed")
    assert hold(pilot_binding=binding)
