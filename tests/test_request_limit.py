"""Hyperliquid counts what requests cost, 1,200 points a minute. The bot has to count the same way, or it is refused."""
import pytest

from src.core import api_manager
from src.core.api_manager import APIManager, Priority, TTLCache, TokenBucket, answer_points, request_points


@pytest.fixture
def clock(monkeypatch):
    """Time that only passes while somebody sleeps."""
    class Clock:
        now = 1000.0

        def sleep(self, seconds):
            self.now += seconds
    clock = Clock()
    monkeypatch.setattr(api_manager.time, "monotonic", lambda: clock.now)
    monkeypatch.setattr(api_manager.time, "sleep", clock.sleep)
    return clock


def test_what_requests_cost():
    assert [request_points(kind) for kind in ("allMids", "l2Book", "clearinghouseState", "exchange", "candleSnapshot", "userFills", "meta")] == [
        2, 2, 2, 1, 20, 20, 20]
    assert [answer_points(*seen) for seen in (("candleSnapshot", [0] * 61), ("userFills", [0] * 2000), ("userFills", []), ("allMids", {"BTC": 1}), ("meta", [0] * 500))] == [
        2, 100, 0, 0, 0]


@pytest.mark.parametrize("priority", [Priority.HIGH, Priority.NORMAL, Priority.LOW])
def test_no_minute_ever_costs_more_than_the_exchange_allows(clock, priority):
    bucket, spent = TokenBucket(), []
    for _ in range(400):                        # Everything the bot wants to know, as fast as it may ask
        assert bucket.acquire(priority, timeout=60, points=20)
        bucket.spend(5)                         # Each answer is long
        spent.append((clock.now, 25))
    for start, _ in spent:
        assert sum(points for at, points in spent if start <= at < start + 60) <= 1150
    assert spent[-1][0] - spent[0][0] < 400 * 25 / 14        # Nor does it wait much longer than it has to


def test_what_is_urgent_does_not_wait_for_what_can_wait(clock):
    bucket = TokenBucket()
    while bucket._tokens >= 120:
        assert bucket.acquire(Priority.LOW, points=20)
    began = clock.now
    assert bucket.acquire(Priority.HIGH, points=2) and bucket.acquire(Priority.NORMAL, points=20) and clock.now == began
    assert bucket.acquire(Priority.LOW, points=20) and clock.now > began
    bucket.spend(500)
    began = clock.now
    assert bucket.acquire(Priority.CRITICAL, points=1) and clock.now == began       # An order never waits
    assert not bucket.acquire(Priority.HIGH, timeout=5, points=2) and clock.now == pytest.approx(began + 5, abs=0.1)


def test_an_old_answer_leaves_the_memory_even_if_nobody_asks_again(clock):
    cache = TTLCache()
    cache.put("the trades of one wallet", [0] * 2000, ttl=2)
    clock.sleep(1)
    cache.put("the trades of another", [0] * 2000, ttl=2)
    assert cache.get("the trades of one wallet") and len(cache._cache) == 2
    clock.sleep(1.5)
    cache.put("prices", {"BTC": 1})
    assert set(cache._cache) == {"the trades of another", "prices"}


def test_long_answers_and_second_tries_are_counted(clock, monkeypatch):
    manager = APIManager()

    class Answer:
        def __init__(self, status, rows=0):
            self.status_code, self.rows, self.text = status, rows, "busy"

        def json(self):
            return [{}] * self.rows

        def raise_for_status(self):
            pass
    answers = iter([Answer(503), Answer(200, rows=300)])
    monkeypatch.setattr(api_manager.requests, "post", lambda *args, **kwargs: next(answers))
    assert len(manager.post({"type": "userFills", "user": "0x1"}, priority=Priority.NORMAL)) == 300
    seen = manager.get_stats()["bucket"]
    assert (seen["used_last_minute"], seen["refused"]) == (20 + 20 + 15, 0)
    clock.sleep(61)
    assert manager.get_stats()["bucket"]["used_last_minute"] == 0


def test_the_share_of_answers_from_memory_stays_below_100_percent(clock, monkeypatch):
    manager = APIManager()
    monkeypatch.setattr(manager, "_do_request", lambda *args, **kwargs: ({"BTC": "1"}, None))
    for _ in range(4):
        assert manager.post({"type": "metaAndAssetCtxs"}) == {"BTC": "1"}
    seen = manager.get_stats()
    assert (seen["rest_requests"], seen["cache_served"], seen["cache_hit_pct"]) == (1, 3, 75.0)


def test_the_price_watch_counts_too(clock, monkeypatch):
    from src.trading import paper_watch
    manager = APIManager()
    monkeypatch.setattr(paper_watch, "get_manager", lambda: manager)
    monkeypatch.setattr(paper_watch.requests, "Session", lambda: 1 / 0)
    with pytest.raises(ZeroDivisionError):
        paper_watch.public({"type": "l2Book", "coin": "BTC"})
    assert manager.get_stats()["bucket"]["used_last_minute"] == 2
