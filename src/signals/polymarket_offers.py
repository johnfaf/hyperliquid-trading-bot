"""Where to rest offers that earn Polymarket's daily rewards and seldom trade.

Many questions pay makers for offers that just stand there.  Once a minute every offer gets points for its
size and for how near it is to the middle of the price, and the question's daily pool is shared by points.
What eats the reward is being traded with: whoever takes our offer usually knows more.  So the rule compares
what a question pays with what offers like ours lost in the past, and stands behind other people's money.

Evidence: docs/polymarket-rewards.md.  This file only does the sums; nothing here talks to an exchange.
"""
from __future__ import annotations

import heapq
import math
from collections import Counter, defaultdict
from dataclasses import dataclass
from types import MappingProxyType
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

Levels = Sequence[Tuple[float, float]]    # (price, shares), best price first
Trade = Tuple[float, float, float]        # (unix seconds, price, shares)
SAME = 1e-6                               # Prices closer than this are equal


@dataclass(frozen=True)
class Rule:
    pool: float = 3.0             # The question pays at least this many dollars a day to all makers together,
    days_left: float = 5.0        # stays open for at least this long
    lowest: float = 0.10          # and has a middle price between this and 1 minus this
    cushion: float = 200.0        # Dollars of other people's offers that must stand in front of ours
    distances: Tuple[float, ...] = (0.2, 0.35, 0.5, 0.65, 0.8)   # Parts of the paying distance to choose from
    most_share: float = 0.5       # Never count on more than this part of a pool: others would join
    lasts: float = 0.8            # What the offers still earned in the half hour after they looked best
    # What one share offered on each side lost a day in December 2026, in dollars.  "Moved" is how far the price
    # travelled within the last four days, "away" is how far our offers are from the middle.
    loss: float = 0.0015
    loss_moved: float = 0.0009    # times moved / away
    loss_pay: float = 0.3         # times what the share earns: well paid questions are the riskier ones
    moved_days: int = 4
    most_moved: float = 0.25      # The sums above were not tested beyond this
    gain: float = 0.001           # Expected profit a day for each dollar tied up; below it the money rests
    per_question: float = 0.05    # Most of the account that can end up in one question,
    per_topic: float = 0.15       # in one event or narrow topic,
    per_wide_topic: float = 0.40  # and in a topic that over a tenth of the candidates share, such as politics


def middle(bids: Levels, asks: Levels, smallest: float) -> Optional[float]:
    """Halfway between the best offers that are big enough to count."""
    bid = next((price for price, size in bids if size >= smallest), None)
    ask = next((price for price, size in asks if size >= smallest), None)
    return None if bid is None or ask is None or ask <= bid else (bid + ask) / 2


def points(price: float, shares: float, mid: float, reach: float) -> float:
    away = abs(price - mid)
    return shares * ((reach - away) / reach) ** 2 if away < reach else 0.0


def pair(bid_points: float, ask_points: float, mid: float) -> float:
    """Points of one maker with offers on both sides.  Near 0 and 1 the weaker side alone counts."""
    low, high = sorted((bid_points, ask_points))
    return max(low, high / 3) if 0.10 <= mid <= 0.90 else low


def rivals(bids: Levels, asks: Levels, mid: float, reach: float, smallest: float) -> float:
    """The most points that everybody in the book can have.  Who owns which offer is not public."""
    low, high = sorted(sum(points(price, size, mid, reach) for price, size in side if size >= smallest)
                       for side in (bids, asks))
    return low + (high - low) / 3 if 0.10 <= mid <= 0.90 else low


def share(ours: float, others: float, rule: Rule) -> float:
    """Our part of the pool."""
    return min(rule.most_share, ours / (ours + others)) if ours else 0.0


def place(levels: Levels, bid: bool, mid: float, reach: float, tick: float, distance: float,
          cushion: float) -> Optional[Tuple[float, float]]:
    """(price, shares already waiting there) for our offer on one side, or None if no price there is safe and pays."""
    way, front = (-1 if bid else 1), 0.0
    for price, size in levels:
        front += size * (price if bid else 1 - price)
        if front >= cushion:
            break
    else:
        return None
    steps = (mid + way * distance * reach) / tick
    far_enough = (math.floor(steps + SAME) if bid else math.ceil(steps - SAME)) * tick
    ours = round(min(far_enough, price - tick) if bid else max(far_enough, price + tick), 4)
    if not 0 < ours < 1 or abs(ours - mid) >= reach:
        return None
    return ours, waiting(levels, ours)


def leave(own: Levels, other: Levels, tick: float) -> Tuple[float, float]:
    """(price, shares already waiting there) to get rid of shares: first in line on ``own`` side without crossing."""
    best, way = own[0][0], 1 if own[0][0] > other[0][0] else -1
    first = round(best - way * tick, 4)
    ours = first if (first - other[0][0]) * way > SAME else best
    return ours, waiting(own, ours)


def waiting(levels: Levels, ours: float) -> float:
    return sum(size for price, size in levels if abs(price - ours) < SAME)


def taken(offers: Dict[bool, List[float]], trades: Sequence[Trade],
          seconds_to_cancel: float = 10.0) -> Dict[bool, Tuple[float, float]]:
    """What these trades would have done to our offers: {is it our bid: (shares, unix seconds of the first)}.

    ``offers`` is {is it a bid: [price, shares left, shares waiting before us at that price]} and is updated.
    Trades beyond our price would have come to us first.  At our price, those before us are served first.
    After the first hit the offers are pulled, which takes some seconds.
    """
    hits: Dict[bool, Tuple[float, float]] = {}
    for when, traded, size in trades:
        if hits and when > min(first for _, first in hits.values()) + seconds_to_cancel:
            break
        for bid, offer in offers.items():
            beyond = offer[0] - traded if bid else traded - offer[0]
            if beyond < -SAME:
                continue
            if beyond <= SAME:
                before = min(offer[2], size)
                offer[2] -= before
                got = min(offer[1], size - before)
            else:
                got = min(offer[1], size)
            if got > 0:
                offer[1] -= got
                shares, first = hits.get(bid, (0.0, when))
                hits[bid] = shares + got, first
    return hits


# ── Choosing questions ────────────────────────────────────────────


@dataclass(frozen=True)
class Spot:
    """A question with the best place for our offers in it."""
    condition: str
    pool: float
    smallest: float               # Shares in one lot
    rivals: float
    distance: float               # Part of the paying distance
    bid: float
    ask: float
    points: float                 # Ours for one share on each side
    lost: float                   # Dollars a day that one share on each side is expected to lose, before loss_pay
    topics: Tuple[str, ...] = ()  # Its event and its tags

    @property
    def money(self) -> float:
        """Dollars that one share on each side ties up."""
        return self.bid + 1 - self.ask

    @property
    def risk(self) -> float:
        """Dollars that one share can lose."""
        return max(self.bid, 1 - self.ask)

    def pays(self, shares: float, rule: Rule) -> float:
        """Dollars a day that these offers can be expected to earn."""
        return rule.lasts * self.pool * share(self.points * shares, self.rivals, rule)

    def gains(self, shares: float, rule: Rule) -> float:
        """Dollars a day after the expected losses."""
        return (1 - rule.loss_pay) * self.pays(shares, rule) - self.lost * shares


def find_spot(condition: str, bids: Levels, asks: Levels, tick: float, pool: float, reach: float, smallest: float,
              counted_rivals: float, rule: Rule, moved: float = 0.0, fee: float = 0.0,
              topics: Tuple[str, ...] = ()) -> Optional[Spot]:
    """The distance at which one lot is expected to gain most.  None if no place there is safe."""
    mid = middle(bids, asks, smallest)
    if mid is None or not rule.lowest <= mid <= 1 - rule.lowest or moved > rule.most_moved:
        return None
    others = max(counted_rivals, rivals(bids, asks, mid, reach, smallest))
    spots = []
    for distance in rule.distances:
        bid = place(bids, True, mid, reach, tick, distance, rule.cushion)
        ask = place(asks, False, mid, reach, tick, distance, rule.cushion)
        if bid and ask:
            away = (ask[0] - bid[0]) / 2
            lost = (rule.loss + rule.loss_moved * moved / away) * (1 + fee * mid * (1 - mid) / 0.025)
            ours = pair(points(bid[0], 1, mid, reach), points(ask[0], 1, mid, reach), mid)
            spots.append(Spot(condition, pool, smallest, others, distance, bid[0], ask[0], ours, lost, topics))
    return max(spots, key=lambda spot: spot.gains(smallest, rule) / spot.money, default=None)


def share_out(spots: Sequence[Spot], money: float, account: float, rule: Rule,
              held: Mapping[str, float] = MappingProxyType({})) -> Dict[str, float]:
    """{question: shares to offer on each side}.  Lot by lot, always where the next one is expected to gain most.

    ``held`` is {topic: dollars at risk in it already}.
    """
    many = Counter(topic for spot in spots for topic in spot.topics)
    limit = {topic: account * (rule.per_wide_topic if count > max(10, len(spots) / 10) else rule.per_topic)
             for topic, count in many.items()}
    shares: Dict[str, float] = {spot.condition: 0.0 for spot in spots}
    used: Dict[str, float] = defaultdict(float, held)

    def next_lot(spot: Spot) -> float:
        """What one more lot adds, in dollars a day for each dollar that it ties up."""
        now = shares[spot.condition]
        return (spot.gains(now + spot.smallest, rule) - spot.gains(now, rule)) / (spot.smallest * spot.money)

    queue = [(-next_lot(spot), number) for number, spot in enumerate(spots)]
    heapq.heapify(queue)
    while queue and -queue[0][0] >= rule.gain:
        _, number = heapq.heappop(queue)
        spot = spots[number]
        cost, risk = spot.smallest * spot.money, spot.smallest * spot.risk
        if (cost > money or shares[spot.condition] * spot.risk + risk > rule.per_question * account + SAME
                or any(used[topic] + risk > limit[topic] + SAME for topic in spot.topics)):
            continue
        shares[spot.condition] += spot.smallest
        money -= cost
        for topic in spot.topics:
            used[topic] += risk
        heapq.heappush(queue, (-next_lot(spot), number))
    return {condition: count for condition, count in shares.items() if count}
