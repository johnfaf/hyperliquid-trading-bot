"""Prospective one-slot benchmark, independent of the operator and practice fills."""
import json

from scripts.fetch_hyperliquid_replay_market import HOUR, fetch_funding
from scripts.pilot_execution import Blocked, FEE, encode, number
from scripts.pilot_signals import STEP, WEEK, follow, monday

WINDOW_END = 2 * STEP + 120_000


def settle(entry, exit_px, closed, funding):
    start, plan = entry["issued"], entry["plan"]
    first = (start // HOUR + 1) * HOUR
    if sorted(funding) != list(range(first, closed, HOUR)):
        raise ValueError("incomplete funding")
    qty = number(entry["qty"])
    price = number(entry["limit"])
    direction = plan["side"]
    gross = qty * direction * (exit_px - price)
    fees = qty * FEE * (price + exit_px)
    # Hourly rates are observed. Entry notional approximates each funding mark.
    paid = qty * direction * price * sum(number(rate) for _, rate in funding.values())
    return dict(gross=str(gross), fees=str(fees), funding=str(paid), net=str(gross - fees - paid))


class Forward:
    def __init__(self, box, venue, policy, instant):
        self.box, self.venue, self.policy = box, venue, policy
        with box.db:
            box.db.execute("""CREATE TABLE IF NOT EXISTS forward_weeks (
                week INTEGER PRIMARY KEY, observed INTEGER, candidates TEXT, status TEXT,
                entry TEXT, progress TEXT, outcome TEXT)""")
            if box.get("next_week") is None:
                week = monday(instant)
                box.save("next_week", week + (WEEK if instant - week >= WINDOW_END else 0))

    def totals(self):
        rows = self.box.db.execute("SELECT outcome FROM forward_weeks WHERE status='closed'")
        values = [number(json.loads(row[0])["net"]) for row in rows]
        return len(values), sum(values, number(0))

    def allow(self, ticket):
        if self.box.db.execute("SELECT 1 FROM forward_weeks WHERE status IN ('gap','pricing')").fetchone():
            raise Blocked("Forward data incomplete")
        _, net = self.totals()
        entry, stop = number(ticket["limit"]), number(ticket["stop"])
        allowance = number(ticket["qty"]) * (abs(entry - stop) + FEE * (entry + stop))
        if min(net, 0) - allowance <= -self.policy.rehearsal_cutoff:
            raise Blocked("Cumulative pilot loss guard")

    def record(self, week, instant, decisions, valid):
        if week != self.box.get("next_week"):
            return
        if not 2 * STEP <= instant - week < WINDOW_END:
            return
        # Precommitted choice: largest directional allocation; deterministic symbol tie-break.
        pick = min(valid, key=lambda t: (-t["plan"]["weight"], t["plan"]["coin"]), default=None)
        if self.box.get("forward_open"):
            pick = None
        status = "tracking" if pick else "skipped"
        with self.box.db as db:
            db.execute("INSERT INTO forward_weeks VALUES (?,?,?,?,?,?,NULL)",
                       (week, instant, encode(decisions), status, encode(pick), "{}"))
            self.box.save("next_week", week + WEEK)
            if pick:
                self.box.save("forward_open", week)
                self.box.save("forward_poll", instant)

    def status(self):
        counts = dict(self.box.db.execute("SELECT status,count(*) FROM forward_weeks GROUP BY status"))
        count, net = self.totals()
        return (f"Forward: {count} closed | modeled net ${net:+.4f} | "
                f"{counts.get('tracking', 0)} tracking | {counts.get('skipped', 0)} skipped | "
                f"{counts.get('gap', 0)} gaps | {counts.get('pricing', 0)} awaiting funding")

    def tick(self, instant):
        expected = self.box.get("next_week")
        if instant >= expected + WINDOW_END:
            with self.box.db as db:
                db.execute("INSERT INTO forward_weeks(week,status) VALUES (?,'gap')", (expected,))
                self.box.save("next_week", expected + WEEK)
            self.box.tg.send("Forward scan missed. No backfill. Pilot rehearsal entries paused for review.")
        week = self.box.get("forward_open")
        if not week or instant - self.box.get("forward_poll") < 30_000:
            return
        row = self.box.db.execute("SELECT * FROM forward_weeks WHERE week=?", (week,)).fetchone()
        entry = json.loads(row["entry"])
        plan, coin = entry["plan"], entry["plan"]["coin"]
        if row["status"] == "tracking":
            elapsed = instant - self.box.get("forward_poll")
            if elapsed > STEP:
                with self.box.db as db:
                    db.execute("UPDATE forward_weeks SET status='gap' WHERE week=?", (week,))
                    self.box.save("forward_open", None)
                self.box.tg.send("Forward quote gap. No inferred exit. Review required.")
                return
            progress = follow(plan, json.loads(row["progress"]), instant)
            bid, ask = self.venue.book(coin)
            px = bid if entry["buy"] else ask
            stopped = plan["side"] * (px - number(entry["stop"])) <= 0
            due = stopped or progress.get("due", instant + 1) <= instant
            with self.box.db as db:
                self.box.save("forward_poll", instant)
                db.execute("UPDATE forward_weeks SET progress=? WHERE week=?", (encode(progress), week))
                if not due:
                    return
                observation = dict(closed=instant, price=str(px), bid=str(bid), ask=str(ask),
                                   reason="stop" if stopped else progress["reason"])
                db.execute("UPDATE forward_weeks SET status='pricing',outcome=? WHERE week=?",
                           (encode(observation), week))
        else:
            observation = json.loads(row["outcome"])
            with self.box.db:
                self.box.save("forward_poll", instant)
        # A funding outage must never cause the recorded exit quote to be replaced.
        closed = observation["closed"]
        rates = fetch_funding(coin, entry["issued"] + 1, closed)
        result = settle(entry, number(observation["price"]), closed, rates)
        with self.box.db as db:
            db.execute("UPDATE forward_weeks SET status='closed',outcome=? WHERE week=?",
                       (encode({**observation, **result, "rates": rates}), week))
            self.box.save("forward_open", None)
        self.box.tg.send(f"Forward model only | {coin} {observation['reason']}\n" + self.status())
