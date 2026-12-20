"""A two-tap rehearsal using public Hyperliquid depth. Never a strategy or order."""
from dataclasses import asdict

from scripts import pilot_execution as pricing
from scripts.check_hyperliquid_execution import number

DRILL_TTL = 600_000


def snapshot(venue, coin):
    book = venue.info("l2Book", coin=coin)
    bids, asks = book["levels"]
    bid, ask = number(bids[0]["px"]), number(asks[0]["px"])
    depths = number(bids[0]["sz"]), number(asks[0]["sz"])
    if (book["coin"] != coin or not -1000 <= pricing.now() - book["time"] <= 5000
            or not 0 < bid < ask or ask / bid > 1 + pricing.BUFFER or min(depths) <= 0):
        raise pricing.Blocked("Stale or invalid book")
    return bid, ask, depths, book["time"]


class Drill:
    def __init__(self, box, venue, policy):
        self.box, self.venue, self.policy = box, venue, policy

    def details(self, coin, closing):
        if (self.venue.network != "mainnet" or self.venue.user != self.policy.account
                or coin not in ("BTC", "ETH", "SOL") or self.policy.coin not in ("ALL", coin)):
            raise pricing.Blocked("Unexpected market or account")
        bid, ask, depths, at = snapshot(self.venue, coin)
        plan = dict(coin=coin, side=1, weight=1)
        terms = pricing.economics(self.policy, plan, self.venue.assets[coin], bid, ask, closing)
        if number(terms["qty"]) > depths[int(terms["buy"])]:
            raise pricing.Blocked("Insufficient top-of-book size")
        return dict(**terms, coin=coin, bid=str(bid), ask=str(ask), book_at=at)

    def request(self, key, coin="BTC"):
        existing = self.box.db.execute("""SELECT 1 FROM tickets WHERE signal LIKE 'drill:%'
            AND status='pending' AND expires>?""", (pricing.now(),)).fetchone()
        if existing:
            self.box.tg.send("A practice card is already pending. Check the previous message.")
            return
        closing = self.box.get("practice")
        if closing:
            coin = closing["coin"]
        try:
            terms = self.details(coin, closing)
        except Exception as exc:
            print("practice quote", type(exc).__name__, flush=True)
            self.box.tg.send("No valid practice quote. Request a new one with /pilot_drill.")
            return
        at = pricing.now()
        ticket = dict(drill=True, live=False, policy=asdict(self.policy), issued=at,
                      expires=at + DRILL_TTL, parent=pricing.digest(closing) if closing else None,
                      entry_px=closing["price"] if closing else None, **terms)
        self.box.propose("drill:" + str(key), ticket)

    def approve(self, ref, ticket):
        prior = self.box.get("practice")
        try:
            if (ticket["live"] is not False or ticket["policy"] != asdict(self.policy)
                    or ticket["parent"] != (pricing.digest(prior) if prior else None)
                    or (prior and ticket["coin"] != prior["coin"])):
                raise pricing.Blocked("Practice state changed")
            fresh = self.details(ticket["coin"], prior)
            px = number(fresh["ask" if ticket["buy"] else "bid"])
            qty = number(ticket["qty"])
            limit = number(ticket["limit"])
            if (ticket["buy"] != fresh["buy"] or (px > limit if ticket["buy"] else px < limit)
                    or abs(px / number(ticket["ask" if ticket["buy"] else "bid"]) - 1) > pricing.BUFFER
                    or not ticket["issued"] <= pricing.now() < ticket["expires"]
                    or (prior and ticket["qty"] != prior["qty"])
                    or (not prior and (qty > number(fresh["qty"]) or not 10 <= px * qty <= number(self.policy.entry_usd)))):
                raise pricing.Blocked("Quote moved or expired")
        except Exception as exc:
            print("practice recheck", type(exc).__name__, flush=True)
            self.box.finish(ref, "practice_blocked")
            return "No simulated fill. Use /pilot_drill for a fresh quote.", False
        fee = qty * px * pricing.FEE
        fill = dict(ref=ref, coin=ticket["coin"], qty=ticket["qty"], price=str(px), fee=str(fee),
                    book_at=fresh["book_at"], accepted_at=pricing.now())
        if not prior:
            self.box.finish(ref, "practice_entry", practice=fill)
            return f"Simulated buy at ${px}. Estimated fee ${fee:.5f}. No order sent.", True
        gross = (px - number(prior["price"])) * qty
        fees = number(prior["fee"]) + fee
        summary = dict(entry=prior, exit=fill, gross=str(gross), fees=str(fees), net=str(gross - fees))
        self.box.finish(ref, "practice_exit", receipt=summary, practice=None, last_practice=summary)
        return (f"Simulated sell at ${px}. Gross ${gross:+.5f}, estimated fees ${fees:.5f}.\n"
                f"Simulated net ${gross-fees:+.5f} before funding. No order sent."), False
