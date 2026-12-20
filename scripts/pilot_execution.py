"""Bounded, single-attempt order adapter. No credentials or exchange calls in rehearsal."""
from dataclasses import asdict, dataclass
from decimal import Decimal, ROUND_CEILING, ROUND_DOWN
from hashlib import sha256
import json
from pathlib import Path
import sqlite3
from contextlib import closing
from time import sleep

from scripts.check_hyperliquid_execution import address, now, number, post
from scripts.mainnet_pilot import limits
from scripts.pilot_signals import STEP, window, monday
from src.learning import strategy_evidence
from src.trading.hyperliquid_order_recovery import recover_submissions
from src.trading.live_trader_signing import HyperliquidSigner, _hl_format_price, _hl_normalize_decimal
from src.trading.order_journal import OrderJournal, client_id

BUFFER = Decimal(".002")
FEE = Decimal(".00045")
STOP = Decimal(".02")
TTL = 90_000


class Blocked(ValueError):
    """Pre-signing refusal, safe to report to the operator."""


def encode(obj):
    return json.dumps(obj, allow_nan=False, sort_keys=True, separators=(",", ":"))


def digest(obj):
    return sha256(encode(obj).encode()).hexdigest()


@dataclass(frozen=True)
class Policy:
    account: str
    capital_usd: str
    entry_usd: str
    total_loss_usd: str
    coin: str = "ALL"
    agent: str = ""

    def __post_init__(self):
        if (address(self.account) != self.account or self.coin not in ("BTC", "ETH", "SOL", "ALL")
                or not 10 <= number(self.entry_usd) <= number(self.capital_usd)
                or not 0 < number(self.total_loss_usd) < number(self.capital_usd)):
            raise Blocked("Invalid pilot settings")

    def live_limits(self):
        raw = asdict(self)
        del raw["account"]
        return limits(raw)

    @property
    def rehearsal_cutoff(self):
        # Both existing pilot bounds are strict. Keep the requested outer limit too.
        cent = Decimal(".01")
        bound = min(number(self.entry_usd), number(self.capital_usd) / 10)
        return min(number(self.total_loss_usd), bound.quantize(cent, rounding=ROUND_CEILING) - cent)

    def conflicts(self):
        reasons = []
        if number(self.total_loss_usd) >= min(number(self.entry_usd), number(self.capital_usd) / 10):
            reasons.append(f"loss cutoff needs separate pilot approval (max ${self.rehearsal_cutoff})")
        if self.coin == "ALL":
            reasons.append("one live instrument required")
        if not self.agent:
            reasons.append("no approved agent")
        if strategy_evidence.live_entry_hold():
            reasons.append("strategy review pending")
        return reasons


def economics(policy, plan, asset, bid, ask, closing):
    index, decimals = asset
    if not 0 < bid < ask or ask / bid > 1 + BUFFER:
        raise Blocked("Spread outside pilot limits")
    if plan["side"] not in (-1, 1) or plan["coin"] not in ("BTC", "ETH", "SOL"):
        raise Blocked("Invalid direction")
    buy = (plan["side"] > 0) != bool(closing)
    px = _hl_format_price(ask * (1 + BUFFER) if buy else bid * (1 - BUFFER), decimals)
    if closing:
        qty = number(closing["qty"])
        stop = None
    else:
        cap = min(number(policy.entry_usd), number(policy.capital_usd) * number(plan["weight"]))
        ceiling = max(number(px), ask * (1 + BUFFER))
        qty = (cap / ceiling).quantize(Decimal(1).scaleb(-decimals), rounding=ROUND_DOWN)
        if qty * min(bid, number(px)) < 10 or qty * ceiling > cap:
            raise Blocked("Below venue minimum after rounding; size not increased")
        stop = _hl_format_price(number(px) * (1 - STOP * plan["side"]), decimals)
        if (buy and not 0 < number(stop) < bid) or (not buy and number(stop) <= ask):
            raise Blocked("Invalid protective price")
        if qty * (abs(number(px) - number(stop)) + 2 * FEE * ceiling) >= number(policy.total_loss_usd):
            raise Blocked("Planned stop and fees exceed loss budget")
    if qty <= 0 or number(px) <= 0:
        raise Blocked("Invalid price or size")
    return dict(asset=index, buy=buy, qty=_hl_normalize_decimal(qty), limit=px, stop=stop)


def quote(venue, policy, plan, *, live=False, closing=None, reason="directional"):
    coin = plan["coin"]
    if venue.network != "mainnet" or venue.user != policy.account or policy.coin not in ("ALL", coin):
        raise Blocked("Unexpected market or account")
    bid, ask = venue.book(coin)
    at = now()
    deadline = at + TTL
    if not closing:
        if not window(at) or plan["week"] != monday(at):
            raise Blocked("Entry window closed")
        deadline = min(deadline, plan["week"] + 2 * STEP + 120_000)
        if deadline - at < 15000:
            raise Blocked("Not enough time to review")
    return dict(plan=plan, reason=reason, live=live, policy=asdict(policy), issued=at, expires=deadline,
                bid=str(bid), ask=str(ask), parent=digest(closing) if closing else None,
                **economics(policy, plan, venue.assets[coin], bid, ask, closing))


def recheck(ticket, policy, venue, active, live):
    plan = ticket["plan"]
    coin = plan["coin"]
    if (ticket["live"] is not live or ticket["policy"] != asdict(policy)
            or venue.network != "mainnet" or venue.user != policy.account
            or policy.coin not in ("ALL", coin) or ticket["parent"] != (digest(active) if active else None)
            or (active and plan != active["plan"])):
        raise Blocked("Account, mode or position changed")
    expected = economics(policy, plan, venue.assets[coin], number(ticket["bid"]), number(ticket["ask"]), active)
    if any(ticket[k] != v for k, v in expected.items()):
        raise Blocked("Order details changed")
    bid, ask = venue.book(coin)
    px = number(ticket["limit"])
    if (ask / bid > 1 + BUFFER or (ask > px if ticket["buy"] else bid < px)
            or abs(ask / number(ticket["ask"]) - 1) > BUFFER
            or abs(bid / number(ticket["bid"]) - 1) > BUFFER):
        raise Blocked("Quote moved; approval void")
    if not active:
        cap = min(number(policy.entry_usd), number(policy.capital_usd) * number(plan["weight"]))
        if number(ticket["qty"]) * ask > cap or number(ticket["qty"]) * bid < 10:
            raise Blocked("Current notional outside bounds")
        if monday(now()) != plan["week"] or not window(now()):
            raise Blocked("Entry window closed")
    if not ticket["issued"] <= now() < ticket["expires"] <= ticket["issued"] + TTL:
        raise Blocked("Expired; no order")
    return ask if ticket["buy"] else bid


def wire(t):
    """Only reconstruct an IOC and its explicitly approved reduce-only child."""
    if t.get("drill") or t.get("test"):
        raise Blocked("Practice cannot create an order")
    identity = digest(t)
    order = dict(a=t["asset"], b=t["buy"], p=t["limit"], s=t["qty"], r=bool(t["parent"]),
                 t={"limit": {"tif": "Ioc"}}, c="0x" + client_id(identity, "ioc"))
    orders = [order]
    if not t["parent"]:
        # Preserve the SDK's MessagePack field order for signing.
        trigger = dict(isMarket=True, triggerPx=t["stop"], tpsl="sl")
        orders.append(dict(a=t["asset"], b=not t["buy"], p=t["stop"], s=t["qty"], r=True,
                           t={"trigger": trigger}, c="0x" + client_id(identity, "stop")))
    return {"type": "order", "orders": orders, "grouping": "na" if t["parent"] else "normalTpsl"}


def guarded_file(path):
    info = path.lstat()
    if not path.is_file() or path.is_symlink() or info.st_uid != 0 or info.st_mode & 0o027:
        raise Blocked("Unsafe operator file")
    return path.read_text(encoding="ascii").strip()


class Mainnet:
    """One entry attempt per dedicated ledger. No fallback to a bot or master key."""

    def __init__(self, venue, policy, state, release, operator, bot):
        self.venue, self.policy, self.state = venue, policy, state
        self.release = Path(release)
        self.identity = dict(operator=operator, bot=bot, policy=asdict(policy))
        self.journal = OrderJournal(state / "orders.sqlite", policy.account)
        self.authorize(False)

    def authorize(self, closing):
        _, _, _, agent, coin = self.policy.live_limits()
        if (self.venue.network != "mainnet" or self.venue.user != self.policy.account
                or agent == self.venue.user or (self.state / "HALT").exists()):
            raise Blocked("Mainnet interlock")
        release = json.loads(guarded_file(self.release / "authorization.json"))
        expected = dict(**self.identity, strategy_review=True, execution_review=True,
                        one_attempt=True, expires=release["expires"])
        if encode(release) != encode(expected) or type(release["expires"]) is not int or now() >= release["expires"]:
            raise Blocked("Invalid or expired release")
        if not closing and strategy_evidence.live_entry_hold(pilot_binding=digest(release)):
            raise Blocked("Strategy approval missing")
        return agent, coin

    def preflight(self, active):
        agent, coin = self.authorize(bool(active))
        v = self.venue
        if agent not in v.agents() or v.account("userRole")["role"] != "user":
            raise Blocked("Account or agent not verified")
        if active:
            if self.monitor(active) != "protected":
                raise Blocked("No verified position")
            return
        if self.journal.orders() or self.journal.pause_reason():
            raise Blocked("Single attempt consumed or paused")
        if v.positions()[0] or v.account("openOrders") != [] or v.account("frontendOpenOrders") != []:
            raise Blocked("Account must be flat")
        capital, _, loss, _, _ = self.policy.live_limits()
        state = v.account("clearinghouseState")
        value = number(state["marginSummary"]["accountValue"])
        if (not -1000 <= now() - state["time"] <= 10000 or state["assetPositions"] != []
                or value <= capital - loss or value > capital or number(state["withdrawable"]) < capital):
            raise Blocked("Dedicated capital or loss limit mismatch")
        if not 0 <= number(v.account("userFees")["userCrossRate"]) <= FEE:
            raise Blocked("Fees outside model")
        leverage = v.account("activeAssetData", coin=coin)["leverage"]
        if leverage["type"] != "isolated" or number(leverage["value"]) != 1:
            raise Blocked("Requires isolated 1x; leverage never changed automatically")

    def monitor(self, entry):
        """Require a full-sized, owned, open stop. Never assume protection after a partial."""
        v = self.venue
        coin, qty = entry["plan"]["coin"], number(entry["qty"])
        expected = {coin: qty if entry["buy"] else -qty}
        cid = wire(entry)["orders"][1]["c"]
        state = v.account("orderStatus", oid=cid)
        report = state["order"]
        order = report["order"]
        positions, _ = v.positions()
        if state["status"] != "order" or order["cloid"] != cid or order["coin"] != coin:
            raise RuntimeError("stop identity mismatch")
        if not positions and report["status"] == "filled" and v.account("frontendOpenOrders") == []:
            self.journal.observe(cid, "unknown")
            self.recover()
            if self.journal.status(cid) == "filled" and not self.journal.inventory():
                return "stopped"
        resting = v.account("frontendOpenOrders")
        if (positions != expected or self.journal.inventory() != expected or report["status"] != "open"
                or order["side"] != ("A" if entry["buy"] else "B") or order["reduceOnly"] is not True
                or order["isTrigger"] is not True or order["orderType"] != "Stop Market"
                or number(order["triggerPx"]) != number(entry["stop"]) or number(order["sz"]) != qty
                or len(resting) != 1 or resting[0]["oid"] != order["oid"]):
            raise RuntimeError("unverified protection")
        self.journal.observe(cid, "accepted", str(order["oid"]))
        return "protected"

    def recover(self):
        recover_submissions(self.journal, lambda cid: self.venue.account("orderStatus", oid=cid),
                            lambda: self.venue.account("userFills"))

    def check_claim(self, ref, ticket):
        if ticket["live"] is not True or ticket.get("test") or ticket.get("drill") or ticket["policy"] != asdict(self.policy):
            raise Blocked("Not a live proposal")
        uri = (self.state / "approvals.sqlite").resolve().as_uri() + "?mode=ro"
        with closing(sqlite3.connect(uri, uri=True)) as db:
            row = db.execute("""SELECT 1 FROM tickets WHERE ref=? AND status='claimed'
                AND chat=? AND bot=? AND message>0 AND callback IS NOT NULL
                AND payload=? AND fingerprint=? AND expires=? AND expires>?""",
                (ref, self.identity["operator"], self.identity["bot"], encode(ticket),
                 digest(ticket), ticket["expires"], now())).fetchone()
        if not row:
            raise Blocked("No matching Telegram approval")

    def execute(self, ref, ticket, active):
        self.check_claim(ref, ticket)
        self.preflight(active)
        recheck(ticket, self.policy, self.venue, active, True)
        action = wire(ticket)
        cid = action["orders"][0]["c"]
        if not self.journal.reserve(cid, action, entry=not active, exclusive_entry=True):
            raise Blocked("Already reserved")
        if not active:
            stop = action["orders"][1]
            if not self.journal.reserve(stop["c"], stop, entry=False, purpose="stop"):
                raise Blocked("Stop already reserved")
        signer = HyperliquidSigner(guarded_file(self.release / "agent.key"))
        agent, coin = self.authorize(bool(active))
        self.check_claim(ref, ticket)
        if (address(signer.address) != agent or signer.SOURCE != "a" or signer.DOMAIN["chainId"] != 1337
                or ticket["plan"]["coin"] != coin):
            raise Blocked("Wrong agent or signing domain")
        nonce = now()
        expiry = min(ticket["expires"], nonce + 7000)
        if expiry - nonce < 2000:
            raise Blocked("Approval expired")
        signature = signer.sign_action(action, nonce, expires_after=expiry)
        self.authorize(bool(active))
        if now() >= expiry:
            raise Blocked("Approval expired")
        try:
            post("https://api.hyperliquid.xyz/exchange",
                 dict(action=action, nonce=nonce, signature=signature, expiresAfter=expiry))
        except Exception:
            self.journal.observe(cid, "unknown")
        # Lookup after every response, including timeout. Never resubmit.
        for _ in range(4):
            self.recover()
            if self.journal.status(cid) == "filled":
                if not active:
                    return self.monitor(ticket)
                if (not self.venue.positions()[0] and not self.journal.inventory()
                        and self.venue.account("frontendOpenOrders") == []):
                    return "closed"
            sleep(.5)
        raise RuntimeError("unresolved execution")
