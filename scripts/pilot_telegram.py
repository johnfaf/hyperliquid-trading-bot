"""Private Telegram callbacks and a single-use durable approval inbox."""
from datetime import datetime, timezone
import json
import re
import secrets
import sqlite3
from time import monotonic, sleep

import requests

from scripts.pilot_execution import digest, encode, number, now


def utc(ms):
    return datetime.fromtimestamp(ms / 1000, timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")


def card(t):
    if t.get("drill"):
        leg = "1/2 BUY" if t["buy"] else "2/2 SELL"
        constraint = "maximum buy" if t["buy"] else "minimum sell"
        prior = f"Simulated entry: ${t['entry_px']}\n" if t.get("parent") else ""
        return (f"PRACTICE ONLY | {leg} {t['coin']}\n"
                "Real Hyperliquid quotes. No orders or strategy signal.\n"
                f"Bid ${t['bid']} / ask ${t['ask']} at {utc(t['book_at'])}\n"
                f"{prior}{t['qty']} {t['coin']} | {constraint} ${t['limit']}\n"
                f"Notional at limit ${number(t['qty']) * number(t['limit']):.4f}\n"
                "Price rechecked on tap. Estimated fee 0.045% per side.\n"
                f"Expires {utc(t['expires'])}\nRef {digest(t)[:10]}")
    if t.get("test"):
        return ("BUTTON TEST | No orders\nCheck your approval buttons. This cannot place a trade."
                f"\nExpires {utc(t['expires'])}\nRef {digest(t)[:10]}")
    p, cfg = t["plan"], t["policy"]
    coin = p["coin"]
    mode = "LIVE | Hyperliquid mainnet" if t["live"] else "REHEARSAL | No orders"
    direction = "LONG" if p["side"] > 0 else "SHORT"
    action = "EXIT (reduce only)" if t["parent"] else "ENTER"
    trade = "BUY up to" if t["buy"] else "SELL at least"
    value = number(t["qty"]) * number(t["limit"])
    protection = ("Exit only. No reversal." if t["parent"] else
                  f"Also approve automatic reduce-only stop market at {t['stop']}. Stop can slip or fail.")
    return (f"{mode}\n{action} {coin} {direction} | {t['reason']}\n"
            f"Dynamic ETH | {p['votes']}/6 breadth | {p['weight']:.1%} model weight\n"
            f"Account {cfg['account'][:8]}...{cfg['account'][-6:]}\n"
            f"IOC {t['qty']} {coin} | {trade} {t['limit']} USD\n"
            f"Notional at limit ${value:.4f} | entry cap ${cfg['entry_usd']}\n"
            f"Bid {t['bid']} / ask {t['ask']} | fees and funding extra\n{protection}\n"
            f"Expires {utc(t['expires'])}\nRef {digest(t)[:10]}")


class TelegramFailure(RuntimeError):
    """Only fixed labels and numeric codes may reach the service log."""

    def __init__(self, method, reason, retry_after=0):
        super().__init__(f"Telegram operation failed: {method} {reason}")
        self.reason = reason
        self.retry_after = retry_after


class Telegram:
    def __init__(self, token, chat):
        if not re.fullmatch(r"[0-9]+:[A-Za-z0-9_-]+", token) or type(chat) is not int or chat <= 0:
            raise ValueError("private Telegram settings required")
        self._url = "https://api.telegram.org/bot" + token + "/"
        self.client = requests.Session()
        self.client.trust_env = False
        self.blocked_until = 0
        self.chat = chat
        bot = self.call("getMe")
        peer = self.call("getChat", chat_id=chat)
        if (not bot["is_bot"] or bot["id"] != int(token.split(":")[0])
                or peer["type"] != "private" or peer["id"] != chat or self.call("getWebhookInfo")["url"]):
            raise ValueError("private bot polling unavailable")
        self.bot = bot["id"]

    def call(self, method, **params):
        # Repeating a poll at the same committed offset is safe. Never retry a send.
        polling = method == "getUpdates"
        remaining = self.blocked_until - monotonic()
        if remaining > 0:
            raise TelegramFailure(method, "rate_limited", int(remaining) + 1)
        for attempt in range(2):
            delay = 0
            retryable = False
            try:
                res = self.client.post(self._url + method, json=params,
                                       timeout=(4, 14 if polling else 8), allow_redirects=False)
                code = res.status_code
                if code == 200 or code == 429:
                    data = res.json()
                    if code == 200 and data.get("ok") is True:
                        result = data["result"]
                        if not polling or isinstance(result, list):
                            return result
                        raise ValueError("bad batch")
                    if code == 429:
                        seconds = data.get("parameters", {}).get("retry_after")
                        delay = seconds if type(seconds) is int and seconds > 0 else 60
                        self.blocked_until = monotonic() + delay
                reason = f"http_{int(code)}"
                retryable = code == 408 or 500 <= code < 600
                if code in (401, 403, 409):
                    delay = 60
            except requests.exceptions.SSLError:
                reason = "tls"
            except requests.Timeout:
                reason, retryable = "timeout", True
            except requests.ConnectionError:
                reason, retryable = "connection", True
            except requests.RequestException:
                reason = "transport"
            except (ValueError, TypeError, KeyError, AttributeError):
                reason = "malformed_response"
            self.client.close()
            if not polling or attempt or not retryable:
                # Raise outside the handler: requests exceptions contain the secret URL.
                raise TelegramFailure(method, reason, delay)
            print("getUpdates", reason, "retrying same offset", flush=True)
            sleep(1)

    def send(self, text, **kwargs):
        return self.call("sendMessage", chat_id=self.chat, text=text, protect_content=True, **kwargs)

    def private(self, sender, msg):
        return (sender.get("id") == self.chat and sender.get("is_bot") is False
                and msg.get("chat", {}).get("id") == self.chat
                and msg["chat"].get("type") == "private" and not msg.get("forward_origin")
                and not msg.get("via_bot") and not msg.get("sender_chat"))

    def original(self, msg, text):
        author = msg.get("from", {})
        return (author.get("id") == self.bot and author.get("is_bot") is True
                and msg.get("text") == text and msg.get("chat", {}).get("id") == self.chat
                and msg["chat"].get("type") == "private" and msg.get("message_id", 0) > 0)


class Inbox:
    def __init__(self, path, telegram):
        self.tg = telegram
        self.db = sqlite3.connect(path, timeout=5)
        self.db.row_factory = sqlite3.Row
        self.db.executescript("""
            PRAGMA synchronous=FULL;
            CREATE TABLE IF NOT EXISTS tickets (
                ref TEXT PRIMARY KEY, signal TEXT UNIQUE NOT NULL, payload TEXT NOT NULL,
                fingerprint TEXT NOT NULL, expires INTEGER NOT NULL, bot INTEGER, chat INTEGER,
                message INTEGER, status TEXT NOT NULL, updated INTEGER, callback TEXT UNIQUE
            );
            CREATE TABLE IF NOT EXISTS settings (name TEXT PRIMARY KEY, value TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS events (at INTEGER, ref TEXT, event TEXT);
        """)

    def save(self, name, value):
        self.db.execute("INSERT OR REPLACE INTO settings VALUES (?,?)", (name, encode(value)))

    def get(self, name, default=None):
        row = self.db.execute("SELECT value FROM settings WHERE name=?", (name,)).fetchone()
        return json.loads(row[0]) if row else default

    def event(self, ref, status):
        self.db.execute("INSERT INTO events VALUES (?,?,?)", (now(), ref, status))

    def propose(self, signal, ticket):
        ref = secrets.token_hex(16)
        with self.db as db:
            inserted = db.execute("""INSERT OR IGNORE INTO tickets
                (ref,signal,payload,fingerprint,expires,bot,chat,status,updated)
                VALUES (?,?,?,?,?,?,?,'sending',?)""",
                (ref, signal, encode(ticket), digest(ticket), ticket["expires"], self.tg.bot, self.tg.chat, now()))
            if not inserted.rowcount:
                return False
            self.event(ref, "sending")
        label = "Approve" if ticket["live"] else "Test approve"
        if ticket.get("drill"):
            label = "Simulate entry" if ticket["buy"] else "Simulate exit"
        buttons = [[{"text": label, "callback_data": "hl:" + ref + ":yes"},
                    {"text": "Reject", "callback_data": "hl:" + ref + ":no"}]]
        body = card(ticket)
        msg = self.tg.send(body, reply_markup={"inline_keyboard": buttons})
        if not self.tg.original(msg, body):
            raise RuntimeError("Telegram did not confirm proposal")
        with self.db as db:
            db.execute("UPDATE tickets SET message=?, status='pending',updated=? WHERE ref=? AND status='sending'",
                       (msg["message_id"], now(), ref))
            self.event(ref, "pending")
        return True

    def claim(self, query):
        msg = query.get("message", {})
        match = re.fullmatch(r"hl:([a-f0-9]{32}):(yes|no)", query.get("data", ""))
        if (not match or not query.get("id") or not self.tg.private(query.get("from", {}), msg)
                or query.get("inline_message_id")):
            return None
        ref, decision = match.groups()
        with self.db as db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute("""SELECT * FROM tickets WHERE ref=? AND bot=? AND chat=? AND message=?
                                AND status='pending'""", (ref, self.tg.bot, self.tg.chat, msg.get("message_id"))).fetchone()
            if not row:
                return None
            ticket = json.loads(row["payload"])
            if (row["fingerprint"] != digest(ticket) or row["expires"] != ticket["expires"]
                    or not self.tg.original(msg, card(ticket))):
                return None
            status = "claimed" if decision == "yes" else "rejected"
            if not ticket["issued"] <= now() < ticket["expires"]:
                status = "expired"
            db.execute("UPDATE tickets SET status=?,updated=?,callback=? WHERE ref=?",
                       (status, now(), query["id"], ref))
            self.event(ref, status)
            return ref, ticket, status

    def finish(self, ref, status, *, receipt=None, **changes):
        with self.db as db:
            if db.execute("UPDATE tickets SET status=?,updated=? WHERE ref=? AND status='claimed'",
                          (status, now(), ref)).rowcount != 1:
                raise RuntimeError("unclaimed ticket")
            for name, value in changes.items():
                self.save(name, value)
            self.event(ref, status)
            if receipt is not None:
                self.event(ref, encode(receipt))

    def edit(self, message, body):
        try:
            self.tg.call("editMessageText", chat_id=self.tg.chat, message_id=message, text=body,
                         reply_markup={"inline_keyboard": []})
        except RuntimeError:
            self.tg.send(body)

    def expire(self, force=False):
        with self.db as db:
            rows = db.execute("""UPDATE tickets SET status='expired',updated=?
                WHERE status='pending' AND (expires<=? OR ?) RETURNING ref,payload,message,chat,bot""",
                              (now(), now(), force)).fetchall()
            for row in rows:
                self.event(row["ref"], "expired")
        for row in rows:
            if row["chat"] == self.tg.chat and row["bot"] == self.tg.bot:
                t = json.loads(row["payload"])
                warning = " Position may still be open. Check venue." if t.get("parent") else ""
                if t.get("drill"):
                    warning = " Use /pilot_drill for a fresh practice card."
                self.edit(row["message"], card(t) + "\nExpired. No order sent." + warning)
