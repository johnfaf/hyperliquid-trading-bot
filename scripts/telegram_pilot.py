"""VPS-only, private Telegram supervision. Defaults to unsigned rehearsal."""
from argparse import ArgumentParser
from dataclasses import asdict
import json
import os
from pathlib import Path
from time import sleep

from scripts.check_hyperliquid_execution import Venue, address, now, number
from scripts.mainnet_pilot import halt
from scripts.pilot_execution import Blocked, Mainnet, Policy, digest, quote, recheck
from scripts.pilot_signals import candidates, follow, monday, window
from scripts.pilot_telegram import Inbox, Telegram, card


class Worker:
    def __init__(self, state, tg, venue, policy, release=None):
        self.state, self.tg, self.venue, self.policy = state, tg, venue, policy
        self.box = Inbox(state / "approvals.sqlite", tg)
        self.live = release is not None
        self.broker = Mainnet(venue, policy, state, release, tg.chat, tg.bot) if self.live else None
        identity = digest([self.live, tg.chat, tg.bot, asdict(policy)])
        if self.box.get("identity", identity) != identity:
            raise Blocked("State belongs to a different mode, operator or policy")
        with self.box.db as db:
            self.box.save("identity", identity)
            db.execute("UPDATE tickets SET status='abandoned' WHERE status='sending'")
            lost = db.execute("UPDATE tickets SET status='interrupted' WHERE status='claimed'").rowcount
            if lost:
                halt(state)
                self.box.save("incident", True)
        if self.box.get("incident"):
            self.alert()

    @property
    def halted(self):
        return (self.state / "HALT").exists()

    def alert(self):
        self.tg.send("PILOT HALTED | Execution or protection unverified. Inspect positions, fills and stops "
                     "directly on Hyperliquid now. No automatic retry or cancellation.")
        with self.box.db:
            self.box.save("incident", False)

    def freeze(self):
        halt(self.state)
        with self.box.db:
            self.box.save("incident", True)
            self.box.event(None, "halted")
        self.alert()

    def status(self):
        p = self.policy
        mode = "LIVE" if self.live else "REHEARSAL | No orders"
        active = self.box.get("active")
        position = active["plan"]["coin"] if active else "none tracked"
        flags = "; ".join(p.conflicts()) if not self.live else ""
        return (f"{mode} | {'HALTED' if self.halted else 'monitoring'}\n"
                f"Capital ${p.capital_usd} | max entry ${p.entry_usd} | requested loss cutoff ${p.total_loss_usd}\n"
                f"Market: {p.coin} | position: {position}\n"
                f"Last scan: {self.box.get('scan', 'awaiting Monday 00:10 UTC')}\n"
                + (f"Live blocked: {flags or 'no release'}" if not self.live else "Single attempt only."))

    def test(self, key):
        at = now()
        self.box.propose("test:" + str(key), dict(test=True, live=False, issued=at, expires=at + 300_000))

    def callback(self, query):
        result = self.box.claim(query)
        try:
            self.tg.call("answerCallbackQuery", callback_query_id=query["id"],
                         text="Checking decision" if result else "Not valid or already handled")
        except RuntimeError:
            pass
        if not result:
            return
        ref, t, status = result
        if status == "claimed":
            if t.get("test"):
                self.box.finish(ref, "tested")
                outcome = "Button check passed. No order sent."
            else:
                outcome = self.approved(ref, t)
        else:
            outcome = status.capitalize() + ". No order sent."
        if t.get("parent") and self.box.get("active"):
            outcome += " Position still tracked. Check venue or request /pilot_exit."
        self.box.edit(query["message"]["message_id"], card(t) + "\n" + outcome)

    def approved(self, ref, t):
        active = self.box.get("active")
        try:
            if self.halted or self.box.get("incident"):
                raise Blocked("Pilot halted")
            if self.live:
                status = self.broker.execute(ref, t, active)
                outcome = "Mainnet reconciled: " + status
            else:
                recheck(t, self.policy, self.venue, active, False)
                status = "simulated_close" if active else "simulated_entry"
                outcome = "Rehearsal accepted. No order sent."
            holding = status in ("simulated_entry", "protected")
            self.box.finish(ref, status, active=t if holding else None, trail={}, last_monitor=0)
            return outcome
        except Blocked as exc:
            self.box.finish(ref, "blocked")
            return "Blocked: " + str(exc)
        except Exception:
            if self.live:
                self.freeze()
            self.box.finish(ref, "unverified")
            return "Unverified. Check the venue immediately." if self.live else "Data unavailable. No order sent."

    def propose_exit(self, active, reason, key):
        if self.halted or not active:
            self.tg.send("Pilot halted or no tracked position. Check venue directly.")
            return
        if self.broker:
            self.broker.preflight(active)
        ticket = quote(self.venue, self.policy, active["plan"], live=self.live, closing=active, reason=reason)
        self.box.propose("exit:" + digest(active) + ":" + str(key), ticket)

    def command(self, update):
        msg = update.get("message", {})
        if not self.tg.private(msg.get("from", {}), msg):
            return None
        return msg.get("text")

    def poll(self):
        batch = self.tg.call("getUpdates", offset=self.box.get("offset", 0), timeout=4,
                             allowed_updates=["callback_query", "message"])
        # A halt received in the same batch wins, regardless of callback order.
        if any(self.command(u) == "/pilot_halt" for u in batch):
            halt(self.state)
        for update in batch:
            key = update["update_id"]
            try:
                command = self.command(update)
                if command == "/pilot_halt":
                    self.box.expire(force=True)
                    self.tg.send("Pilot halted. No orders cancelled or positions closed. Check venue directly.")
                elif command == "/pilot_status":
                    self.tg.send(self.status())
                elif command == "/pilot_test":
                    self.test(key)
                elif command == "/pilot_exit":
                    self.propose_exit(self.box.get("active"), "operator exit", key)
                elif "callback_query" in update:
                    self.callback(update["callback_query"])
            except Exception:
                if self.live:
                    self.freeze()
                raise
            finally:
                # Never let one malformed update keep later halts behind it.
                with self.box.db:
                    self.box.save("offset", key + 1)
        (self.state / "last-poll").touch(mode=0o600)

    def scan(self, week):
        options = [p for p in candidates(week) if self.policy.coin in ("ALL", p["coin"])]
        decisions = []
        if self.broker:
            self.broker.preflight(None)
        for p in options:
            try:
                t = quote(self.venue, self.policy, p, live=self.live)
                self.box.propose(f"entry:{week}:{p['coin']}", t)
                decisions.append(p["coin"] + " proposed")
            except Blocked as exc:
                decisions.append(p["coin"] + ": " + str(exc))
        result = "; ".join(decisions) or "no qualifying directional setup"
        with self.box.db:
            self.box.save("scan", result)
            self.box.save("week", week)
            self.box.event(None, result)
        if not any(item.endswith(" proposed") for item in decisions):
            self.tg.send(self.status())

    def monitor(self, active, instant):
        if self.broker:
            stopped = self.broker.monitor(active) == "stopped"
        else:
            b, a = self.venue.book(active["plan"]["coin"])
            stopped = b <= number(active["stop"]) if active["buy"] else a >= number(active["stop"])
        if stopped:
            with self.box.db:
                self.box.save("active", None)
                self.box.event(None, "stop observed")
            self.tg.send("Mainnet stop filled and flat." if self.live else "Rehearsal stop observed. No orders.")
            return
        with self.box.db:
            self.box.save("last_monitor", instant)
        if self.halted:
            return
        progress = follow(active["plan"], self.box.get("trail", {}), instant)
        if progress.get("due", instant + 1) <= instant and not progress.get("sent"):
            self.propose_exit(active, progress["reason"], "model")
            progress["sent"] = True
        with self.box.db:
            self.box.save("trail", progress)

    def tick(self):
        self.box.expire(force=self.halted)
        if self.box.get("incident"):
            self.alert()
        active, instant = self.box.get("active"), now()
        if active and instant - self.box.get("last_monitor", 0) >= 15000:
            try:
                self.monitor(active, instant)
            except Exception:
                if self.live and not self.halted:
                    self.freeze()
                raise
        if (not active and not self.halted and window(instant) and self.box.get("week") != monday(instant)
                and not (self.broker and self.broker.journal.orders())):
            self.scan(monday(instant))

    def run(self):
        while True:
            for operation in (self.poll, self.tick):
                try:
                    operation()
                except Exception as exc:
                    print(operation.__name__, type(exc).__name__, flush=True)
                    if self.live and not self.halted:
                        halt(self.state)
                        with self.box.db:
                            self.box.save("incident", True)
                    sleep(5)


def main():
    import fcntl
    os.umask(0o077)
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--state", type=Path, required=True)
    parser.add_argument("--live-release", type=Path)
    parser.add_argument("--test-once", action="store_true")
    args = parser.parse_args()
    args.state.mkdir(mode=0o700, parents=True, exist_ok=True)
    with (args.state / "worker.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        (args.state / "last-poll").unlink(missing_ok=True)
        cfg = json.loads(args.config.read_bytes())
        tg = Telegram(cfg["token"], cfg["chat"])
        policy = Policy(**cfg["policy"])
        venue = Venue("mainnet", address(policy.account))
        worker = Worker(args.state, tg, venue, policy, args.live_release)
        print("Supervision ready:", "live" if worker.live else "rehearsal", flush=True)
        if args.test_once:
            worker.test("onboarding")
        worker.run()


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        raise SystemExit("Pilot stopped: " + type(exc).__name__) from None
