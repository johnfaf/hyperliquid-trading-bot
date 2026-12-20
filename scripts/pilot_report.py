"""Private performance summaries. No credentials, account identifiers or action buttons."""
from collections import Counter
from contextlib import closing
import json
from pathlib import Path
from statistics import median

from scripts.check_hyperliquid_execution import now, number
from scripts.pilot_costs import valuation
from scripts.pilot_execution import FEE, digest
from scripts.pilot_lab import read_only
from scripts.pilot_telegram import utc


def timing(ticket, price, accepted):
    side = 1 if ticket["buy"] else -1
    quote = number(ticket["ask" if side == 1 else "bid"])
    # Positive means the rechecked fill was cheaper after fees than the displayed quote.
    change = (quote - number(price)) * number(ticket["qty"]) * (side + FEE)
    return dict(kind="tap", delay_ms=accepted - ticket["issued"], quote=str(quote), price=str(price),
                impact=str(change), coin=ticket.get("coin") or ticket["plan"]["coin"],
                leg="exit" if ticket["parent"] else "entry")


def report(state):
    state = Path(state)
    with closing(read_only(state / "approvals.sqlite")) as db:
        tickets = {r["ref"]: r for r in db.execute("SELECT ref,status,payload,fingerprint FROM tickets")}
        receipts = db.execute("SELECT ref,event FROM events WHERE substr(event,1,1)='{' ORDER BY rowid").fetchall()
        gaps = db.execute("SELECT count(*) FROM forward_weeks WHERE status='gap'").fetchone()[0]
        weeks = db.execute("SELECT count(*) FROM forward_weeks").fetchone()[0]
    decisions = {t["fingerprint"]: t["status"] for t in tickets.values()}
    taps, practice = [], []
    for ref, raw in receipts:
        rec = json.loads(raw)
        if rec.get("kind") == "tap":
            taps.append(rec)
        elif "entry" in rec and "exit" in rec and "net" in rec:
            for key in ("entry", "exit"):
                leg = rec[key]
                t = json.loads(tickets[leg["ref"]]["payload"])
                if t.get("drill"):
                    practice.append(timing(t, leg["price"], leg["accepted_at"]))
    results = []
    path = state / "execution-study.sqlite"
    if path.is_file():
        with closing(read_only(path)) as db:
            for week, coin, identity, selected, status, raw in db.execute("SELECT * FROM legs ORDER BY week DESC,coin"):
                a = json.loads(raw)
                results.append(dict(week=utc(week), coin=coin, side=a["plan"]["side"], status=status,
                                    decision=decisions.get(identity, "not_offered"), selected=bool(selected),
                                    screen=a["screen"], maker=a["maker"], taker=a.get("taker"),
                                    post_first=a.get("post_first"), filtered=a.get("filtered")))
    done = [r for r in results if r["status"] == "closed"]

    def totals(rows):
        return dict(n=len(rows), **{key: str(sum((number(r[key]) for r in rows), number(0)))
                                    for key in ("taker", "post_first", "filtered")})

    outcomes = {s: totals([r for r in done if r["decision"] == s])
                for s in ("simulated_entry", "rejected", "expired", "blocked", "not_offered")}
    return dict(generated=utc(now()), weeks=weeks, gaps=gaps, rows=results, all=totals(done),
                selected=totals([r for r in done if r["selected"]]), outcomes=outcomes, taps=taps, practice=practice)


def delays(rows):
    if not rows:
        return "No paired approvals"
    impact = sum(number(t["impact"]) for t in rows)
    wait = median(t["delay_ms"] for t in rows) / 1000
    return f"{len(rows)} taps | median {wait:.1f}s | vs displayed ${impact:+.5f}"


def dashboard(data):
    samples, results = data["rows"], data["outcomes"]
    counts = Counter(row["decision"] for row in samples)
    lines = ["FORWARD | Rehearsal only", data["generated"],
             f"{data['weeks']} scans | {len(samples)} eligible signals | {data['gaps']} scan gaps",
             f"Observation gaps: {sum(r['status'] == 'gap' for r in samples)}",
             "", "Same model exit | hypothetical after costs"]
    for key, label in (("simulated_entry", "Approved"), ("rejected", "Rejected"), ("expired", "Expired"),
                       ("blocked", "Blocked"), ("not_offered", "Not offered")):
        result = results[key]
        net = f"${number(result['taker']):+.4f}" if result["n"] else "not settled"
        lines.append(f"{label}: {counts[key]} | {result['n']} closed | {net}")
    a = data["selected"]
    lines.extend(["", f"One-slot comparison | {a['n']} closed"])
    if a["n"]:
        lines.extend(f"{title}: ${number(a[key]):+.4f}" for key, title in
                     (("taker", "Taker"), ("post_first", "Maker first"), ("filtered", "Cost screened")))
    if samples:
        lines.append(f"Screen passed {sum(r['screen']['eligible'] for r in samples)}/{len(samples)} signals")
        for r in samples[:3]:
            gate = "pass" if r["screen"]["eligible"] else "skip"
            lines.append(f"{r['coin']} | {r['decision']} | maker {r['maker']} | screen {gate}")
    lines.extend(["", "Strategy delay", delays(data["taps"]), "", "Practice only (excluded)", delays(data["practice"])])
    return "\n".join(lines)


def position(entry, origin, bid, ask, practice=False):
    if practice:
        coin, side, price = entry["coin"], 1, entry["price"]
        stop = "None (practice)"
    else:
        if not origin or origin.get("ticket") != digest(entry):
            return "Entry price unverified. Inspect the position manually."
        coin, side, price = entry["plan"]["coin"], entry["plan"]["side"], origin["price"]
        stop = "$" + entry["stop"] + " (simulated)"
    mark = bid if side > 0 else ask
    val = valuation(price, mark, entry["qty"], side)
    label = "PRACTICE" if practice else "REHEARSAL"
    direction = "LONG" if side > 0 else "SHORT"
    return (f"{label} | {coin} {direction} | {entry['qty']}\n"
            f"Entry ${price} | close quote ${mark}\n"
            f"Gross ${val['gross']:+.5f} | closing fee ${val['exit_fee']:.5f}\n"
            f"Net after both fees ${val['net']:+.5f} before funding\n"
            f"Break-even ${val['even']:.5f} | stop {stop}\n{utc(now())}")


def positions(worker):
    if worker.live:
        return "Rehearsal estimates unavailable in live mode. Check the venue directly."
    box = worker.box
    active, practice = box.get("active"), box.get("practice")
    parts = []
    for entry, example in ((active, False), (practice, True)):
        if not entry:
            continue
        coin = entry["coin"] if example else entry["plan"]["coin"]
        bid, ask = worker.venue.book(coin)
        parts.append(position(entry, box.get("entry_mark"), bid, ask, example))
    return "\n\n".join(parts) or "No open rehearsal or practice position."


def monitor(worker):
    # One editable message per position set; never edit the approval cards.
    box = worker.box
    a, p = box.get("active"), box.get("practice")
    last = box.get("position_message") or {}
    if not a and not p and not last:
        return
    key = digest([a, p])
    if last.get("key") == key and now() - last["at"] < 60000:
        return
    if now() - box.get("position_attempt", 0) < 30000 and (a or p):
        return
    if p and not a and now() - p["accepted_at"] >= 600000:
        # An abandoned drill should not generate perpetual quote traffic.
        if not last:
            return
        body = "Practice quote updates paused. /pilot_position refreshes the estimate."
        a = p = None
    else:
        body = positions(worker)
    with box.db:
        box.save("position_attempt", now())
    if last:
        worker.tg.call("editMessageText", chat_id=worker.tg.chat, message_id=last["message"], text=body)
        message = last["message"]
    elif a or p:
        message = worker.tg.send(body)["message_id"]
    with box.db:
        box.save("position_message", dict(message=message, at=now(), key=key) if a or p else None)
