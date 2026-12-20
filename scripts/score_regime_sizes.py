"""Post-hoc sensitivity only: identical decisions, less capital at risk, same monthly bill."""
from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path

from scripts.run_entry_validation import write
from scripts.run_exit_protection import historical_files
from scripts.run_portfolio_regime import COSTS, ROOT, WINDOWS, history, month
from scripts.run_portfolio_walk import verify
from scripts.turnover_inputs import pinned
from src.backtest.portfolio_paths import replay
from src.backtest.portfolio_regime import RegimeWeek, WEEK
from src.backtest.portfolio_selection import Order

PARENT = "e689744b8c8fba88674b27fbaa08cee4302007cac2d12db516d3ab1ad9e355f9"
INVESTMENT = "c87f1ba4048da51b0ab80e66e1bc4a6d5683d45724363b12a225cf7d21533329"
SIZES = (100, 75, 50, 25, 20)


def run(base, parent, out, investment=False):
    parent_pin = INVESTMENT if investment else PARENT
    arm = "asymmetric" if investment else "eth"
    old = historical_files(parent, parent_pin)
    name = "scripts/score_regime_sizes.py"
    sources = {**old["protocol"]["sources"], name: sha256((ROOT / name).read_bytes()).hexdigest()}
    for path, digest in sources.items():
        pinned(ROOT / path, digest)
    out.mkdir(parents=True, exist_ok=False)
    policy = {"parent": parent_pin, "sources": sources,
              "exploratory": True, "arm": arm, "sizes": SIZES}
    hashes = {"protocol": write(out / "protocol.json", policy)}
    tapes = history(base)
    legs = {int(w): [Order(*p) for p in row["legs"][arm]] for w, row in old["decisions"]["weeks"].items()}
    for key in ("joined", "after_training", "2026"):
        left, right = WINDOWS[key]
        start, end = month(left), month(right)
        results = {}
        for label, (mode, fee) in COSTS.items():
            markets = {w: RegimeWeek(w, *tapes, fee=fee) for w in sorted(legs) if start <= w <= end - WEEK}
            for pct in SIZES:
                rows = [(w, market, [p._replace(weight=p.weight * (pct / 100)) for p in legs[w]])
                        for w, market in markets.items()]
                path = replay(rows, mode, start, end, right - left, True)
                if pct == 100:
                    ref = old[key]["results"][arm][label]
                    verify(path, {**ref, "drawdown_pct": ref["dd_pct"]})
                    continue
                results.setdefault(arm + str(pct), {})[label] = path
                if label == "billed":
                    print(key, pct, *(round(path[k], 2) for k in ("balance", "cagr", "dd_pct")), flush=True)
        hashes[key] = write(out / (key + ".json"), results)
    for path, digest in sources.items():
        pinned(ROOT / path, digest)
    print("Evidence:", write(out / "evidence.json", {"hashes": hashes, "live_approved": False,
                                                     "paper_approved": False}))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--investment", action="store_true", help="Score the frozen asymmetric study")
    for arg in ("base", "parent", "out"):
        parser.add_argument(arg, type=Path)
    run(**vars(parser.parse_args()))
