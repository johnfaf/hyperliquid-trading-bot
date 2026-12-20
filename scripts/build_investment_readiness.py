"""Publish a dated, aggregate-only readiness snapshot from verified research outputs."""
from argparse import ArgumentParser
from hashlib import sha256
from math import fsum, isclose
from pathlib import Path

from jinja2 import Environment, FileSystemLoader

from scripts.rehearse_investment_depth import run as rehearsal
from scripts.run_entry_validation import write
from scripts.run_exit_protection import historical_files
from scripts.run_investment_study import ROOT
from scripts.score_regime_sizes import INVESTMENT
from scripts.turnover_inputs import pinned
from src.backtest.portfolio_investment import ARMS, CONTROL, PRIMARY
from src.backtest.shared_portfolio import CAPITAL

BOOKS = "4b7c314d5c60e5587c54d26bf8aed872b0c36682fa5bb07812ebfaae4b31a883"
SIZES = "1e0ce6fb88870c94cfd5c69c991fb9c5001eb386ef33f668da94a436b0abbdf0"
TEMPLATES = ROOT / "src/ui/v2/templates"


def summary(path):
    legs = path["fills"]
    net = fsum(leg["net"] for leg in legs)
    if not isclose(CAPITAL + net - path["hosting"], path["balance"], abs_tol=1e-6):
        raise ValueError("unreconciled account")
    result = {k: path[k] for k in ("balance", "dd_pct", "cagr", "trades", "wins", "hosting")}
    result["expenses"] = fsum(t["fees"] + t["spread"] + t["slippage"] for t in legs)
    result["funding"] = -fsum(t["funding"] for t in legs)
    result["path"] = [[round(w["balance"], 2), round(w["dd_pct"], 4)] for w in path["weeks"]]
    return result


def gates(modes, stress, quotes):
    billed = modes["billed"]
    return {
        "annual": billed["cagr"] >= 20, "drawdown": billed["dd_pct"] < 10,
        "fees": modes["high_fee"]["cagr"] > 0,
        "stress": stress["dd_p95"] < 10,
        "depth": all(i["inside_model"] == i["pairs"] for i in quotes["instruments"].values()),
        # Research evidence can never grant operator permissions or claim live execution.
        "forward": None, "execution": None, "shutdown": None, "authorization": False,
    }


def build(folder):
    data = historical_files(folder / "run-v1", INVESTMENT)
    sizes = historical_files(folder / "size-v1", SIZES)
    for name, digest in sizes["protocol"]["sources"].items():
        pinned(ROOT / name, digest)
    if sizes["protocol"]["parent"] != INVESTMENT or sizes["protocol"]["arm"] != "asymmetric":
        raise ValueError("wrong allocation parent")
    quotes = rehearsal(folder / "books.json")
    if quotes["sha256"] != BOOKS:
        raise ValueError("book snapshot changed")
    report = {"id": "investment-readiness-v1", "live_approved": False, "orders_enabled": False,
              "capital": CAPITAL, "control": CONTROL, "primary": PRIMARY, "source": INVESTMENT,
              "depth": quotes, "forecast": data["decisions"]["validation"], "stress": data["bootstrap"],
              "gates": {}, "windows": {}, "sizes": {}}
    for arm in ARMS:
        report["gates"][arm] = gates(data["joined"]["results"][arm], data["bootstrap"][arm], quotes)
    for key in ("joined", "after_training", "earlier", "continuous", "2026", "mainnet"):
        window = data[key]["results"]
        dates = [w["week"][:10] for w in window[CONTROL]["billed"]["weeks"]]
        rows = {}
        for arm in ARMS:
            rows[arm] = {}
            for mode, path in window[arm].items():
                if [w["week"][:10] for w in path["weeks"]] != dates:
                    raise ValueError("misaligned weeks")
                rows[arm][mode] = summary(path)
        report["windows"][key] = {"dates": dates, "series": rows}
        if key in sizes:
            report["sizes"][key] = {
                arm: {mode: [p["balance"], p["cagr"], p["dd_pct"]] for mode, p in modes.items()}
                for arm, modes in sizes[key].items()}
    return report


def render(folder):
    report = build(folder)
    env = Environment(loader=FileSystemLoader(TEMPLATES), autoescape=True)
    html = env.get_template("investment.html").render(report=report, standalone=True).encode("utf-8")
    with (folder / "Readiness.html").open("xb") as file:
        file.write(html)
    print("Dashboard:", sha256(html).hexdigest())
    print("Aggregate:", write(folder / "investment.json", report))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    render(parser.parse_args().folder)
