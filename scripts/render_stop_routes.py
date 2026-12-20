"""Build a portable comparison from verified replay outputs."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path

from scripts.replay_stop_routes import PIN, ROUTES, STOPS


def render(folder, target):
    data = json.loads((folder / "summary.json").read_bytes())
    if data["archive"] != PIN or data["orders_enabled"] is not False:
        raise ValueError("wrong source")
    arms = {s + ":" + r for s in STOPS for r in ROUTES}
    for name in ("pilot", "shared"):
        source = data[name]
        trace = (folder / (name + "-trades.json")).read_bytes()
        if sha256(trace).hexdigest() != source["trace_sha256"]:
            raise ValueError("trace mismatch")
        for view in ("all", "earlier", "2026", "strict", "low_slip"):
            if set(source[view]) != arms:
                raise ValueError("incomplete results")
            for row in source[view].values():
                if abs(row["net"] - row["gross"] + row["fees"] + row["funding"]) > 1e-6:
                    raise ValueError("cash mismatch")
    payload = json.dumps(data, allow_nan=False, separators=(",", ":")).replace("<", r"\u003c")
    page = Path(__file__).with_name("stop_routes.html").read_text(encoding="utf8")
    with target.open("x", encoding="utf8") as out:
        out.write(page.replace("__STUDY__", payload))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("target", type=Path)
    args = parser.parse_args()
    render(args.folder, args.target)
