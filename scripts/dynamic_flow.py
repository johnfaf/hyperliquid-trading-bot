"""Re-read the last five completed minutes per hour from pinned USD-M archives."""
from math import fsum

from scripts.pressure_bars import rows
from scripts.replay_market_selector import read
from scripts.replay_shared_sma import HOUR, STEP
from scripts.turnover_inputs import pinned
from src.backtest.dynamic_allocation import pressure

SOURCES = {
    "direction-pair/earlier/earlier.json": "05d72e72643942130aeaca8164a0940ccf3d4582e1f3c7348de6927d62817071",
    "btc-entry-validation/data/archives.json": "3b4812775b0452e2be1611e0501d17c5c9869f4b5e79cb68c57fce15daa8899e",
    "exit-protection/sol/complete.json": "1298bf0356e6dc02c4f29ff6caa1cf0a77379356717104273d7c042ac88c9054",
}


def groups(items, step):
    group = []
    for row in items:
        at = int(row[0])
        if at % HOUR < HOUR - STEP:
            continue
        if at % HOUR != HOUR-STEP+len(group)*step or int(row[6]) != at+step-1:
            raise ValueError("noncontiguous volume group")
        total, buy = float(row[7]), float(row[10])
        if not 0 <= buy <= total:
            raise ValueError("invalid taker imbalance")
        group.append((at, buy, total-buy))
        if len(group) == STEP // step:
            if group[0][0] + STEP != at+step:
                raise ValueError("split volume group")
            yield at+step, pressure(fsum(b for _, b, _ in group), fsum(s for _, _, s in group))
            group = []
    if group:
        raise ValueError("partial five-minute flow")


def load(base):
    result = {}
    for relative, digest in SOURCES.items():
        path = base / relative
        for name, pin in read(path, digest).items():
            if "-5m-" not in name and "-1m-" not in name:
                continue
            coin = name.split("USDT-")[0]
            step = STEP if "-5m-" in name else 60000
            for t, value in groups(rows(pinned(path.parent / name, pin), name), step):
                key = t, coin
                if key in result and abs(result[key]["usd"]-value["usd"]) > .01:
                    raise ValueError("volume overlap mismatch")
                result[key] = value
    return result
