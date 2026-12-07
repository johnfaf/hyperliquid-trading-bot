"""Capture bounded BTC/ETH five-minute history from the public Hyperliquid API."""
from argparse import ArgumentParser
from datetime import UTC, datetime
from hashlib import sha256
from pathlib import Path

from scripts.fetch_hyperliquid_replay_market import INFO, post
from src.backtest.kronos_intrahour import ASSETS, BAR, DAY, LOOKBACK, PROTOCOL, valid_candle
from src.learning.research_trials import canonical

DAYS = 14


def collect(end, *, book=post, clock=lambda: datetime.now(UTC)):
    now = int(clock().timestamp()*1000)
    if type(end) is not int or end%DAY or not end<=now:
        raise ValueError("end must be a completed UTC midnight")
    start = end-DAYS*DAY
    first = start-LOOKBACK*BAR
    if now-first>=5000*BAR:
        raise ValueError("requested window exceeds rolling venue retention")
    assets = {}
    for coin in ASSETS:
        found = {}
        for left in range(first,end,480*BAR):
            right = min(left+480*BAR,end)
            candles = book({"type":"candleSnapshot","req":{"coin":coin,"interval":"5m",
                           "startTime":left,"endTime":right-1}})
            for candle in candles:
                at = candle["t"]
                if type(at) is not int or not left<=at<right:
                    continue
                values = tuple(float(candle[k]) for k in "ohlcv")
                if (at%BAR or candle["T"]!=at+BAR-1 or candle["s"]!=coin or candle["i"]!="5m"
                        or not valid_candle(values)):
                    raise ValueError(f"{coin} has invalid candle evidence")
                if at in found and found[at]!=values:
                    raise ValueError(f"{coin} has conflicting candles")
                found[at]=values
        expected = list(range(first,end,BAR))
        if sorted(found)!=expected:
            raise ValueError(f"{coin}: expected {len(expected)} candles, received {len(found)}; do not interpolate")
        assets[coin]=[[at,*found[at]] for at in expected]
    return {"format":PROTOCOL,"source":INFO,"captured_at":now,"start":start,"end":end,"assets":assets}


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("--end",type=lambda x:datetime.fromisoformat(x),required=True)
    p.add_argument("--out",type=Path,required=True)
    args = p.parse_args()
    if args.end.utcoffset() is None or args.end.utcoffset().total_seconds()!=0:
        p.error("use an explicit UTC midnight")
    data = (canonical(collect(int(args.end.timestamp()*1000)))+"\n").encode("ascii")
    with args.out.open("xb") as out:
        out.write(data)
    print(f"SHA-256: {sha256(data).hexdigest()}; {DAYS} completed days per asset")


if __name__=="__main__":
    main()
