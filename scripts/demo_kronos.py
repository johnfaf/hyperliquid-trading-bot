"""Reproduce the fixed four-window historical BTC forecast demonstration."""
from argparse import ArgumentParser
from datetime import UTC, datetime
from pathlib import Path

from scripts.record_kronos_shadow import LOOKBACK, PREDICT_BARS, predictor, verified_bundle
from scripts.run_hyperliquid_exit_replay import load_market
from src.backtest.candle_exit_replay import BAR_MS
from src.backtest.replay import network_sandbox
from src.learning.research_trials import canonical

SLOTS = tuple(datetime(2026,12,5,h,tzinfo=UTC) for h in (0,6,12,18))


def demo(bars, predict, slots=SLOTS):
    by_time = {b.t:b for b in bars}
    forecasts = []
    for slot in slots:
        stamp = int(slot.timestamp()*1000)
        history = [by_time[k] for k in range(stamp-LOOKBACK*BAR_MS,stamp,BAR_MS)]
        rows = tuple((b.t,b.open,b.high,b.low,b.close,b.volume) for b in history)
        forecasts.append((slot,stamp,history[-1].close,predict(rows)))
    result = []
    for slot,stamp,last,value in forecasts:
        actual = by_time[stamp+(PREDICT_BARS-1)*BAR_MS].close
        estimated_move, actual_move = (1e4*(p/last-1) for p in (value,actual))
        result.append({
            "as_of":slot.isoformat(),"last_close":last,"forecast_close":round(value,2),"actual_close":actual,
            "forecast_bps":round(estimated_move,2),"actual_bps":round(actual_move,2),
            "only_consider":"long" if estimated_move>10 else "short" if estimated_move< -10 else "neither",
        })
    return result


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("--market",type=Path,required=True)
    p.add_argument("--bundle",type=Path,required=True)
    p.add_argument("--bundle-sha256",required=True)
    args = p.parse_args()
    root = verified_bundle(args.bundle,args.bundle_sha256)
    bars = load_market(args.market.resolve(strict=True))[2]["BTC"][0]
    network_sandbox.engage(allow_loopback=False)
    try:
        result = demo(bars,predictor(root))
    finally:
        network_sandbox.disengage()
    print(canonical({"scope":"historical illustration, not a performance test","rows":result}))


if __name__=="__main__":
    main()
