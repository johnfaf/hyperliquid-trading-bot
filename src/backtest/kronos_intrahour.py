"""Matched, research-only five-minute Kronos direction and volatility study."""
from collections import defaultdict
from math import isfinite
from statistics import median

from src.backtest.copy_forward import COSTS

BAR = 300_000
HOUR = BAR*12
DAY = HOUR*24
LOOKBACK = 100
PATHS = 12
STEPS = 6
ASSETS = ("BTC","ETH")
SLEEVE = 75.
SPREAD = {"base":3, "stress":6}
REQUIRED_BPS = 2*(sum(COSTS["stress"])+SPREAD["stress"])
PROTOCOL = "kronos-intrahour-five-minute-v1"
MODELS = ("mini","small")
HISTORICAL_HOURS = (0,6,12,18)


def _positive(n):
    return type(n) in (int,float) and isfinite(n) and n>0


def valid_candle(values):
    if len(values)!=5 or any(type(n) not in (int,float) or not isfinite(n) for n in values):
        return False
    open_price, high, low, close, volume = values
    return 0<low<=min(open_price,close)<=max(open_price,close)<=high and volume>=0


def _move(end, start):
    return 10_000*(end/start-1)


def _range(rows, ref):
    return 10_000*(max(max(r[:4]) for r in rows)-min(min(r[:4]) for r in rows))/ref


def inputs(book, hour):
    """The signal and both models get exactly the same bars closed by :10."""
    through = hour+2*BAR
    history = tuple((t,*book[t]) for t in range(through-LOOKBACK*BAR,through,BAR))
    if len(history)!=LOOKBACK:
        raise ValueError("incomplete causal prefix")
    last = history[-1][4]
    trend = _move(last,history[-13][4])
    side = 1 if trend>0 else -1 if trend<0 else 0
    return history, {"side":side,"simple":side*_move(last,history[-2][4]),
                     "trailing_range":_range([r[1:] for r in history[-5:]],last)}


def summarize_paths(paths):
    """Measure modeled :15 to :40 returns, never :10 to :40 returns."""
    if len(paths)!=PATHS:
        raise ValueError("wrong forecast path count")
    moves, ranges = [], []
    for path in paths:
        if len(path)!=STEPS or any(len(row)!=4 or not all(_positive(x) for x in row) for row in path):
            raise ValueError("invalid forecast candle path")
        entry, leave = path[0][3],path[-1][3]
        moves.append(_move(leave,entry))
        ranges.append(_range(path[1:],entry))
    return {"moves":moves,"median_range":median(ranges)}


def settle_candles(book, hour, side):
    """Explicit candle-open proxy, not a quote, book depth or venue execution."""
    a,b = (book[hour+n*BAR][0] for n in (3,8))
    high_low = _range([book[hour+n*BAR] for n in range(3,8)],a)
    pnl = {}
    for name,(slip,fee) in COSTS.items():
        impact, rate = (slip+SPREAD[name])/10_000,float(fee)/10_000
        entry, leave = a*(1+side*impact),b*(1-side*impact)
        qty = SLEEVE/(entry*(1+rate))
        pnl[name] = qty*(side*(leave-entry)-(leave+entry)*rate)
    return {"net":pnl,"actual_range":high_low}


def _quantile(values, q):
    if not values:
        raise ValueError("calibration split does not have paired observations")
    s = sorted(values)
    return s[int((len(s)-1)*q)]


def _signal(row, model):
    signed = [row["side"]*value for value in row["models"][model]["moves"]]
    return sum(x>REQUIRED_BPS for x in signed)/PATHS,median(signed)


def _band(vote):
    return "high" if vote>=.75 else "medium" if vote>=.50 else "low"


def _direction(row,model,calibrated):
    vote,value = _signal(row,model)
    evidence = calibrated[model][_band(vote)]
    return vote>=.75 and value>REQUIRED_BPS and evidence["n"]>=8 and evidence["rate"]>=.55


def fit(train, validation):
    """Observe outcomes in train only; match comparator coverage on validation only."""
    if not train or not validation or max(r["hour"] for r in train)>=min(r["hour"] for r in validation):
        raise ValueError("separate chronological training and validation required")
    calibrated, thresholds, matched = {},{},{}
    labels = {coin:_quantile([r["actual_range"] for r in train if r["coin"]==coin],.75) for coin in ASSETS}
    for model in MODELS:
        bands = defaultdict(list)
        for row in train:
            bands[_band(_signal(row,model)[0])].append(row["net"]["stress"]>0)
        calibrated[model] = {
            band:{"n":len(bands[band]),"rate":(sum(bands[band])+1)/(len(bands[band])+2)}
            for band in ("low","medium","high")
        }
        desired = sum(_direction(r,model,calibrated) for r in validation)
        strength = sorted({r["simple"] for r in validation if r["simple"]>0})
        cutoffs = [0.,*strength]
        cutoff = min(cutoffs,key=lambda value:(abs(sum(r["simple"]>value for r in validation)-desired),-value))
        matched[model] = {"cutoff":cutoff,"model_kept":desired,
                          "simple_kept":sum(r["simple"]>cutoff for r in validation)}
    for name in (*MODELS,"trailing"):
        thresholds[name] = {
            coin:_quantile([_vol(r,name) for r in validation if r["coin"]==coin],.75) for coin in ASSETS
        }
    return {"calibrated":calibrated,"vol_thresholds":thresholds,"range_labels":labels,"matched":matched,
            "fit_through":max(r["hour"] for r in validation)}


def _vol(row,name):
    return row["trailing_range"] if name=="trailing" else row["models"][name]["median_range"]


def decisions(row, policy):
    if (type(row["side"]) is not int or row["side"] not in (-1,1)
            or row["coin"] not in ASSETS or not isfinite(row["simple"]) or not isfinite(row["trailing_range"])
            or row["trailing_range"]<0 or set(row["models"])!=set(MODELS)):
        raise ValueError("invalid matched model inputs")
    for data in row["models"].values():
        if (len(data["moves"])!=PATHS or any(type(n) not in (int,float) or not isfinite(n) for n in data["moves"])
                or type(data["median_range"]) not in (int,float) or not isfinite(data["median_range"])
                or data["median_range"]<0):
            raise ValueError("malformed forecast path summary")
    choices = {"baseline":True,"cash":False}
    for model in MODELS:
        choices[f"{model}_direction"] = _direction(row,model,policy["calibrated"])
        choices[f"simple_like_{model}"] = row["simple"]>policy["matched"][model]["cutoff"]
    for name in (*MODELS,"trailing"):
        choices[f"{name}_volatility"] = _vol(row,name)<=policy["vol_thresholds"][name][row["coin"]]
    return choices


def _metrics(rows, choices, arm, cost, policy):
    hourly = defaultdict(float)
    kept, wins, missed, avoided, high_skips, healthy_skips, high_count = 0,0,0.,0.,0,0,0
    for row, allowed in zip(rows,choices,strict=True):
        high = row["actual_range"]>policy["range_labels"][row["coin"]]
        high_count += high
        net = row["net"][cost]
        if allowed[arm]:
            kept += 1
            wins += net>0
            hourly[row["hour"]] += net
        else:
            missed += max(0.,net)
            avoided += max(0.,-net)
            high_skips += high
            healthy_skips += not high
    peak = running = drawdown = 0.
    for key in sorted(hourly):
        running += hourly[key]
        peak = max(peak,running)
        drawdown = max(drawdown,peak-running)
    return {"kept":kept,"wins":wins,"net":round(running,6),"exit_drawdown":round(drawdown,6),
            "winners_missed":round(missed,6),"losses_avoided":round(avoided,6),
            "high_volatility_candidates":high_count,"high_volatility_skips":high_skips,
            "ordinary_volatility_skips":healthy_skips}


def evaluate(rows, policy):
    if not rows:
        return None
    if min(row["hour"] for row in rows)<=policy["fit_through"]:
        raise ValueError("evaluation must come after the calibration windows")
    ordered = sorted(rows,key=lambda r:(r["hour"],r["coin"]))
    if len({(row["hour"],row["coin"]) for row in ordered})!=len(ordered):
        raise ValueError("duplicate matched opportunity")
    choices = [decisions(r,policy) for r in ordered]
    return {cost:{name:_metrics(ordered,choices,name,cost,policy) for name in choices[0]} for cost in COSTS}
