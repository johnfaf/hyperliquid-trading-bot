from datetime import UTC, datetime

import pytest

from scripts.fetch_kronos_five_minute import collect
from scripts.run_kronos_intrahour import book_case, commit, load_market_artifact
from src.backtest.kronos_intrahour import (
    ASSETS, BAR, DAY, HOUR, LOOKBACK, PATHS, PROTOCOL, decisions, evaluate, fit, inputs, summarize_paths,
)

T = 1_704_153_600_000


def candles():
    through = T+2*BAR
    return {t:(100.,103.,99.,100.+n/100,5.)
            for n,t in enumerate(range(through-LOOKBACK*BAR,through,BAR))}


def prediction(move=120.,vol=50.):
    return {"moves":[move]*PATHS,"median_range":vol}


def example(at,coin="BTC",*,net=1.,move=120.,vol=50.):
    return {"hour":at,"coin":coin,"side":1,"simple":5.,"trailing_range":20.,
            "models":{"mini":prediction(move,vol),"small":prediction(move,vol)},
            "net":{"base":net,"stress":net},"actual_range":60.}


def trained():
    train = [example(T+i*HOUR,coin) for coin in ASSETS for i in range(10)]
    validation = [example(T+24*HOUR+i*HOUR,coin) for coin in ASSETS for i in range(3)]
    return fit(train,validation)


def test_forecast_uses_1540_window_not_last_actual_close():
    start,end = 110.,121.
    path = [(100.,220.,50.,start)]+[(110.,124.,107.,111.)]*4+[(111.,127.,106.,end)]
    result = summarize_paths([path]*PATHS)
    assert result["moves"][0]==pytest.approx(1000)
    assert result["median_range"]==pytest.approx(10_000*(127-106)/start)
    history,_ = inputs(candles(),T)
    assert len(history)==LOOKBACK and history[-1][0]+BAR==T+2*BAR


def test_calibration_and_volatility_are_independent_and_test_may_not_go_backwards():
    policy = trained()
    later = T+2*DAY
    good = example(later)
    weak = example(later+HOUR,move=15.)
    mixed = {**good,"models":{"mini":{"moves":[120.]*6+[-10.]*6,"median_range":50.},
                             "small":prediction()}}
    wide = example(later+2*HOUR,net=-.5,vol=301.)
    assert decisions(good,policy)["mini_direction"] is True
    assert decisions(weak,policy)["mini_direction"] is False
    assert decisions(mixed,policy)["mini_direction"] is False
    assert decisions(wide,policy)["mini_direction"] is True
    assert decisions(wide,policy)["mini_volatility"] is False
    assert decisions(wide,policy)["trailing_volatility"] is True
    result = evaluate([good,weak,wide],policy)["stress"]
    assert result["mini_direction"]["winners_missed"]==1.
    assert result["mini_volatility"]["losses_avoided"]==.5
    assert result["baseline"]["kept"]==3 and result["cash"]["kept"]==0
    with pytest.raises(ValueError,match="after the calibration"):
        evaluate([example(T)],policy)


def test_missing_high_agreement_evidence_stays_abstained():
    train = [example(T+i*HOUR,coin,move=5.) for coin in ASSETS for i in range(8)]
    validation = [example(T+DAY,coin) for coin in ASSETS]
    policy = fit(train,validation)
    assert policy["calibrated"]["mini"]["high"]["n"]==0
    assert decisions(example(T+2*DAY),policy)["mini_direction"] is False


def test_validation_outcomes_cannot_change_policy():
    train = [example(T+i*HOUR,coin) for coin in ASSETS for i in range(8)]
    one = [example(T+DAY,coin,net=1.) for coin in ASSETS]
    two = [{**row,"net":{"base":90.,"stress":-90.},"actual_range":1000.} for row in one]
    assert fit(train,one)==fit(train,two)


def test_prospective_commit_and_quote_pair_reject_late_data_and_missing_depth():
    h = T//1000
    when = T+2*BAR+10_000
    d = {"hour":h,"decision_ms":when,"coin":"ETH","side":"long","unchanged_gates":"passed"}
    history=[{"t":t,"received_ms":t+BAR,**dict(zip(("open","high","low","close","volume"),r))}
             for t,r in candles().items()]
    forecasts = {name:(lambda history, *, coin,hour:prediction()) for name in ("mini","small")}
    pins={"mini":"a"*64,"small":"b"*64}
    def clock():
        return datetime.fromtimestamp((when+1000)/1000,UTC)

    policy_hash="c"*64
    row=commit(d,history,forecasts,pins,policy_hash,clock=clock)
    assert row["inputs_through_ms"]==T+2*BAR
    assert row["forecast_ms"]<(h+900)*1000
    prior={**trained(),"fit_through":T-2*DAY}
    policy={"protocol":PROTOCOL,"model_pins":pins,"policy":prior,"study_end_ms":T-DAY}
    for label,offset,price in (("entry",900,100),("exit",2400,102)):
        row[label]={"venue_ms":(h+offset)*1000,"observed_ms":(h+offset)*1000+100,
                    "bid":price,"ask":price+.1,"bid_qty":100,"ask_qty":100}
    result=book_case(row,policy,policy_hash)
    assert result["state"]=="modeled_quote_pair" and result["net_by_arm"]["stress"]["baseline"]>0
    assert result["realized_intrahour_volatility"] is None
    row["exit"]["bid_qty"]=.001
    assert book_case(row,policy,policy_hash)["state"]=="unmeasured_depth"
    with pytest.raises(ValueError,match="pinned"):
        book_case(row,policy,"0"*64)
    with pytest.raises(ValueError,match="pinned"):
        book_case(row,{**policy,"policy":trained()},policy_hash)
    history[-1]["received_ms"]=when+1
    with pytest.raises(ValueError,match="future"):
        commit(d,history,forecasts,pins,policy_hash,clock=clock)


def test_capture_refuses_a_gap_instead_of_filling_it():
    def feed(request):
        params=request["req"]
        return [{"t":t,"T":t+BAR-1,"s":params["coin"],"i":"5m","o":"101","h":"102","l":"100","c":"101","v":"2"}
                for t in range(params["startTime"],params["endTime"]+1,BAR)]
    def clock():
        return datetime.fromtimestamp(T/1000,UTC)

    out = collect(T,book=feed,clock=clock)
    assert len(load_market_artifact(out)[2]["BTC"])==14*288+LOOKBACK
    with pytest.raises(ValueError,match="do not interpolate"):
        collect(T,book=lambda request:feed(request)[1:],clock=clock)
