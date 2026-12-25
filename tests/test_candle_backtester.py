"""
Unit tests for candle-based backtester.
"""
import pytest

import numpy as np
from src.backtest.candle_backtester import (
    CandleBacktester, CandleBacktestConfig, CandleBacktestResult,
    _sma, _ema, _rsi, _atr, _bollinger, STRATEGY_MAP,
)


# ─── Indicator tests ─────────────────────────────────────────

def test_sma_basic():
    """SMA of constant series should equal that constant."""
    close = np.array([10.0] * 20)
    sma = _sma(close, 5)
    assert sma[4] == pytest.approx(10.0)
    assert sma[19] == pytest.approx(10.0)


def test_sma_nan_prefix():
    """SMA should have NaN for indices < period-1."""
    close = np.arange(1.0, 11.0)
    sma = _sma(close, 5)
    assert np.isnan(sma[0])
    assert np.isnan(sma[3])
    assert not np.isnan(sma[4])


def test_ema_convergence():
    """EMA should converge toward constant value."""
    close = np.array([50.0] * 5 + [100.0] * 50)
    ema = _ema(close, 5)
    # After enough periods at 100, EMA should be close to 100
    assert ema[-1] == pytest.approx(100.0, abs=0.5)


def test_ema_skips_leading_nans():
    """EMA must not propagate leading NaNs (regression: MACD signal line was all-NaN).

    The MACD signal line is EMA(macd_line, 9), and macd_line has leading NaNs from
    the slow EMA. Pre-fix, seeding with np.mean(close[:period]) returned NaN and
    every downstream value inherited it.
    """
    close = np.concatenate([np.full(25, np.nan), np.linspace(100.0, 120.0, 200)])
    ema = _ema(close, 9)
    valid = ema[~np.isnan(ema)]
    assert len(valid) > 0, "EMA produced no values after leading NaN block"
    assert valid[-1] == pytest.approx(120.0, abs=1.0)


def test_sma_skips_leading_nans():
    """SMA must not propagate leading NaNs (regression: stochastic %D was all-NaN).

    stoch_d = SMA(stoch_k, 3), and stoch_k has leading NaNs before the k-period
    lookback fills. Pre-fix, np.cumsum absorbed the NaN forward and zeroed the
    whole series out.
    """
    close = np.concatenate([np.full(13, np.nan), np.full(100, 50.0)])
    sma = _sma(close, 3)
    valid = sma[~np.isnan(sma)]
    assert len(valid) > 0, "SMA produced no values after leading NaN block"
    assert all(v == pytest.approx(50.0) for v in valid)


def test_rsi_boundaries():
    """RSI should be between 0 and 100."""
    close = np.random.normal(100, 5, 100).cumsum()
    rsi = _rsi(close, 14)
    valid = rsi[~np.isnan(rsi)]
    assert all(0 <= v <= 100 for v in valid)


def test_rsi_no_loss_window_reaches_100():
    close = np.arange(1.0, 40.0)
    rsi = _rsi(close, 14)
    valid = rsi[~np.isnan(rsi)]
    assert valid[-1] == pytest.approx(100.0)


def test_atr_positive():
    """ATR should always be positive."""
    high = np.random.uniform(101, 110, 50)
    low = np.random.uniform(90, 99, 50)
    close = (high + low) / 2
    atr = _atr(high, low, close, 14)
    valid = atr[~np.isnan(atr)]
    assert all(v > 0 for v in valid)


def test_bollinger_bands_order():
    """Upper band > middle > lower band always."""
    close = np.random.normal(100, 3, 50)
    upper, mid, lower = _bollinger(close, 20, 2.0)
    for i in range(19, 50):
        if not np.isnan(upper[i]):
            assert upper[i] >= mid[i] >= lower[i]


# ─── Strategy map tests ─────────────────────────────────────

def test_all_strategies_registered():
    """All expected strategies should be in STRATEGY_MAP."""
    expected = [
        "momentum", "ma_crossover", "mean_reversion", "breakout", "rsi",
        "macd", "macd_histogram", "vwap_reversion", "stochastic",
        "adx_trend", "supertrend", "ema_rsi_combo", "volume_breakout", "ichimoku",
    ]
    for name in expected:
        assert name in STRATEGY_MAP, f"Strategy '{name}' missing from STRATEGY_MAP"


# ─── Config tests ────────────────────────────────────────────

def test_config_defaults():
    """Config should have sane defaults."""
    cfg = CandleBacktestConfig()
    assert cfg.initial_balance == 10_000.0
    assert cfg.stop_loss_pct > 0
    assert cfg.take_profit_pct > 0
    assert cfg.fast_period < cfg.slow_period


def test_config_to_dict():
    """Config should be serializable."""
    cfg = CandleBacktestConfig()
    d = cfg.to_dict()
    assert isinstance(d, dict)
    assert "strategy" in d
    assert "initial_balance" in d


# ─── Result tests ────────────────────────────────────────────

def test_result_has_calmar():
    """CandleBacktestResult should have calmar_ratio field."""
    result = CandleBacktestResult(
        experiment_id="test", config={}, coin="BTC",
        timeframe="1h", candle_count=100
    )
    assert hasattr(result, "calmar_ratio")
    assert result.calmar_ratio == 0.0


def test_result_summary_includes_calmar():
    """Summary dict should include calmar."""
    result = CandleBacktestResult(
        experiment_id="test", config={}, coin="BTC",
        timeframe="1h", candle_count=100,
        calmar_ratio=2.5
    )
    summary = result.summary()
    assert "calmar" in summary


def _simulate(cfg, open_, high, low, close, signals):
    arrays = (np.array(x, dtype=float) for x in (open_, high, low, close))
    times = np.arange(len(close), dtype=np.int64) * 3_600_000
    return CandleBacktester(cfg)._simulate(*arrays, times, np.array(signals, dtype=np.int8))


def _free(**overrides):
    return CandleBacktestConfig(**{
        "initial_balance": 10_000, "position_size_pct": 0.10, "max_leverage": 1, "stop_loss_pct": 0.05,
        "take_profit_pct": 0.05, "trailing_stop_pct": 0, "taker_fee_bps": 0, "slippage_bps": 0,
        "funding_enabled": False, **overrides,
    })


def test_signal_fills_at_the_next_open_with_fees_on_leveraged_notional():
    cfg = _free(max_leverage=5, stop_loss_pct=0.15, take_profit_pct=1.0, taker_fee_bps=10)

    trades, equity = _simulate(
        cfg, open_=[90, 100, 108, 110], high=[95, 109, 111, 112], low=[89, 99, 107, 109],
        close=[95, 108, 110, 111], signals=[1, 0, -1, 1],
    )

    (trade,) = trades   # The reverse signal closes; the bar it closed on opens nothing new.
    assert (trade["entry_price"], trade["exit_price"], trade["exit_reason"]) == (100, 110, "signal_reverse")
    assert trade["entry_fee"] == pytest.approx(5.0)
    assert trade["exit_fee"] == pytest.approx(5.5)
    assert trade["pnl"] == pytest.approx(489.5)
    assert len(equity) == 5 and equity[-1] == pytest.approx(10_489.5)


def test_intrabar_stop_take_profit_ambiguity_is_tagged_worst_case():
    trades, _equity = _simulate(
        _free(), open_=[100, 100], high=[100, 110], low=[100, 90], close=[100, 100], signals=[1, 0],
    )

    assert trades[0]["exit_reason"] == "stop_loss"
    assert trades[0]["exit_price"] == pytest.approx(95.0)
    assert trades[0]["intrabar_ambiguous"] is True


def test_trailing_stop_exits_when_price_has_already_fallen_back():
    # The old simulator skipped this exit because the bar closed below the trail's own threshold.
    trades, _equity = _simulate(
        _free(trailing_stop_pct=0.015, take_profit_pct=0.5), open_=[100, 100, 103, 102],
        high=[100, 103.5, 103, 102], low=[100, 100, 100.5, 101], close=[100, 103, 100.6, 101.5], signals=[1, 0, 0, 0],
    )

    assert trades[0]["exit_reason"] == "trailing_stop"
    assert trades[0]["exit_price"] == pytest.approx(103 * 0.985)


def test_every_strategy_runs_and_reports_costs():
    rng = np.random.default_rng(1)
    close = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, 600)))
    open_ = np.r_[100, close[:-1]]
    candles = {
        "timestamp_ms": np.arange(600, dtype=np.int64) * 3_600_000, "open": open_, "close": close,
        "high": np.maximum(open_, close) * 1.003, "low": np.minimum(open_, close) * 0.997,
        "volume": rng.uniform(1, 5, 600), "coin": "BTC", "timeframe": "1h",
    }
    for name in STRATEGY_MAP:
        result = CandleBacktester().run(candles, strategy=name)
        assert len(result.equity_curve) == 601
        assert result.equity_curve[-1] == pytest.approx(10_000 + sum(t["pnl"] for t in result.trades))
        assert (result.total_fees > 0) is (result.total_trades > 0)
