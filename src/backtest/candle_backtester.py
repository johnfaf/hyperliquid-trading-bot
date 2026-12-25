"""
Candle-Based Backtester
=======================
Runs strategies against historical candle data instead of replaying wallet
fills. Supports any strategy that can produce signals from OHLCV data.

This module owns the indicators, the signal rules and the reported metrics.
Fills, exits, fees and funding all come from ``src.backtest.simulator``, the
same simulator that scores the arena agents and ``scripts.strategy_check``.

Usage:
    from src.backtest.candle_backtester import CandleBacktester, CandleBacktestConfig
    from src.backtest.data_fetcher import DataFetcher

    fetcher = DataFetcher()
    candles = fetcher.fetch_candles("BTC", "1h", start="2025-01-01", end="2025-03-01")

    bt = CandleBacktester(CandleBacktestConfig())
    result = bt.run(candles, strategy="momentum")
"""
import logging
import time
import numpy as np
from dataclasses import dataclass, field, asdict
from typing import List, Dict, Optional, Tuple

from src.backtest.simulator import Costs, Exits, Limits, Market, Order, simulate

logger = logging.getLogger("candle_backtester")

MS_PER_YEAR = 365.25 * 24 * 60 * 60 * 1000
TIMEFRAME_MS = {
    "1m": 60_000,
    "5m": 300_000,
    "15m": 900_000,
    "1h": 3_600_000,
    "4h": 14_400_000,
    "1d": 86_400_000,
}


# ─── Config ──────────────────────────────────────────────────────

@dataclass
class CandleBacktestConfig:
    """Configuration for candle-based backtesting."""
    initial_balance: float = 10_000.0

    # Position sizing
    position_size_pct: float = 0.05       # 5% of balance per trade, before leverage
    max_leverage: float = 3.0

    # Risk management
    stop_loss_pct: float = 0.02           # 2% stop
    take_profit_pct: float = 0.04         # 4% take-profit
    trailing_stop_pct: float = 0.015      # 1.5% trailing

    # Execution costs, per side. Every fill is charged as a taker fill.
    slippage_bps: float = 3.0
    taker_fee_bps: float = 4.5            # Hyperliquid base taker fee

    # Funding assumed where no history is supplied; charged to longs and shorts alike
    funding_rate_8h: float = 0.0001
    funding_enabled: bool = True

    # Strategy params
    strategy: str = "momentum"            # momentum, mean_reversion, breakout, ma_crossover
    fast_period: int = 10                 # Fast MA period
    slow_period: int = 30                 # Slow MA period
    rsi_period: int = 14
    rsi_overbought: float = 70.0
    rsi_oversold: float = 30.0
    bb_period: int = 20
    bb_std: float = 2.0

    # MACD params
    macd_fast: int = 12
    macd_slow: int = 26
    macd_signal: int = 9

    # VWAP params
    vwap_std: float = 1.5               # Std devs for VWAP bands
    vwap_window: int = 50               # Rolling VWAP window in candles

    # Ichimoku params
    ichi_tenkan: int = 9
    ichi_kijun: int = 26
    ichi_senkou_b: int = 52

    # Stochastic params
    stoch_k: int = 14
    stoch_d: int = 3
    stoch_overbought: float = 80.0
    stoch_oversold: float = 20.0

    # ADX / Trend params
    adx_period: int = 14
    adx_threshold: float = 25.0         # Min ADX to confirm trend

    # SuperTrend params
    supertrend_period: int = 10
    supertrend_mult: float = 3.0

    # Volume params
    vol_sma_period: int = 20
    vol_spike_mult: float = 2.0         # Volume spike multiplier

    # Multi-timeframe
    ema_trend_period: int = 200          # Long EMA for trend filter
    atr_period: int = 14

    def to_dict(self) -> Dict:
        return asdict(self)


# ─── Indicator Library (vectorized numpy) ────────────────────────

def _sma(close: np.ndarray, period: int) -> np.ndarray:
    """Simple Moving Average — cumsum trick, O(n).

    NaN-tolerant: emits a value only when the trailing `period` window has no NaN.
    Required so SMA composes with other indicators (e.g. _sma of stochastic %K
    which has leading NaNs before its lookback fills).
    """
    out = np.full_like(close, np.nan)
    n = len(close)
    if n < period:
        return out
    isnan = np.isnan(close)
    if not isnan.any():
        cumsum = np.cumsum(close)
        cumsum[period:] = cumsum[period:] - cumsum[:-period]
        out[period - 1:] = cumsum[period - 1:] / period
        return out
    safe = np.where(isnan, 0.0, close)
    cumsum_val = np.cumsum(safe)
    cumsum_cnt = np.cumsum((~isnan).astype(np.int64))
    win_sum = cumsum_val.copy()
    win_sum[period:] = cumsum_val[period:] - cumsum_val[:-period]
    win_cnt = cumsum_cnt.copy()
    win_cnt[period:] = cumsum_cnt[period:] - cumsum_cnt[:-period]
    mask = win_cnt == period
    mask[:period - 1] = False
    out[mask] = win_sum[mask] / period
    return out


def _ema(close: np.ndarray, period: int) -> np.ndarray:
    """Exponential Moving Average.

    NaN-tolerant: seeds from the first `period`-wide window of non-NaN values
    rather than `close[:period]`. Required so EMA composes with other indicators
    (e.g. signal line = EMA of MACD line, which has leading NaNs).
    """
    out = np.full_like(close, np.nan)
    n = len(close)
    if n < period:
        return out
    alpha = 2.0 / (period + 1)
    isnan = np.isnan(close)
    if not isnan.any():
        out[period - 1] = float(np.mean(close[:period]))
        for i in range(period, n):
            out[i] = alpha * close[i] + (1 - alpha) * out[i - 1]
        return out
    cum_valid = np.cumsum((~isnan).astype(np.int64))
    win_cnt = cum_valid.copy()
    win_cnt[period:] = cum_valid[period:] - cum_valid[:-period]
    candidates = np.where(win_cnt[period - 1:] == period)[0]
    if len(candidates) == 0:
        return out
    seed_idx = int(candidates[0]) + (period - 1)
    out[seed_idx] = float(np.mean(close[seed_idx - period + 1:seed_idx + 1]))
    for i in range(seed_idx + 1, n):
        if isnan[i]:
            out[i] = out[i - 1]
        else:
            out[i] = alpha * close[i] + (1 - alpha) * out[i - 1]
    return out


def _rsi(close: np.ndarray, period: int = 14) -> np.ndarray:
    """Relative Strength Index — Wilder's smoothing."""
    out = np.full_like(close, np.nan)
    if len(close) < period + 1:
        return out
    delta = np.diff(close)
    gains = np.where(delta > 0, delta, 0.0)
    losses = np.where(delta < 0, -delta, 0.0)

    avg_gain = np.mean(gains[:period])
    avg_loss = np.mean(losses[:period])

    for i in range(period, len(delta)):
        avg_gain = (avg_gain * (period - 1) + gains[i]) / period
        avg_loss = (avg_loss * (period - 1) + losses[i]) / period
        if avg_loss == 0:
            out[i + 1] = 100.0 if avg_gain > 0 else 50.0
        else:
            rs = avg_gain / avg_loss
            out[i + 1] = 100 - (100 / (1 + rs))

    return out


def _atr(high: np.ndarray, low: np.ndarray, close: np.ndarray,
         period: int = 14) -> np.ndarray:
    """Average True Range."""
    out = np.full_like(close, np.nan)
    if len(close) < period + 1:
        return out
    tr = np.maximum(
        high[1:] - low[1:],
        np.maximum(
            np.abs(high[1:] - close[:-1]),
            np.abs(low[1:] - close[:-1])
        )
    )
    # Wilder smoothing
    atr_val = np.mean(tr[:period])
    out[period] = atr_val
    for i in range(period, len(tr)):
        atr_val = (atr_val * (period - 1) + tr[i]) / period
        out[i + 1] = atr_val
    return out


def _bollinger(close: np.ndarray, period: int = 20,
               std_mult: float = 2.0) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Bollinger Bands → (upper, middle, lower)."""
    mid = _sma(close, period)
    # Rolling std
    std = np.full_like(close, np.nan)
    for i in range(period - 1, len(close)):
        std[i] = np.std(close[i - period + 1:i + 1], ddof=1 if period > 1 else 0)
    upper = mid + std_mult * std
    lower = mid - std_mult * std
    return upper, mid, lower


def _infer_interval_ms(timestamps: np.ndarray, tf: str = "") -> float:
    """Infer candle interval from timestamps, falling back to timeframe label."""
    if len(timestamps) > 2:
        diffs = np.diff(timestamps.astype(np.float64))
        diffs = diffs[np.isfinite(diffs) & (diffs > 0)]
        if len(diffs) > 0:
            return float(np.median(diffs))
    return float(TIMEFRAME_MS.get(str(tf or "").lower(), TIMEFRAME_MS["1h"]))


def _bars_per_year(timestamps: np.ndarray, tf: str = "") -> float:
    interval_ms = max(_infer_interval_ms(timestamps, tf), 1.0)
    return MS_PER_YEAR / interval_ms


# ─── Strategy Signal Generators ──────────────────────────────────

def _signals_momentum(close: np.ndarray, cfg: CandleBacktestConfig) -> np.ndarray:
    """Momentum: buy when fast EMA crosses above slow EMA."""
    fast = _ema(close, cfg.fast_period)
    slow = _ema(close, cfg.slow_period)
    signals = np.zeros(len(close), dtype=np.int8)  # 0=hold, 1=long, -1=short

    for i in range(1, len(close)):
        if np.isnan(fast[i]) or np.isnan(slow[i]):
            continue
        if fast[i] > slow[i] and fast[i - 1] <= slow[i - 1]:
            signals[i] = 1   # Golden cross → long
        elif fast[i] < slow[i] and fast[i - 1] >= slow[i - 1]:
            signals[i] = -1  # Death cross → short

    return signals


def _signals_mean_reversion(close: np.ndarray, cfg: CandleBacktestConfig) -> np.ndarray:
    """Mean reversion: buy at lower Bollinger, sell at upper."""
    upper, mid, lower = _bollinger(close, cfg.bb_period, cfg.bb_std)
    signals = np.zeros(len(close), dtype=np.int8)

    for i in range(1, len(close)):
        if np.isnan(lower[i]):
            continue
        if close[i] <= lower[i] and close[i - 1] > lower[i - 1]:
            signals[i] = 1   # Bounced off lower band → long
        elif close[i] >= upper[i] and close[i - 1] < upper[i - 1]:
            signals[i] = -1  # Hit upper band → short

    return signals


def _signals_breakout(close: np.ndarray, high: np.ndarray,
                      low: np.ndarray, cfg: CandleBacktestConfig) -> np.ndarray:
    """Breakout: buy on new N-period high, sell on new N-period low."""
    period = cfg.slow_period
    signals = np.zeros(len(close), dtype=np.int8)

    for i in range(period, len(close)):
        window_high = np.max(high[i - period:i])
        window_low = np.min(low[i - period:i])
        if close[i] > window_high:
            signals[i] = 1   # Breakout up → long
        elif close[i] < window_low:
            signals[i] = -1  # Breakout down → short

    return signals


def _signals_rsi(close: np.ndarray, cfg: CandleBacktestConfig) -> np.ndarray:
    """RSI: buy on oversold, sell on overbought."""
    rsi = _rsi(close, cfg.rsi_period)
    signals = np.zeros(len(close), dtype=np.int8)

    for i in range(1, len(close)):
        if np.isnan(rsi[i]):
            continue
        if rsi[i] < cfg.rsi_oversold and rsi[i - 1] >= cfg.rsi_oversold:
            signals[i] = 1   # Entered oversold → long
        elif rsi[i] > cfg.rsi_overbought and rsi[i - 1] <= cfg.rsi_overbought:
            signals[i] = -1  # Entered overbought → short

    return signals


def _signals_macd(close: np.ndarray, cfg: CandleBacktestConfig) -> np.ndarray:
    """MACD crossover: buy when MACD crosses above signal line."""
    fast_ema = _ema(close, cfg.macd_fast)
    slow_ema = _ema(close, cfg.macd_slow)
    macd_line = fast_ema - slow_ema
    signal_line = _ema(macd_line, cfg.macd_signal)
    signals = np.zeros(len(close), dtype=np.int8)

    for i in range(1, len(close)):
        if np.isnan(macd_line[i]) or np.isnan(signal_line[i]):
            continue
        if np.isnan(macd_line[i - 1]) or np.isnan(signal_line[i - 1]):
            continue
        if macd_line[i] > signal_line[i] and macd_line[i - 1] <= signal_line[i - 1]:
            signals[i] = 1   # MACD crossed above signal → long
        elif macd_line[i] < signal_line[i] and macd_line[i - 1] >= signal_line[i - 1]:
            signals[i] = -1  # MACD crossed below signal → short
    return signals


def _signals_macd_histogram(close: np.ndarray, cfg: CandleBacktestConfig) -> np.ndarray:
    """MACD histogram reversal: trades when histogram changes direction."""
    fast_ema = _ema(close, cfg.macd_fast)
    slow_ema = _ema(close, cfg.macd_slow)
    macd_line = fast_ema - slow_ema
    signal_line = _ema(macd_line, cfg.macd_signal)
    hist = macd_line - signal_line
    signals = np.zeros(len(close), dtype=np.int8)

    for i in range(2, len(close)):
        if np.isnan(hist[i]) or np.isnan(hist[i - 1]) or np.isnan(hist[i - 2]):
            continue
        # Histogram turned positive after decreasing
        if hist[i] > 0 and hist[i] > hist[i - 1] and hist[i - 1] <= hist[i - 2]:
            signals[i] = 1
        # Histogram turned negative after increasing
        elif hist[i] < 0 and hist[i] < hist[i - 1] and hist[i - 1] >= hist[i - 2]:
            signals[i] = -1
    return signals


def _signals_vwap(close: np.ndarray, high: np.ndarray, low: np.ndarray,
                  volume: np.ndarray, cfg: CandleBacktestConfig) -> np.ndarray:
    """VWAP mean reversion: buy below lower band, sell above upper band."""
    typical = (high + low + close) / 3.0
    window_len = max(int(getattr(cfg, "vwap_window", 50) or 50), 2)
    rolling_vwap = np.full(len(close), np.nan)
    upper_band = np.full(len(close), np.nan)
    lower_band = np.full(len(close), np.nan)
    signals = np.zeros(len(close), dtype=np.int8)

    for i in range(window_len - 1, len(close)):
        start = max(0, i - window_len + 1)
        vol_window = volume[start:i + 1]
        vol_sum = float(np.sum(vol_window))
        if vol_sum <= 0:
            continue
        vwap = float(np.sum(typical[start:i + 1] * vol_window) / vol_sum)
        dev = float(np.std(close[start:i + 1] - vwap, ddof=1 if i - start >= 1 else 0))
        rolling_vwap[i] = vwap
        upper_band[i] = vwap + cfg.vwap_std * dev
        lower_band[i] = vwap - cfg.vwap_std * dev

        if i == 0 or np.isnan(lower_band[i - 1]) or np.isnan(upper_band[i - 1]):
            continue
        if close[i] <= lower_band[i] and close[i - 1] > lower_band[i - 1]:
            signals[i] = 1   # Below lower VWAP band → long
        elif close[i] >= upper_band[i] and close[i - 1] < upper_band[i - 1]:
            signals[i] = -1  # Above upper VWAP band → short
    return signals


def _signals_stochastic(close: np.ndarray, high: np.ndarray,
                        low: np.ndarray, cfg: CandleBacktestConfig) -> np.ndarray:
    """Stochastic oscillator: buy on oversold %K/%D cross, sell on overbought."""
    k_period = cfg.stoch_k
    d_period = cfg.stoch_d
    n = len(close)
    stoch_k = np.full(n, np.nan)

    for i in range(k_period - 1, n):
        highest = np.max(high[i - k_period + 1:i + 1])
        lowest = np.min(low[i - k_period + 1:i + 1])
        if highest != lowest:
            stoch_k[i] = 100 * (close[i] - lowest) / (highest - lowest)
        else:
            stoch_k[i] = 50.0

    stoch_d = _sma(stoch_k, d_period)
    signals = np.zeros(n, dtype=np.int8)

    for i in range(1, n):
        if np.isnan(stoch_k[i]) or np.isnan(stoch_d[i]):
            continue
        if np.isnan(stoch_k[i - 1]) or np.isnan(stoch_d[i - 1]):
            continue
        # %K crosses above %D in oversold zone
        if (stoch_k[i] > stoch_d[i] and stoch_k[i - 1] <= stoch_d[i - 1]
                and stoch_k[i] < cfg.stoch_oversold + 10):
            signals[i] = 1
        # %K crosses below %D in overbought zone
        elif (stoch_k[i] < stoch_d[i] and stoch_k[i - 1] >= stoch_d[i - 1]
              and stoch_k[i] > cfg.stoch_overbought - 10):
            signals[i] = -1
    return signals


def _adx(high: np.ndarray, low: np.ndarray, close: np.ndarray,
         period: int = 14) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute ADX, +DI, -DI."""
    n = len(close)
    adx_out = np.full(n, np.nan)
    plus_di = np.full(n, np.nan)
    minus_di = np.full(n, np.nan)

    if n < period * 2:
        return adx_out, plus_di, minus_di

    # True range
    tr = np.zeros(n)
    plus_dm = np.zeros(n)
    minus_dm = np.zeros(n)

    for i in range(1, n):
        tr[i] = max(high[i] - low[i],
                     abs(high[i] - close[i - 1]),
                     abs(low[i] - close[i - 1]))
        up_move = high[i] - high[i - 1]
        down_move = low[i - 1] - low[i]
        plus_dm[i] = up_move if (up_move > down_move and up_move > 0) else 0.0
        minus_dm[i] = down_move if (down_move > up_move and down_move > 0) else 0.0

    # Wilder smoothing
    atr_sm = np.mean(tr[1:period + 1])
    pdm_sm = np.mean(plus_dm[1:period + 1])
    mdm_sm = np.mean(minus_dm[1:period + 1])

    for i in range(period, n):
        if i > period:
            atr_sm = (atr_sm * (period - 1) + tr[i]) / period
            pdm_sm = (pdm_sm * (period - 1) + plus_dm[i]) / period
            mdm_sm = (mdm_sm * (period - 1) + minus_dm[i]) / period

        if atr_sm > 0:
            plus_di[i] = 100 * pdm_sm / atr_sm
            minus_di[i] = 100 * mdm_sm / atr_sm

    # ADX from smoothed DX
    dx = np.full(n, np.nan)
    for i in range(period, n):
        if not np.isnan(plus_di[i]) and not np.isnan(minus_di[i]):
            s = plus_di[i] + minus_di[i]
            dx[i] = 100 * abs(plus_di[i] - minus_di[i]) / s if s > 0 else 0

    # Smooth DX into ADX
    first_valid = [i for i in range(n) if not np.isnan(dx[i])]
    if len(first_valid) >= period:
        start = first_valid[0]
        adx_out[start + period - 1] = np.nanmean(dx[start:start + period])
        for i in range(start + period, n):
            if not np.isnan(dx[i]):
                adx_out[i] = (adx_out[i - 1] * (period - 1) + dx[i]) / period

    return adx_out, plus_di, minus_di


def _signals_adx_trend(close: np.ndarray, high: np.ndarray,
                       low: np.ndarray, cfg: CandleBacktestConfig) -> np.ndarray:
    """ADX trend following: trade only when trend is strong (ADX > threshold).
    Uses +DI/-DI crossover for direction."""
    adx_vals, plus_di, minus_di = _adx(high, low, close, cfg.adx_period)
    signals = np.zeros(len(close), dtype=np.int8)

    for i in range(1, len(close)):
        if np.isnan(adx_vals[i]) or np.isnan(plus_di[i]) or np.isnan(minus_di[i]):
            continue
        if adx_vals[i] < cfg.adx_threshold:
            continue  # No trade in weak trend

        if (plus_di[i] > minus_di[i] and
                (np.isnan(plus_di[i - 1]) or plus_di[i - 1] <= minus_di[i - 1])):
            signals[i] = 1   # +DI crossed above -DI in strong trend → long
        elif (minus_di[i] > plus_di[i] and
              (np.isnan(minus_di[i - 1]) or minus_di[i - 1] <= plus_di[i - 1])):
            signals[i] = -1  # -DI crossed above +DI in strong trend → short
    return signals


def _signals_supertrend(close: np.ndarray, high: np.ndarray,
                        low: np.ndarray, cfg: CandleBacktestConfig) -> np.ndarray:
    """SuperTrend indicator: trend-following overlay using ATR bands."""
    period = cfg.supertrend_period
    mult = cfg.supertrend_mult
    atr = _atr(high, low, close, period)
    n = len(close)
    signals = np.zeros(n, dtype=np.int8)

    upper_band = np.zeros(n)
    lower_band = np.zeros(n)
    supertrend = np.zeros(n)
    direction = np.ones(n, dtype=np.int8)  # 1=up, -1=down

    for i in range(period, n):
        if np.isnan(atr[i]):
            continue

        hl2 = (high[i] + low[i]) / 2
        basic_upper = hl2 + mult * atr[i]
        basic_lower = hl2 - mult * atr[i]

        # Adjust bands
        upper_band[i] = min(basic_upper, upper_band[i - 1]) if close[i - 1] <= upper_band[i - 1] else basic_upper
        lower_band[i] = max(basic_lower, lower_band[i - 1]) if close[i - 1] >= lower_band[i - 1] else basic_lower

        # Direction
        if direction[i - 1] == 1:
            direction[i] = -1 if close[i] < lower_band[i] else 1
        else:
            direction[i] = 1 if close[i] > upper_band[i] else -1

        supertrend[i] = lower_band[i] if direction[i] == 1 else upper_band[i]

        # Signal on direction change
        if i > period and direction[i] != direction[i - 1]:
            signals[i] = 1 if direction[i] == 1 else -1

    return signals


def _signals_ema_rsi_combo(close: np.ndarray, cfg: CandleBacktestConfig) -> np.ndarray:
    """EMA + RSI combo: EMA crossover confirmed by RSI not extreme.
    Long only if RSI < 70, short only if RSI > 30."""
    fast = _ema(close, cfg.fast_period)
    slow = _ema(close, cfg.slow_period)
    rsi = _rsi(close, cfg.rsi_period)
    signals = np.zeros(len(close), dtype=np.int8)

    for i in range(1, len(close)):
        if np.isnan(fast[i]) or np.isnan(slow[i]) or np.isnan(rsi[i]):
            continue
        if fast[i] > slow[i] and fast[i - 1] <= slow[i - 1]:
            if rsi[i] < cfg.rsi_overbought:  # Not overbought
                signals[i] = 1
        elif fast[i] < slow[i] and fast[i - 1] >= slow[i - 1]:
            if rsi[i] > cfg.rsi_oversold:  # Not oversold
                signals[i] = -1
    return signals


def _signals_volume_breakout(close: np.ndarray, high: np.ndarray,
                             low: np.ndarray, volume: np.ndarray,
                             cfg: CandleBacktestConfig) -> np.ndarray:
    """Volume-confirmed breakout: breakout + volume spike = stronger signal."""
    period = cfg.slow_period
    vol_period = cfg.vol_sma_period
    vol_sma = _sma(volume, vol_period)
    signals = np.zeros(len(close), dtype=np.int8)

    for i in range(max(period, vol_period), len(close)):
        if np.isnan(vol_sma[i]) or vol_sma[i] == 0:
            continue
        vol_ratio = volume[i] / vol_sma[i]
        if vol_ratio < cfg.vol_spike_mult:
            continue  # Not enough volume to confirm

        window_high = np.max(high[i - period:i])
        window_low = np.min(low[i - period:i])

        if close[i] > window_high:
            signals[i] = 1   # Breakout up on volume → long
        elif close[i] < window_low:
            signals[i] = -1  # Breakout down on volume → short
    return signals


def _signals_ichimoku(close: np.ndarray, high: np.ndarray,
                      low: np.ndarray, cfg: CandleBacktestConfig) -> np.ndarray:
    """Ichimoku Cloud: TK cross above cloud = long, below = short."""
    tenkan_p = cfg.ichi_tenkan
    kijun_p = cfg.ichi_kijun
    senkou_b_p = cfg.ichi_senkou_b
    n = len(close)

    tenkan = np.full(n, np.nan)
    kijun = np.full(n, np.nan)
    senkou_a = np.full(n, np.nan)
    senkou_b = np.full(n, np.nan)

    for i in range(senkou_b_p - 1, n):
        if i >= tenkan_p - 1:
            tenkan[i] = (np.max(high[i - tenkan_p + 1:i + 1]) +
                         np.min(low[i - tenkan_p + 1:i + 1])) / 2
        if i >= kijun_p - 1:
            kijun[i] = (np.max(high[i - kijun_p + 1:i + 1]) +
                        np.min(low[i - kijun_p + 1:i + 1])) / 2
        senkou_b[i] = (np.max(high[i - senkou_b_p + 1:i + 1]) +
                       np.min(low[i - senkou_b_p + 1:i + 1])) / 2

    # Senkou A = (tenkan + kijun) / 2 displaced forward (we compare at current)
    for i in range(n):
        if not np.isnan(tenkan[i]) and not np.isnan(kijun[i]):
            senkou_a[i] = (tenkan[i] + kijun[i]) / 2

    signals = np.zeros(n, dtype=np.int8)
    for i in range(1, n):
        if (np.isnan(tenkan[i]) or np.isnan(kijun[i]) or
                np.isnan(senkou_a[i]) or np.isnan(senkou_b[i])):
            continue
        cloud_top = max(senkou_a[i], senkou_b[i])
        cloud_bot = min(senkou_a[i], senkou_b[i])

        # TK cross above cloud
        if (tenkan[i] > kijun[i] and
                (np.isnan(tenkan[i - 1]) or tenkan[i - 1] <= kijun[i - 1]) and
                close[i] > cloud_top):
            signals[i] = 1

        # TK cross below cloud
        elif (tenkan[i] < kijun[i] and
              (np.isnan(kijun[i - 1]) or tenkan[i - 1] >= kijun[i - 1]) and
              close[i] < cloud_bot):
            signals[i] = -1

    return signals


STRATEGY_MAP = {
    "momentum": _signals_momentum,
    "ma_crossover": _signals_momentum,
    "mean_reversion": _signals_mean_reversion,
    "breakout": _signals_breakout,
    "rsi": _signals_rsi,
    "macd": _signals_macd,
    "macd_histogram": _signals_macd_histogram,
    "vwap_reversion": _signals_vwap,
    "stochastic": _signals_stochastic,
    "adx_trend": _signals_adx_trend,
    "supertrend": _signals_supertrend,
    "ema_rsi_combo": _signals_ema_rsi_combo,
    "volume_breakout": _signals_volume_breakout,
    "ichimoku": _signals_ichimoku,
}


# ─── Backtest Result ─────────────────────────────────────────────

@dataclass
class CandleBacktestResult:
    """Results from a candle-based backtest."""
    experiment_id: str
    config: Dict
    coin: str
    timeframe: str
    candle_count: int

    # Metrics
    total_trades: int = 0
    winning_trades: int = 0
    losing_trades: int = 0
    win_rate: float = 0.0
    total_pnl: float = 0.0
    total_pnl_pct: float = 0.0
    max_drawdown_pct: float = 0.0
    sharpe_ratio: float = 0.0
    sortino_ratio: float = 0.0
    calmar_ratio: float = 0.0
    profit_factor: float = 0.0
    avg_trade_pnl: float = 0.0
    best_trade_pnl: float = 0.0
    worst_trade_pnl: float = 0.0
    avg_hold_candles: float = 0.0
    total_fees: float = 0.0

    # Curves (numpy → list for serialization)
    equity_curve: List[float] = field(default_factory=list)
    drawdown_curve: List[float] = field(default_factory=list)

    # Trade log
    trades: List[Dict] = field(default_factory=list)

    # Timing
    duration_seconds: float = 0.0
    candles_per_second: float = 0.0

    def summary(self) -> Dict:
        return {
            "experiment_id": self.experiment_id,
            "coin": self.coin,
            "timeframe": self.timeframe,
            "candles": self.candle_count,
            "trades": self.total_trades,
            "win_rate": f"{self.win_rate:.1f}%",
            "pnl": f"${self.total_pnl:+,.2f}",
            "pnl_pct": f"{self.total_pnl_pct:+.1f}%",
            "max_dd": f"{self.max_drawdown_pct:.1f}%",
            "sharpe": f"{self.sharpe_ratio:.3f}",
            "calmar": f"{self.calmar_ratio:.3f}",
            "profit_factor": f"{self.profit_factor:.2f}",
            "speed": f"{self.candles_per_second:,.0f} candles/s",
        }


# ─── Signals to orders ───────────────────────────────────────────

_NEEDS_HLV = {"vwap_reversion", "volume_breakout"}
_NEEDS_HL = {"breakout", "stochastic", "adx_trend", "supertrend", "ichimoku"}


def strategy_signals(strategy: str, high: np.ndarray, low: np.ndarray, close: np.ndarray,
                     volume: np.ndarray, cfg: CandleBacktestConfig) -> np.ndarray:
    """+1 / -1 / 0 per candle, each known only at that candle's close."""
    fn = STRATEGY_MAP.get(strategy)
    if fn is None:
        raise ValueError(f"Unknown strategy: {strategy}. Available: {list(STRATEGY_MAP.keys())}")
    if strategy in _NEEDS_HLV:
        return fn(close, high, low, volume, cfg)
    if strategy in _NEEDS_HL:
        return fn(close, high, low, cfg)
    return fn(close, cfg)


def signal_orders(coin: str, timestamps: np.ndarray, signals: np.ndarray, interval_ms: int,
                  cfg: CandleBacktestConfig, tag: str = "") -> List[Order]:
    """Turn candle signals into orders stamped with each candle's close time."""
    exits = Exits(stop_pct=cfg.stop_loss_pct, target_pct=cfg.take_profit_pct,
                  trail_pct=cfg.trailing_stop_pct, trail_after_pct=cfg.trailing_stop_pct)
    leverage = float(cfg.max_leverage)
    return [
        Order(coin, int(signals[i]), int(timestamps[i]) + interval_ms, cfg.position_size_pct * leverage,
              exits, leverage=leverage, tag=tag)
        for i in np.flatnonzero(signals)
    ]


# ─── Core Engine ─────────────────────────────────────────────────

class CandleBacktester:
    """
    Candle-based backtester for one coin.

    Workflow:
      1. Convert candle list to numpy arrays (one-time cost)
      2. Generate the signal array
      3. Send the signals to the shared simulator as orders
      4. Compute metrics from its trades and equity curve
    """

    def __init__(self, cfg: CandleBacktestConfig = None):
        self.cfg = cfg or CandleBacktestConfig()

    def run(self, candles, strategy: str = None,
            coin: str = None, experiment_id: str = None,
            market: Optional[Market] = None) -> CandleBacktestResult:
        """
        Run backtest on candle data.

        Args:
            candles: List of Candle objects OR dict with numpy arrays
            strategy: Override strategy name
            coin: Coin label
            experiment_id: Optional experiment ID
            market: Finer bars and funding to execute on, e.g. ``History.market()``.
                Without it, orders execute on the signal candles themselves.
        """
        t0 = time.time()

        strat = strategy or self.cfg.strategy
        if experiment_id is None:
            experiment_id = f"cbt_{strat}_{int(time.time())}"

        # Convert to numpy arrays
        if isinstance(candles, dict):
            ts = candles["timestamp_ms"]
            open_ = candles["open"]
            high = candles["high"]
            low = candles["low"]
            close = candles["close"]
            volume = candles["volume"]
            coin = candles.get("coin", coin or "UNKNOWN")
            tf = candles.get("timeframe", "1h")
        else:
            # List of Candle objects
            if not candles:
                return CandleBacktestResult(
                    experiment_id=experiment_id, config=self.cfg.to_dict(),
                    coin=coin or "UNKNOWN", timeframe="?", candle_count=0)

            coin = coin or candles[0].coin
            tf = candles[0].timeframe
            ts = np.array([c.timestamp_ms for c in candles], dtype=np.int64)
            open_ = np.array([c.open for c in candles], dtype=np.float64)
            high = np.array([c.high for c in candles], dtype=np.float64)
            low = np.array([c.low for c in candles], dtype=np.float64)
            close = np.array([c.close for c in candles], dtype=np.float64)
            volume = np.array([c.volume for c in candles], dtype=np.float64)

        n = len(close)
        logger.info(f"Running {strat} backtest on {coin} {tf}: {n:,} candles")

        signals = strategy_signals(strat, high, low, close, volume, self.cfg)
        trades, equity = self._simulate(open_, high, low, close, ts, signals, market=market)

        # Compute metrics from equity curve
        equity_arr = np.array(equity)
        result = self._compute_metrics(
            trades, equity_arr, ts, n,
            experiment_id, coin, tf, time.time() - t0
        )

        logger.info(
            f"Backtest done: {result.total_trades} trades, "
            f"PnL=${result.total_pnl:+,.2f} ({result.total_pnl_pct:+.1f}%), "
            f"Sharpe={result.sharpe_ratio:.3f}, "
            f"MaxDD={result.max_drawdown_pct:.1f}%, "
            f"{result.candles_per_second:,.0f} candles/s"
        )

        return result

    def _simulate(self, open_: np.ndarray, high: np.ndarray, low: np.ndarray, close: np.ndarray,
                  timestamps: np.ndarray, signals: np.ndarray, market: Optional[Market] = None,
                  ) -> Tuple[List[Dict], List[float]]:
        """Run the signals through the shared simulator. Returns (trades, equity per candle)."""
        cfg = self.cfg
        timestamps = np.asarray(timestamps, dtype=np.int64)
        interval = int(_infer_interval_ms(timestamps))
        leverage = float(cfg.max_leverage)
        result = simulate(
            {"coin": market or Market(timestamps, open_, high, low, close)},
            signal_orders("coin", timestamps, signals, interval, cfg),
            capital=cfg.initial_balance,
            costs=Costs(fee_bps=cfg.taker_fee_bps, slippage_bps=cfg.slippage_bps,
                        assumed_funding_bps_8h=cfg.funding_rate_8h * 1e4 if cfg.funding_enabled else 0.0),
            # A position closed during a candle does not re-enter on that candle's signal.
            limits=Limits(max_positions=1, max_exposure=float("inf"), cooldown_ms=interval, max_delay_ms=interval),
            start=int(timestamps[0]), end=int(timestamps[-1]) + interval,
            curve_time=timestamps + interval,
        )
        trades = []
        for t in result.trades:
            size = t["quantity"] / leverage
            entry_idx, exit_idx = (int(np.searchsorted(timestamps, t[k], side="right")) - 1
                                   for k in ("entry_time", "exit_time"))
            exit_notional = t["quantity"] * t["exit_price"]
            trades.append({
                "entry_idx": entry_idx,
                "exit_idx": exit_idx,
                "side": t["side"],
                "entry_price": t["entry_price"],
                "exit_price": t["exit_price"],
                "size": size,
                "notional_entry": t["notional"],
                "notional_exit": exit_notional,
                "entry_fee": t["notional"] * cfg.taker_fee_bps / 10_000,
                "exit_fee": exit_notional * cfg.taker_fee_bps / 10_000,
                "funding": t["funding"],
                "pnl": t["net"],
                "pnl_pct": t["net"] / (t["entry_price"] * size) * 100,
                "exit_reason": t["reason"],
                "intrabar_ambiguous": t["ambiguous"],
                "hold_candles": exit_idx - entry_idx,
                "entry_ts": t["entry_time"],
                "exit_ts": t["exit_time"],
            })
        return trades, [cfg.initial_balance, *result.curve.tolist()]

    def _compute_metrics(self, trades: List[Dict], equity: np.ndarray,
                         timestamps: np.ndarray, n_candles: int,
                         experiment_id: str, coin: str, tf: str,
                         elapsed: float) -> CandleBacktestResult:
        """Compute all metrics from trade list and equity curve (vectorized where possible)."""
        cfg = self.cfg

        # Basic trade stats
        pnls = np.array([t["pnl"] for t in trades]) if trades else np.array([])
        total_trades = len(trades)
        wins = int(np.sum(pnls > 0)) if len(pnls) > 0 else 0
        losses = int(np.sum(pnls <= 0)) if len(pnls) > 0 else 0
        win_rate = wins / total_trades * 100 if total_trades > 0 else 0

        total_pnl = float(np.sum(pnls)) if len(pnls) > 0 else 0
        total_pnl_pct = total_pnl / cfg.initial_balance * 100

        # Drawdown (vectorized)
        peak = np.maximum.accumulate(equity)
        drawdown = (peak - equity) / np.where(peak > 0, peak, 1)
        max_dd = float(np.max(drawdown)) * 100 if len(drawdown) > 0 else 0

        # Returns for Sharpe/Sortino
        annualization = _bars_per_year(timestamps, tf)
        if len(equity) > 1:
            returns = np.diff(equity) / equity[:-1]
            returns = returns[np.isfinite(returns)]

            std = np.std(returns, ddof=1) if len(returns) > 1 else 0.0
            if len(returns) > 1 and std > 0:
                sharpe = float(np.mean(returns) / std * np.sqrt(annualization))
            else:
                sharpe = 0.0

            downside = returns[returns < 0]
            downside_std = np.std(downside, ddof=1) if len(downside) > 1 else 0.0
            if len(downside) > 1 and downside_std > 0:
                sortino = float(np.mean(returns) / downside_std * np.sqrt(annualization))
            else:
                sortino = 0.0
        else:
            sharpe = sortino = 0.0

        # Calmar ratio: annualized return / max drawdown
        years = 0.0
        if len(timestamps) > 1:
            years = max((float(timestamps[-1]) - float(timestamps[0])) / MS_PER_YEAR, 0.0)
        if years > 0 and cfg.initial_balance > 0 and equity[-1] > 0:
            annual_return_pct = ((float(equity[-1]) / cfg.initial_balance) ** (1.0 / years) - 1.0) * 100.0
        elif years > 0:
            annual_return_pct = -100.0
        else:
            annual_return_pct = total_pnl_pct
        calmar = annual_return_pct / max_dd if max_dd > 0 else 0.0

        # Profit factor
        gross_profit = float(np.sum(pnls[pnls > 0])) if len(pnls) > 0 else 0
        gross_loss = float(np.abs(np.sum(pnls[pnls < 0]))) if len(pnls) > 0 else 0
        profit_factor = gross_profit / gross_loss if gross_loss > 0 else float("inf") if gross_profit > 0 else 0

        # Average trade stats
        avg_pnl = float(np.mean(pnls)) if len(pnls) > 0 else 0
        best_pnl = float(np.max(pnls)) if len(pnls) > 0 else 0
        worst_pnl = float(np.min(pnls)) if len(pnls) > 0 else 0
        avg_hold = float(np.mean([t["hold_candles"] for t in trades])) if trades else 0

        # Total fees
        total_fees = sum(
            t["entry_fee"] + t["exit_fee"] for t in trades
        )

        return CandleBacktestResult(
            experiment_id=experiment_id,
            config=cfg.to_dict(),
            coin=coin,
            timeframe=tf,
            candle_count=n_candles,
            total_trades=total_trades,
            winning_trades=wins,
            losing_trades=losses,
            win_rate=win_rate,
            total_pnl=round(total_pnl, 2),
            total_pnl_pct=round(total_pnl_pct, 2),
            max_drawdown_pct=round(max_dd, 2),
            sharpe_ratio=round(sharpe, 4),
            sortino_ratio=round(sortino, 4),
            calmar_ratio=round(calmar, 4),
            profit_factor=round(profit_factor, 4),
            avg_trade_pnl=round(avg_pnl, 2),
            best_trade_pnl=round(best_pnl, 2),
            worst_trade_pnl=round(worst_pnl, 2),
            avg_hold_candles=round(avg_hold, 1),
            total_fees=round(total_fees, 2),
            equity_curve=equity.tolist(),
            drawdown_curve=(drawdown * 100).tolist(),
            trades=trades,
            duration_seconds=round(elapsed, 3),
            candles_per_second=round(n_candles / elapsed, 0) if elapsed > 0 else 0,
        )

    def run_multi_coin(self, candle_sets: Dict[str, list],
                       strategy: str = None) -> Dict[str, CandleBacktestResult]:
        """
        Run the strategy on several coins, each with its own separate account.
        For one shared account use ``simulator.simulate`` or ``scripts.strategy_check``.

        Args:
            candle_sets: {coin: [Candle, ...]}
            strategy: Strategy to test

        Returns:
            {coin: CandleBacktestResult}
        """
        results = {}
        strat = strategy or self.cfg.strategy

        for coin, candles in candle_sets.items():
            try:
                r = self.run(candles, strategy=strat, coin=coin)
                results[coin] = r
            except Exception as e:
                logger.error(f"Backtest failed for {coin}: {e}")

        return results

    def parameter_sweep(self, candles, param_name: str,
                        values: list, strategy: str = None) -> List[CandleBacktestResult]:
        """
        Run the same backtest with different parameter values.

        Args:
            candles: Candle data
            param_name: Config field to sweep (e.g. "fast_period")
            values: List of values to test

        Returns:
            List of results, one per value
        """
        results = []
        for val in values:
            cfg_copy = CandleBacktestConfig(**self.cfg.to_dict())
            if hasattr(cfg_copy, param_name):
                setattr(cfg_copy, param_name, val)
            else:
                logger.warning(f"Unknown param: {param_name}")
                continue

            bt = CandleBacktester(cfg_copy)
            r = bt.run(candles, strategy=strategy)
            results.append(r)
            logger.info(f"  {param_name}={val}: PnL=${r.total_pnl:+,.2f}, "
                       f"Sharpe={r.sharpe_ratio:.3f}, WR={r.win_rate:.1f}%")

        return results
