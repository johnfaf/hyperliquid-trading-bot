# HL Trade Map for TradingView

HLTradeMap.pine is a Pine v6 overlay, not a trading strategy or order interface.
Paste it into a new TradingView Pine Editor indicator and add it to the chart.
The public template has **no private history**. Only an exported snapshot
contains log and replay markers. Do not publish or commit private exports.
Pasting a private script into TradingView shares its contents with TradingView.

## Sources

- **Paper log**: read-only paper_trades, excluding rows marked live_mirror.
  Does not establish real exchange fills. Open trades have no exit event.
  Markers are placed on the containing candle. Match numbers per symbol,
  and hover for UTC timestamps, recorded prices and net P&L at exit.
  Use a 15-minute or hourly chart. A dotted stem joins an offset label to
  its original price when several fills occupy one candle.
- **Dynamic ETH replay**: the verified BTC/ETH/SOL stressed dynamic ETH
  historical book from the investment study. The entry is the 00:05 UTC
  Monday simulated fill, not the 00:00 decision. HEDGE means short perp
  plus matched spot; P&L is joint, before account hosting. Use daily or
  four-hour charts to cover January 2022 through November 2026.
- **Signals**: reconstruct the directional portion of dynamic ETH. Use
  standard 5m candles on BINANCE:BTCUSDT.P, BINANCE:ETHUSDT.P or
  BINANCE:SOLUSDT.P. Daily Binance perp direction requires the 30-day
  threshold, 7-day confirmation, moving average order and directional
  efficiency. Four of ADA, BNB, DOGE, LINK, LTC and XRP spot markets
  must agree. The Data Window shows the unused-seat-aware allocation
  after ETH tilt and three-day confirmation. BTC uses an adaptive trail,
  ETH a weekly exit and SOL the trail plus early protection. Stops inspect
  the preceding line, then ratchet. Exit at the second subsequent bar open,
  or Sunday 23:55 UTC if earlier. Prices use modeled spreads and 4 bp impact.
  Only confirmed bars publish model alerts. Alerts therefore arrive after
  the displayed bar open, not as orders at that price. No reconstructed
  funding hedges or other paper worker strategies. Results may differ on
  other feeds or partial weeks. Invalid gaps discard the active model state.

Only timestamps inside loaded bars are drawn. Use a longer chart interval
for older logs; the history is not synchronized automatically. Matching is
by base coin. Only view USD-like quotes with matching unit conventions.

## Refresh privately

Run locally from the repository root with an existing paper database or a
verified study folder, or both. Use an output path outside the repository.
The command refuses to replace an existing file.

```sh
python -m scripts.export_tradingview --paper-db /private/bot.db --study /private/portfolio-investment/run-v1 --output /private/map.pine
```

Snapshots are limited to 250 trades per asset per source. Entry and exit
events are processed independently and do not supply model inputs. No
exchange keys or dashboard credentials are needed. The optional
--paper-json switch prints the whitelisted paper fields only, for private
transfer. Treat any exported events as sensitive.
