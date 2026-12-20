# BTC, ETH and SOL in one account

Research only. Use the same inputs as [exit protection](exit-protection.md).
These rule choices use prior historical results; no backtest window is unseen.

```sh
python -m scripts.run_shared_portfolio \
  --original btc-entry-validation/data --inputs lower-turnover/inputs \
  --prior lower-turnover/run-v1 --earlier direction-pair/earlier --direction direction-pair/run-v1 \
  --sol exit-protection/sol --parent exit-protection/run-v1 --out shared-portfolio/verified-v1
```

The replay verifies prior sources, manifests and complete single-asset control ledgers.
Each policy starts with one $10,000 cash balance. The same weekly entries use separate
completed market histories. A missing signal leaves its budget in cash. All entries
use the same starting equity, round quantities down and reserve entry fees; early
exits do not free up additional signals. Idle cash earns zero. No leverage, orders,
intrabar stop fills or liquidation model. Each period resets; periods overlap.

- Weekly and fixed controls each cap every asset at one third. They use the same
  exit on all assets: scheduled end or the previous fixed trail.
- Selected uses BTC adaptive, ETH weekly and SOL adaptive with early protection.
  Equal budgets are one third, half budgets one sixth per asset. Reduced uses
  20/20/10 percent, quarter uses 10/10/5 percent. These are ceilings, not targets.
- Guarded starts from 20/20/10. Estimate portfolio variance from the larger of
  7- and 30-day volatility, using 30 completed daily returns for pair correlations.
  Include positive signed covariance, never credit a hedge for negative covariance.
  Scale down above 2% forecast weekly volatility, then linearly reduce entry sizing
  between 4% and 8% loss from the running peak. At an 8% closing loss, stop new entries
  and schedule exits for five minutes after confirmation or the earlier existing exit.
  No automatic restart. Overhead continues, so this is not a drawdown guarantee.

Mark the whole open book every five minutes after scheduled exits and funding. The
conservative drawdown bound assumes simultaneous favorable extremes followed by
simultaneous adverse extremes, using hypothetical liquidation prices including costs.
Different symbols' extremes need not occur together. Base and stress are before hosting,
with 1 or 4 bps impact per side and the previous 4.5 bps fee, spread and funding model.
The billed scenario pays one $20 invoice per month in advance directly out of the
stressed account. Single-asset reference results retain their original end-of-run
hosting convention. Concentration replay removes the best five positive stressed
weeks as groups and recomputes billed sizing, funding, drawdown and shutdown.

Jan 2022 through Nov 2026: 203 fills over 113 active weeks. The 10/10/5 account
finished at $12,242.91 base and $10,829.22 stressed with monthly invoices. Drawdown
was 6.73% and 8.59%, respectively. Omitting the five best weeks left $9,566.34.
Jan 2024 through Nov 2026: $10,111.34 billed and 7.84% drawdown. The guard alone
was insufficient: its 59-month billed account stopped trading in September 2023
and declined to $8,770.05 including continuing hosting. Do not promote any result.

## Independent forward protocol

From an attested, full-commit release, use a fresh system user and group hl-portfolio
(no login/home), a dedicated /opt/hyperliquid-portfolio-shadow/current link and new
state. Do not reuse or repoint a running registration. Run once as root:

```sh
state=/var/lib/hyperliquid-portfolio-shadow
python3 -E -s -B -m scripts.run_portfolio_shadow register --state "$state"
chgrp hl-portfolio "$state" "$state/registration.json"
chmod 0750 "$state"
chmod 0440 "$state/registration.json"
chown hl-portfolio:hl-portfolio "$state/records" "$state/records/shadow.db"
python3 -E -s -B -m scripts.run_portfolio_shadow status --state "$state"
```

Retain the registration SHA-256 and source off host. Install the portfolio shadow
service and timer under deploy/research. The timer checks each minute, fetching only
when a decision or mark is due. Primary: quarter. Comparisons: weekly, selected and
guarded. Each uses one separate $10,000 stressed, billed portfolio. Only public
Binance USD-M GETs are allowed by the client. The first Monday after registration
with at least five minutes of lead begins 52 weeks. The log records completed daily
and four-hour history, five-minute marks while exposed, hourly funding checks,
post-commit timestamps and replay digests. A missed deadline, funding frequency
change or history mismatch invalidates the path; investigate and use a new window
instead of backfilling. The status command exposes coverage, not interim performance.
Only after the final week plus five minutes does the service replay the receipts and
publish records/final.json. No live or paper approval is granted.
