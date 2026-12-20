# Exit protection and independent BTC observation

These tools do not place orders. No account keys, existing studies or paper ledgers are needed.

## Offline comparison

From the root with the [previous study](btc-risk-exits.md) available, use new output directories:

```sh
python -m scripts.sol_exit_inputs exit-protection/sol
python -m scripts.run_exit_protection \
  --original btc-entry-validation/data --inputs lower-turnover/inputs \
  --prior lower-turnover/run-v1 --earlier direction-pair/earlier \
  --direction direction-pair/run-v1 --first btc-risk-exits/run-v1 \
  --budget btc-risk-exits/budget-v1 --sol exit-protection/sol --out exit-protection/run-v1
```

The first command pins Binance USD-M archives against their published SHA-256 checksums.
The SOL February and April 2022 monthly candles omit Feb 26-28 and Apr 1-2 respectively.
Use five daily archives for those exact dates; no interpolation. Verify every funding event,
including SOL's 4h and 2h settlement changes during November 2022. The second command
checks the prior source and input pins, records a protocol, then requires the prior BTC
direction and fixed-trail ledgers to match, including stress and open drawdown. No search.

Each account starts at $10,000, with at most 1x exposure. ETH and SOL use their own
completed daily prices, never BTC signals. Keep the previous weekly direction filter
and no re-entry. Dollar half spreads are $0.50, $0.05 and $0.005 for BTC, ETH and SOL;
quantity steps are 0.00001, 0.0001 and 0.01. Fees: 4.5 bps/side. Impact: 1 or 4 bps/side.
Funding uses settlement-bar opens as mark proxies. Apply $20/month once per standalone
account at the end. No actual order book, liquidation, queue position or guaranteed fills.

One unit is the entry-bar open times the larger of the prior 7 and 30 completed daily
log-return standard deviations. Fixed and adaptive trails arm at one favorable unit.
The adaptive width is 0.75 + 0.75 times the nonnegative directional movement divided by
total absolute movement across the six previous four-hour changes (zero for flat prices).
Refresh every four hours. The line starts no worse than the reference open, then ratchets
only toward profit. A completed bar tests the previous line before updating the extreme.
Early protection tests a one-unit adverse close before the trail arms. Signals exit at the
open five minutes after confirmation. Actual modeled losses can exceed the threshold.

Historical runs reuse data; overlapping windows are not additional trades. The leaders
are selected retrospectively. Jan 2022 through Nov 2026, before hosting:

| Asset | Trades | Weekly | Fixed trail | Adaptive | Early only | Adaptive + early |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| BTC | 63 | $13,896 | $14,166 | $15,387 | $10,807 | $11,080 |
| ETH | 73 | $25,468 | $14,095 | $12,157 | $4,822 | $5,204 |
| SOL | 67 | $10,004 | $11,174 | $12,408 | $10,727 | $19,114 |

None passes the minimum 100 trades. Stressed intrabar drawdown for each row's best
policy exceeds 20%. Do not use these results for promotion.

## Forward shadow

Use a new attested release with its full commit hash as the directory name. Never repoint
the study symlink or reuse its state. From that release as root, register once:

```sh
state=/var/lib/hyperliquid-trailing-shadow
python3 -E -s -B -m scripts.run_trailing_shadow register --state "$state"
chgrp hl-trail "$state" "$state/registration.json"
chmod 0750 "$state"
chmod 0440 "$state/registration.json"
chown -R hl-trail:hl-trail "$state/records"
python3 -E -s -B -m scripts.run_trailing_shadow status --state "$state"
```

Use a dedicated unprivileged hl-trail system user and group without a home or login.
Point /opt/hyperliquid-trailing-shadow/current to this release before enabling the
hyperliquid-trailing-shadow timer and service in deploy/research. Retain the registration
digest and source off host. Only public Binance USD-M BTCUSDT GETs are used. The trigger
is checked once per five-minute interval with minute retries. Week one begins next
Monday UTC with at least five minutes' notice. The 52-week test compares the original
weekly exit with the **fixed** 100% and 50% trails. No adaptive rule was substituted.

Record 31 completed daily candles and a durable decision before the entry boundary.
Active weeks record each completed five-minute candle, the prior line response and exit
time before the next open. Continue recording through the original exit for a matched
control. Fetch the 20 eight-hour rates at week close. Missed deadlines, incomplete receipts
and feed errors are not backfilled. Price the recorded schedules only after the last week
and one response interval. A gap blocks the complete-account report; no automatic approval.
A year of weekly observations alone cannot establish 100 trades.

## Rollback volume

Install hyperliquid-rollback-mount.service and .timer with the root-owned release at
/opt/hyperliquid-rollback-mount/current. Keep the restricted UUID-based ext4 fstab entry.
The check retries the systemd mount after 45 seconds and every three minutes. It never
formats, unmounts or covers a populated directory. A mismatched device label, unsafe path,
unexpected options or absent volume requires investigation. This protects late attachment,
not filesystem capacity. The main disk and rollback volume have separate free-space limits.
