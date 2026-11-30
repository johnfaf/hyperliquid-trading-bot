# Scalping paper ledger review, November 30, 2026

**Research worth doing; not ready to size up.** The dashboard's scalping
label pools incompatible routes. The table below uses the separate
closed positions from the paper ledger, not live broker fills.

| Route | Paper closes | Wins | Recorded net | Without best | Without two best |
|---|---:|---:|---:|---:|---:|
| Direct strategy | 8 | 6 | +$64.07 | +$6.50 | -$33.61 |
| Arena champion | 9 | 3 | -$1.11 | -$9.68 | -$18.11 |

All eight direct closes were **BTC shorts**. Their median holding time
was 12.81 hours, so the evidence relates to a multi-hour directional
setup, not fast two-sided scalping. The first two highest gains were
$57.57 and $40.11. The Arena route is not a replication of the direct
route: its ledger included seven BTC and two ETH closes, with a median
4.99-hour hold.

The direct paper ledger recorded $7.98 of fees, $4.46 of modeled
slippage, and $0.09 net funding credit. Recorded net already includes
the modeled costs, so do not subtract them a second time. An additional
16-basis-point round-trip stress left +$48.83 for all direct closes,
and -$6.92 without its best stressed close. Median modeled position
notional was $1,102.26, so these totals are not directly comparable to
the $75 breakout research sleeve. The figures remain exploratory
because five of the eight lacked verifiable funding coverage.

Only **three direct closes, net +$6.92**, met the existing exact rule
version and cost-evidence checks. The older champion backtest recorded
-$75.18 across 130 trades and is not a like-for-like forward validation.
Keep the live gate unchanged. The next valid test for this route is a
separate forward BTC-short cohort with consistent sizing, exact rule
fingerprints, executable quotes, verified funding, and matched neutral
short exposure. Do not pool it with the Arena variant or select it on
the basis of the largest winners.
