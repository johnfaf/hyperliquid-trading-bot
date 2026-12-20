# Portfolio breadth and Hyperliquid execution checks

Research only. No strategy promotion, background worker, account transfer or
mainnet write capability in this release. Existing paper services are unchanged.

## Single shared account

Each row resets one $10,000 account across BTC, ETH and SOL. Jan 2022 through
Nov 2026, 59 months, no leverage. Net of trading costs and 59 monthly charges of
$20. Stressed replay uses 4 bp impact per side plus modeled half spreads,
4.5 bp perp and 7 bp spot taker fees, and historical signed funding. Normal
uses 1 bp impact. Peak-to-trough drawdown includes simultaneous favorable
then adverse five-minute extrema, not just end-of-week balances.

| Policy | Final USD | CAGR | Drawdown | Two-week return | Two-week DD |
|---|---:|---:|---:|---:|---:|
| Prior equal thirds | 18,900.09 | 13.82% | 26.88% | 4.38% | 10.24% |
| Prior 10/10/5 | 10,829.22 | 1.63% | 8.59% | 0.88% | 3.03% |
| ETH relative strength | 20,893.96 | 16.17% | 31.55% | 7.86% | 12.55% |
| Cash and carry | 8,909.03 | -2.32% | 10.91% | -0.20% | 0.20% |
| Breadth | 21,336.69 | 16.67% | 24.80% | -0.15% | 8.71% |
| Drawdown sizing | 9,508.57 | -1.02% | 13.45% | 4.35% | 6.90% |
| Combined (primary) | 9,301.80 | -1.46% | 12.46% | -0.15% | 8.71% |

The two-week extension starts Nov 30, 2026 00:00 UTC, ends Dec 14 exclusive,
resets to $10,000 and pays one Dec 1 invoice. The prior simulation's final
traded week ended Nov 29. Nov 30 is in the existing input archive. December
files were obtained after rules were locked. This is a short chronological
check, not independent prospective evidence or a forecast. No annualization.
The prior windows overlap and informed the hypotheses.

- ETH: assign 20/60/20 instead of thirds when the ETH signal's signed seven-day
  excess return vs the average of BTC and SOL is positive. Idle seats stay cash.
- Carry: paired long spot and short perp of equal quantity, both fully reserved.
  Require positive preceding seven-day funding, nonnegative perp premium and
  sum at least 42 bp. Exclude Monday's pending funding. Historical basis
  convergence is not guaranteed. Count each hedge as one trade; no borrowing.
  The 33 hedges earned $89.03 before hosting on the billed path. Separate
  spot and perp margin, liquidation, token conversion and legging risks are not
  modeled; the proxy is not a live executable spread.
- Breadth: at least four of ADA, BNB, DOGE, LINK, LTC and XRP agree on both
  seven- and 30-day direction. These six do not trade. Apply to the original
  directional signals, with unchanged exits. Fixed constituents risk survivorship bias.
- Drawdown sizing: re-evaluate at each Monday's open before new orders. Scale
  to 50%, 25%, 10% of original sizes at 3%, 5%, 7% losses from actual account
  highs. Recover one tier at a time below 6%, 4%, 2% respectively. This is not
  an intraday hard stop. Bills and the past peak can impede recovery.
- Combined: breadth-confirmed trend plus ETH tilt, idle slots eligible for
  carry, whole book subject to drawdown sizing. Minimum exposure tier for 251
  of 256 weeks. Both original controls must reproduce every fill.
- Exploratory after scoring: scale only breadth to 75%, 50%, 25% of each
  original seat. Respectively: 11.86% / 19.74%, 7.05% / 14.40%,
  2.26% / 8.77% annual growth / DD. No tuning on the two-week extension.

[Binance historical archives](https://github.com/binance/binance-public-data)
are proxies, not Hyperliquid quotes. Spot milliseconds switch to microseconds
in 2025. The March 2023 spot trading halt is not filled in: required missing
marks abort. Daily December candles use published checksums and funding uses
the public futures API. [Modeled fees](https://hyperliquid.gitbook.io/hyperliquid-docs/trading/fees)
are not an observed user tier.

## Reproduce offline

Using the same evidence root as [the preceding study](portfolio-walk.md), with
the verified spot archives, the original protocol in portfolio-breadth/run-v1,
and the pinned extension already present. Replace OUT and SIZE with new paths.

```sh
python -m scripts.run_portfolio_breadth ROOT ROOT/portfolio-breadth OUT --extension-pin 4db5dcd1bf619c91fd881dc9a771e49502258751ca007db436315e484522ab9a
python -m scripts.score_breadth_size ROOT OUT SIZE
```

The first attempt stopped on a renamed control metric before publishing scores.
The runner checks that the original protocol matches except for that runner
file. Source hashes include the entire strategy. The scoring script expects
the exact published parent. New captures use scripts.portfolio_spot_inputs
and omit --extension-pin; they are new experiments, not the original holdout.

- Initial rules: 84bc4fe050ff2ac9e5212cd9fe8d0d058c75020f780d1f8f78d724ff7ba603f3
- Spot manifest: e8d50a10e595508da12638a1daa8b4a25a222d516d34effb38ee92fbeb6bbfa5
- Portfolio evidence: e26e22831d858dac05c5d75fca661380a1ca22f2491d998cfb731a5ec280dea7
- Sizing evidence: 793d92edd36226b9e4dabd383ecb76b2d38d3dfbec2cf2df844968fc4dbb3fa1

## Hyperliquid drill

Use a local terminal with the locked project dependencies installed. ACCOUNT
is the public trading account address, not an agent address. Checks read
fresh order books, account role, balances, named agent availability, positions
and open orders. They do not import trading credentials.

```sh
python -m scripts.check_hyperliquid_execution --network mainnet --account ACCOUNT
python -m scripts.check_hyperliquid_execution --network testnet --account ACCOUNT
```

Use a dedicated testnet account with mock funds only. See
[testnet faucet eligibility](https://hyperliquid.gitbook.io/hyperliquid-docs/onboarding/testnet-faucet).
Approve a fresh **named testnet API agent** in the
[testnet UI](https://app.hyperliquid-testnet.xyz/API). Keep the master key,
seed phrase and all mainnet keys out of this process. Do not paste keys in
chat or command arguments. Stop other writers on that testnet account.

```sh
python -m scripts.check_hyperliquid_execution --account ACCOUNT --action testnet-round-trip --coin BTC --journal drill.db
python -m scripts.check_hyperliquid_execution --account ACCOUNT --action reconcile --journal drill.db
```

Only the explicitly confirmed interactive testnet command prompts for the
testnet agent key. Requires flat inventory, no open orders and at least $30
of available test funds. One IOC buy up to $15, then a reduce-only IOC exit
for the confirmed quantity. Uses a separate testnet signing context and fixed
testnet exchange URL. Never changes leverage. Keep the SQLite journal. An
error, timeout, partial close or crash can leave a test position open. Check
the venue manually, cancel any remaining orders and flatten if necessary.
Reconciliation never resends. Do not discard an unresolved journal or start
a second drill. A testnet pass is not an authorization for live trading.
See [rollout gates](LIVE_AND_STOCK_ROLLOUT.md).
