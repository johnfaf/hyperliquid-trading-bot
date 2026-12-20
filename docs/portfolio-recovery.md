# Shared recovery study and mainnet pilot preparation

Each policy starts with one unlevered $10,000 account across BTC, ETH and
SOL. No live promotion. The new forward service uses public information only.

## Historical comparison

Jan 2022 to Nov 2026, 59 months. USD-M archive and spot hedges, signed
funding, half spreads, 4 bp impact each side, 4.5 bp perpetual and 7 bp spot
taker costs, $20 billed in advance each month. Include open trades in the
full-book drawdown using joint favorable then adverse five-minute extremes.
The 1 bp normal-impact case and higher fee case are separate. Windows
overlap and ideas reuse the data; these are not prospective returns.

| Policy | Ending USD | CAGR | Max DD | CAGR with 11.17 bp perp cost |
|---|---:|---:|---:|---:|
| Combined, prior benchmark | 23,691.13 | 19.18% | 29.61% | 17.06% |
| Prior volatility-scaled persistent breadth | 12,734.64 | 5.04% | 17.51% | 4.21% |
| Step recovery | 19,363.19 | 14.38% | 25.03% | 12.74% |
| Volatility cap on combined | 14,559.34 | 7.94% | 22.57% | 6.61% |
| Recovery plus volatility cap (primary) | 13,825.05 | 6.81% | 17.28% | 5.26% |
| Reserve near loss limit | 8,446.03 | -3.38% | 18.37% | -3.42% |
| Per-asset risk cap | 13,434.94 | 6.19% | 14.75% | 5.23% |
| Fixed 75% of combined | 18,867.96 | 13.78% | 23.65% | 12.26% |
| Fixed 50% | 14,840.81 | 8.36% | 17.24% | 7.38% |
| Fixed 25% | 11,521.54 | 2.92% | 10.32% | 2.45% |
| Fixed 20% | 10,934.13 | 1.83% | 8.87% | 1.46% |

- Combined keeps the prior breadth, relative ETH weight, conditional hedged
  carry, and individual trade exits. The benchmark has no weekly loss brake.
  The second control uses persistent breadth and 1.5% daily volatility sizing.
- Step recovery starts at 100%, cuts one 25-point tier on a losing active
  week with 4% or worse account loss from peak or at least 2% weekly trading
  loss, two tiers at 7% from peak, floor 25%. One net profitable active week
  restores one tier. The account peak never resets. The primary adds a 2%
  daily volatility budget before multiplying by the recovery tier.
- Reserve allocates remaining room above 90% of peak, after three bills,
  across two weekly standard deviations. It can stop taking trades, but
  invoices continue. A sizing budget cannot guarantee a drawdown ceiling.
  Per-asset risk cap limits each directional seat to 0.6% daily risk.
  Assume no diversification benefit; hedged basis risk proxy is 0.5% daily.
- Fixed allocation sensitivities are exploratory, not a selected optimum.
  They replay identical signals, including entry sizing and fee rounding.
  No full-window policy reached 10% annual growth below 10% drawdown.
- The mainnet replay covers Dec 7-13 only. Capture includes mapped spot
  USDC pairs, mainnet perpetual breadth, lagged basis and prior hourly
  funding. Model fees and execution; no claim of actual fills. The source
  checks reject gaps and force matching benchmark fills. One week cannot
  establish viability. See also [prior results](portfolio-intraday.md).

## Reproducibility

Use the pinned input root from the prior studies, the stored native.json
and fresh output directories. Do not regenerate a time-limited archive to
replace a missing input.

```sh
python -m scripts.run_portfolio_recovery ROOT ROOT/portfolio-recovery/native.json OUT
python -m scripts.score_recovery_sizes ROOT OUT SIZE
```

- Native snapshot: f60b5c04aa8610b357589377636ed4d80f8ecdf83e6da737ffc366220326dd18
- Recovery evidence: 0e448c776d9dc2c72a57cbeba2a6833f7aa73292fb549a66bee642193281d2f4
- Size evidence: 8427fe04336a5ab51cf024a716ab7b3dfd407a8c98d7cbfdc0d8343dca19f070

## Mainnet observation

A separate 52-week registration pins the release, public feed, four
policies and $10,000 per book. On Monday UTC the previous week is settled
using five-minute candles, spot pairs and hourly funding. Hash the new plans
before Monday 00:05 UTC. The service records the plan and inputs, never
submits an order. A missed deadline invalidates the sequence. It is not a
real-time order simulator. Report checkpoints every 13 completed weeks after
replaying all decisions. The feed uses wrapped spot tokens as proxies;
it does not validate custody, conversion, borrow, liquidation or legging risks.

The service expects a root-owned /etc/hyperliquid-recovery-shadow.env with
RELEASE (immutable absolute path ending in the full commit ID), IMAGE
(local pinned Docker image ID with locked dependencies), RECORDER_UID
(dedicated numeric uid:gid). No keys or exchange configuration. Register
once in a new state directory with the release mounted at its original
absolute path, then make registration read-only and leave only records/
writable to the dedicated user. Run status or report with the same image
and a read-only state mount. Do not reset an interrupted study.

## Mainnet pilot boundary

No release or risk approval. The pilot is preflight and halt rehearsal
only. Its CLI cannot sign, transmit, transfer or close positions. A passed
technical check does not override a failed performance review.

```sh
python -m scripts.audit_builder_fees --account PUBLIC_ADDRESS
python -m scripts.mainnet_pilot status --account PUBLIC_ADDRESS --state STATE
python -m scripts.mainnet_pilot rehearse --account PUBLIC_ADDRESS --limits PROPOSAL.json --state STATE
python -m scripts.mainnet_pilot halt --state STATE
```

Only public addresses. Keep account identifiers and local reports out of git.
The optional proposal has exactly capital_usd, entry_usd, total_loss_usd,
coin and agent (public named agent address). No approved defaults.
Rehearse checks a synthetic loss at the proposed threshold. Halt is a
persistent local interlock for the pilot, **not** an exchange-side cancel or
flatten. It does not affect other workers. A separate future authorization
and supervised, tested live release would be required.

Before live consideration: independent risk review and completed observation,
dedicated flat agent and account, explicit capital, notional and cumulative
loss limits, one instrument, no leverage, fresh depth and fees, persisted
order ID, exchange-side protective stop, no resend on uncertain outcome,
manual emergency access, reduce-only flatten and verify venue inventory
and fills. Follow [rollout requirements](LIVE_AND_STOCK_ROLLOUT.md).

The order path refuses builder instructions and approvals before signing.
This is not account-wide revocation. Historical fee includes builderFee;
never sum both. Transaction hashes of resting fills can identify the other
account and must not be used as proof of builder identity. Match those
against the [builder fills archive](https://hyperliquid.gitbook.io/hyperliquid-docs/trading/builder-codes)
by account, market, second, side, price, quantity and fee.
