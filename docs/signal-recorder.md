# Signal recorder

Copy trading, options flow, Polymarket, whale prints, liquidation signals and the LLM filter
cannot be tested on past prices, because nothing else keeps what they saw. The recorder keeps
it from now on, including signals the bot ignored, so the [strategy check](strategy-check.md)
can judge each source later. It only observes: it never places, changes or blocks a trade.

It is on by default and starts with the bot. There is nothing to run.

## Check that it is working

```bash
python -m scripts.strategy_check recorded --signals /data/bot.signals.sqlite3
```

The bot's own log also has a `Signal log` line every trading cycle, and warns
`Signals are NOT being recorded` if writing fails.

## Judge a source

Wait until the first command says there is enough, download price history that covers the
recorded dates (only complete months are available), then:

```bash
python -m scripts.strategy_check run --strategies recorded:copy_trade --signals /data/bot.signals.sqlite3
```

The rules for passing are the same as for any strategy. Expect to need three to six months:
the check wants 30 trades in each of two periods, and more to tell skill from luck. A copied
position is held until the source wallet was seen to close or halve it, or for
`--max-hold-hours` (24). One position per coin is held at a time.

## What is kept

| Source | What | Good to know |
|---|---|---|
| `copy_trade` | Every change in a followed wallet's positions, including exits | The top 10 wallets are checked every minute, others less often |
| `golden_copy` | The same for golden wallets | The bot's own golden signals have no exits |
| `options_flow` | Each scan's net direction for BTC and ETH | Also when below the trading threshold |
| `polymarket` | Each signal, its market and probability | Raw odds are still deleted after `POLYMARKET_HISTORY_RETENTION_DAYS` |
| `whale_trade` | Each large print, once | |
| `liquidation` | Each reversal signal with its stop and target | |
| `llm_approved`, `llm_rejected` | Each LLM filter verdict | Judge both: the filter helps only if approved does better |

Once a day it also keeps the full list of wallets that were considered, chosen or not, with
their statistics that day. Testing only the wallets that were chosen would make copying look
better than it is.

Ranked strategies are already in the decision journal, and arena agents can be rebuilt from
prices, so neither is recorded here.

## How it stays honest

- Each signal keeps the time it was first known. Rows cannot be changed or deleted.
- An exit is recorded only after a successful look at the wallet. A failed request is not an exit.
- Positions that were already open when a wallet was first seen are marked and not judged.
  Neither are changes first noticed after more than 15 minutes without a look.
- Each day keeps how many cycles the bot ran, so a gap is not mistaken for a quiet market.

## Storage and settings

The file sits beside the bot's database (`bot.db` gives `bot.signals.sqlite3`) and grows by
up to about 1 MB on a busy day. The off-host capture and VPS rollout backups include it.
**On a host without a persistent volume it is lost on redeploy, like the database.**

| Variable | Default | |
|---|---|---|
| `SIGNAL_LOG_ENABLED` | `true` | Turn recording off |
| `SIGNAL_LOG_MIN_FREE_MB` | `1024` | Stop recording below this much free disk, to protect trading |
