# Signal recorder

Prices alone cannot test every signal. The trades of a wallet can be looked up
([copying wallets](copying-wallets.md)), but not which wallets the bot would have chosen that day.
Deribit publishes past option trades, but not how many contracts were open then. And nobody can say
afterwards what the LLM filter would have said. The recorder keeps all of it from now on, including
signals the bot ignored, so the [strategy check](strategy-check.md) can judge each source later. It
only observes: it never places, changes or blocks a trade.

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
| `copy_trade` | Every change in a followed wallet's positions, including exits | Every followed wallet is checked at least once a minute |
| `options_flow` | Each scan's net direction for BTC and ETH | Also when below the trading threshold |
| `llm_approved`, `llm_rejected` | Each LLM filter verdict | Judge both: the filter helps only if approved does better |

Files of versions before 28 December 2026 also hold `polymarket` and `whale_trade`, two sources that were
[tested and taken out](strategy-check.md#polymarkets-odds-and-large-trades-28-december-2026).

Once a day it also keeps the full list of wallets that were considered, chosen or not, with
their statistics that day. Testing only the wallets that were chosen would make copying look
better than it is.

Ranked strategies are already in the decision journal, and those of the former Arena can be rebuilt from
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
