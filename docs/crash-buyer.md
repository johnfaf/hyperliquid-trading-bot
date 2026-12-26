# Crash buyer

Buys market-wide crashes and sells a day later. It is the only strategy in this repository
that passes the [strategy check](strategy-check.md). **It cannot trade real money.** It runs on paper, or
with [test orders](#test-orders) on Hyperliquid's test network, which uses play money.

## The rule

Once a minute it compares each price with its own average over the last hour.

| | |
|---|---|
| Buy when | Bitcoin is at least 2 normal hourly moves below its average, **and** a coin is at least 6 of its own normal moves below its average |
| Coins | The 20 most traded on Hyperliquid, by median daily volume over 30 days |
| Size | 2.5% of the account per coin, one position per coin, so never more than half of the account |
| Sell | After 24 hours |
| Loss limits | Down 15% from the start: half-size buys. Down 30%: sell everything and stop for good |

A normal move is the standard deviation of hourly returns over the last 30 days. In late 2026
that means Bitcoin about 1% below its hourly average and most large coins 4% to 6% below theirs.

The idea is that forced selling in a crash pushes prices too low for a few hours. A coin that
crashes while Bitcoin is calm is left alone: those often keep falling, some by over 90%. There is
no stop-loss, because it would sell into the same crash: in the tests every stop from 5% to 50%
lowered the return, and a 5% stop wiped it out. The small size limits the loss instead.

## Evidence (25 December 2026)

The two thresholds were picked on 2020 to 2022 and then tried on 2023 to November 2026. All 474
coins that were ever among the 50 most traded are included, 87 of which no longer trade.

| Repository's own check, 5-minute prices, 0.15% slippage per side | 2020 to 2022 | 2023 to Nov 2026 |
|---|---|---|
| Return | +51% | +86% |
| Trades, and share won | 428, 69% | 445, 74% |
| Return at double costs | | +78% |
| Random copies that did as well, of 4,000 | | 0 |

A stricter replay used 1-minute prices, bought a full minute after the signal, and started an
account on the first day of each of 72 months. Each account ran for one year:

| | Average | Middle | Worst | Years that lost money |
|---|---|---|---|---|
| As above | +20% | +19% | -18% | 18% |
| Buying and selling each cost 0.5% more | +15% | +12% | -20% | 31% |
| Buying 14 minutes after the signal | +14% | +11% | -17% | 21% |

By calendar year: 2020 +19%, 2021 +57%, 2022 -16%, 2023 +20%, 2024 +31%, 2025 +5%, 2026 +12%
to November. The lowest point any account reached was 25% below its start.

The same trades at Binance spot prices gave similar results, so this is not a quirk of futures.
The bot's own code was replayed through all 196 crash days and made 98% of the same trades.

**Profits come in bursts.** In coins that Hyperliquid lists, the rule made 10.8% from January to May 2026
and only about 2.6% from June to 24 December, before server costs. A quarter of all seven-month periods
since 2020 were as weak.

**Tried and rejected:** the mirror image, selling market-wide spikes (lost money from 2023); buying coins
that crash alone; the weekly trend rule (made money, but 11% of random dates did as well);
long/short portfolios on trend, momentum and funding across 50 coins (failed from 2024); hedged funding on
coins that can be hedged (about 5% a year, and nothing in 2026).

## On Hyperliquid's own data

The tests above use Binance prices. Checked against Hyperliquid's public data on 25 December 2026:

| Check | Result |
|---|---|
| 524 crash trades since June 2023 in coins it listed then, moved to its own price level and charged its own funding | +4.1% a trade, against +4.3% at Binance prices. It was 0.04% cheaper in the hour of buying, and funding cost 0.02% |
| 60 crash trades since June 2026, on its hourly candles | Prices 0.06% apart at the end of the crash hour and 0.04% a day later |
| The rule run on its own 15-minute prices and coin ranking, November and December 2026 | Buys on the same two days as on Binance, at prices 0.04% apart |
| A $50 order in its order books on a calm evening | Costs 0.005% per side; the tests assume 0.15% |
| One small coin's order book in the drop of 1 February 2026 | 0.04% per side around the low, 0.07% in the worst twentieth |

The first row uses hourly averages, because finer prices that old are not public.

December 2026 is the only month nothing was tuned on. Up to the 24th, on one-minute prices, the rule made
18 trades on two days for +0.6% of the account, while Bitcoin fell 17%.

## What could still go wrong

- **Order books in a severe crash are still unseen.** Hyperliquid's prices and funding match the tests,
  but its order books were only seen on a calm day and for one coin in a moderate drop. The paper account
  prices every fill from the live order book to find out. The average trade earned about 4%, so costs would
  have to be more than ten times the assumed 0.15% to use that up.
- The condition that Bitcoin must be falling too, and the 24-hour hold, were settled after seeing
  both periods. Every variant tried made money in both, but nothing before December 2026 is completely unseen.
- Results come from 16 to 38 crash days a year. The longest wait between two was 109 days.
- In a long bear market it loses: a crash can continue the next day, as in May 2022 (-11% in one day).
- **Server cost decides whether it pays.** On $2,000, $20 a month is 12% a year: 47% of the one-year
  accounts then lost money. With $5 a month it was 26%.

## Run it

One command installs it in a small Docker container of its own, on the server that runs the main bot
or on any other. It holds no keys, uses about 80 MB of memory and does not touch the main bot.

```bash
curl -fsSL https://raw.githubusercontent.com/johnfaf/hyperliquid-trading-bot/main/deploy/crash-buyer/install.sh | sudo bash
```

It needs about six minutes to load prices, and starts again by itself after a crash or reboot. At the end it
offers to set up an [email alarm](#email-alarm). Run the command again to update. See how it is doing:

```bash
sudo docker exec hyperliquid-crash-buyer python -m scripts.crash_buyer status
```

Stop and remove it (its account stays in `/var/lib/hyperliquid-crash-buyer`):

```bash
sudo docker rm -f hyperliquid-crash-buyer
```

The main bot runs the crash buyer too, once it is updated to a version that has it. That is a second
account with the same trades, in a file beside its database (`bot.db` gives `bot.crash_buyer.sqlite3`),
which the off-host capture and VPS rollout backups include. Keep one of the two.

Without Docker, `pip install requests numpy` and `python -m scripts.crash_buyer run` do the same until
you close the terminal. `--file` chooses the account file; a new file starts a new account.

| Variable | Default | |
|---|---|---|
| `CRASH_BUYER_ENABLED` | `true` | Run it inside the main bot |
| `CRASH_BUYER_BALANCE` | `2000` | Starting balance of a new account; at least 1200, so half-size buys still reach the $10 minimum after losses |

Sell everything and stop for good:

```bash
sudo docker exec hyperliquid-crash-buyer python -m scripts.crash_buyer close
```

## Email alarm

The crash buyer cannot tell you that its own server is down. [Healthchecks.io](https://healthchecks.io) can: it
gets a signal every five minutes, and sends you an email when none has come for an hour. The free plan is enough.

1. **Sign up** there with your email address and open the link it sends you. Leave its settings as they are.
2. **Copy the address** beside "My First Check". It starts with `https://hc-ping.com/`. Keep it to yourself:
   whoever has it can silence the alarm.
3. **On your server,** run the installer again, or only this:

```bash
sudo docker exec -it hyperliquid-crash-buyer python -m scripts.crash_buyer alarm
```

Paste the address there. Two emails should come: a test alarm, **DOWN**, at once, and **UP** within ten minutes,
when the crash buyer reports that it is ready. From then on, `status` shows whether the alarm works.

The crash buyer with [test orders](#test-orders) needs an address of its own: click "Add Check" for a second one,
and run its installer again. With one address for both, each would hide that the other has stopped.

After that an email comes only when something is wrong. The reason stands at its top or under "Last Ping Body":

| The email says | What happened | What to do |
|---|---|---|
| success signal did not arrive on time | Nothing was heard for an hour. The server, the container or its network is down | Run the installer again, which starts it afresh and keeps the account. If you cannot log in to the server, restart it on your host's website |
| no price check has worked | It runs, but got no prices for half an hour. Mostly Hyperliquid is down then | Wait for the UP email. If Hyperliquid's website works, run the installer again |
| it could not sell in time | Nobody is bidding, or the order book is missing | It tries again every minute. Look at `sudo docker logs --tail 50 hyperliquid-crash-buyer` |
| it has stopped for good | It lost 30%, or you used `close` | Look at its results with `status`, then [remove it](#run-it) and pause the check |
| too little, or no new, price history | Hyperliquid sends prices but not the past ones it needs | Run the installer again |
| too small for the exchange's smallest order | The account has lost so much that its buys would be under $10 | It can only sell what it holds. It buys again if the account recovers |
| the test network does not answer | Only play money is affected | Wait for the UP email |
| the key of its API wallet no longer works | It has run out, which happens after 180 days at most, or you removed it, or the test account is empty | Make [another key](#set-it-up). An empty account needs play money first |

- Trouble that lasts less than half an hour causes no email, so a short outage or an update does not wake you.
- When something else goes wrong while the alarm is on already, two emails come at once: UP, and DOWN with the new reason.
- If you remove the crash buyer on purpose, pause the check there afterwards. Not before: the next signal would
  start it again.
- If `status` says that the alarm is not working, Healthchecks.io cannot be reached or no longer knows the address.
  If it stays so for an hour, do steps 2 and 3 again.
- Healthchecks.io deletes an account that nobody has logged in to for a year, and the alarm with it. It writes to
  you a month before. Log in then.
- A signal says which coins are held and what is wrong. It holds no amounts, wallet addresses or keys.
- The alarm also works for the crash buyer inside the main bot: take another address of its own, and use the
  command of step 3 with the name of that container.

## Test orders

The step between paper and real money: the same rule, but every buy and sale is a real order on
Hyperliquid's **test network, which uses play money**. It shows whether ordering works, also when something
goes wrong on the way. It does not show whether the rule pays: prices there are not real, and about a third of
the usual coins cannot be traded there and are skipped.

It cannot trade real money:

- Orders go to the test network's address only, and are signed for the test network. The real exchange would
  read such a signature as coming from an unknown wallet.
- It accepts only the key of an API wallet, which can trade but not withdraw, and only if the real exchange
  has never seen that key. It refuses the key of the account itself.

### Set it up

1. **Get play money.** Open <https://app.hyperliquid-testnet.xyz/drip> with a wallet that has deposited on the
   real Hyperliquid before, and claim the 1,000 mock USDC. With an email login the test network gives you a
   different wallet, so [export that wallet](https://hyperliquid.gitbook.io/hyperliquid-docs/onboarding/export-your-email-wallet)
   from the real site first.
2. **Make an API wallet** at <https://app.hyperliquid-testnet.xyz/API>, for this bot only. Copy its private key.
   Beside "Days Valid" click MAX, which is 180. Left empty, the key stops working after 90 days. Then authorize it.
3. **On your server:**

```bash
curl -fsSL https://raw.githubusercontent.com/johnfaf/hyperliquid-trading-bot/main/deploy/crash-buyer/install.sh | sudo bash -s -- test-orders
```

It asks for the address of your account and the key of the API wallet. The key stays hidden while you paste
it and is kept only on the server. Never put it in a chat, an email or a file in this repository.

Then it runs a **drill**: it pretends a crash, buys six coins, restarts halfway, sells them, and compares every
step with the exchange. Only if that passes does it start, in a container of its own beside the paper one.
See how it is doing, or repeat the drill while it holds nothing:

```bash
sudo docker exec hyperliquid-crash-buyer-test python -m scripts.crash_buyer status --test-orders
```

```bash
sudo docker exec hyperliquid-crash-buyer-test python -m scripts.crash_buyer test-drill
```

Stopping for good and removing it work as above, with this container's name and `--test-orders` after `close`.
For another key (an API wallet expires after 180 days at most), make a new API wallet, delete
`/var/lib/hyperliquid-crash-buyer-test/testnet_key.json` and run the installer again.

### When something goes wrong

| What happens | What it does |
|---|---|
| No answer to an order | Asks the exchange about it by its number every minute, and never sends it again. It counts as never arrived only when the exchange, by its own clock, can no longer accept it |
| The server stops right after sending an order | Orders are saved before they are sent, so it finds out after the restart |
| Only a part is bought or sold | Books that part. The rest of a sale is tried again every minute |
| The price jumps away | Pays at most 1% above the best offer, and accepts at most 3% below the best bid |
| Somebody sells by hand, or the exchange closes a position | Notices within the hour and books it at the price of that sale. Positions it did not open are left alone |
| The exchange gives a wrong or no answer about positions | Keeps what is in the books until a sale, or the exchange refusing to sell, explains the difference |

### How it was checked

- 300 random orders carried exactly the signature that Hyperliquid's own Python toolkit gives for the test
  network. None of them was valid on the real exchange.
- The real test network read an order signed with a new key correctly: it answered that the wallet does not
  exist, and named its address.
- The rule for booking what an order traded fits all 7,762 instant orders found in public order histories.
- Over a thousand random runs against a stand-in exchange, with lost answers, orders that arrive late or
  twice, missing data, thin markets and sales by hand. The books ended equal to the exchange in all of them.

What only you can check is an order that really trades there, because that takes an account with play money.
The drill does it.

## Before using real money

Wait for at least three crash days, then look at `status`:

1. **Order books cost** on the paper account should be under 0.65% per side. The tests still made money at
   that cost.
2. Trades should appear on days when the whole market fell, and at no other time.
3. The test orders should have bought and sold on the same days, with none left waiting for an answer.

A handful of trades cannot prove or disprove the edge itself; that evidence is the history above. The crash
buyer has no real-money mode yet.

## Check the rule again

With the coins you download (include ones that no longer trade, or the result looks too good):

```bash
python -m scripts.strategy_check download --coins BTC,ETH,SOL,XRP,DOGE,BNB,ADA,LINK,AVAX,LTC,BCH,DOT,TRX,ATOM --from 2020-10 --to 2026-11
```

```bash
python -m scripts.strategy_check run --strategies crash_buyer --holdout 2023-01-01
```
