# Crash buyer

Buys market-wide crashes and sells a day later. It passes the [strategy check](strategy-check.md), as only the
[index dip buyer](index-dip-buyer.md) does besides it. It runs on paper, or with [test orders](#test-orders) on
Hyperliquid's test network, which uses play money. **[Real money](#real-money) is locked** until those two have
shown enough. The [joint account](joint-account.md) shows what it earns together with the index dip buyer and with
Hyperliquid's own pool. The [coin dip buyer](coin-dip-buyer.md) uses a wider form of the same effect. That one is not
proven, and in a crash both hold the same coins.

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
offers to set up an [email alarm](#email-alarm). Run the command again to update, or
[update everything on the server](update-server.md) at once. See how it is doing:

```bash
sudo docker exec hyperliquid-crash-buyer python -m scripts.crash_buyer status
```

The main bot's dashboard shows the same on its page **Crash Buyer**, together with the test orders and what
real money still waits for. For that, each container writes its results once a minute to
`/var/lib/hyperliquid-crash-status`, without any key or alarm address, and the dashboard can only read that
folder. A container that is missing there comes from an older version: run the command above again.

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

Each crash buyer needs an address of its own, the ones with [test orders](#test-orders) and with
[real money](#real-money) too: click "Add Check" for another one, and run that installer again. With one address for
two, each would hide that the other has stopped.

After that an email comes only when something is wrong. The reason stands at its top or under "Last Ping Body":

| The email says | What happened | What to do |
|---|---|---|
| success signal did not arrive on time | Nothing was heard for an hour. The server, the container or its network is down | Run the installer again, which starts it afresh and keeps the account. If you cannot log in to the server, restart it on your host's website |
| no price check has worked | It runs, but got no prices for half an hour. Mostly Hyperliquid is down then | Wait for the UP email. If Hyperliquid's website works, run the installer again |
| it could not sell in time | Nobody is bidding, or the order book is missing | It tries again every minute. Look at `sudo docker logs --tail 50 hyperliquid-crash-buyer` |
| it has stopped for good | It lost 30%, or you used `close` | Look at its results with `status`, then [remove it](#run-it) and pause the check |
| too little, or no new, price history | Hyperliquid sends prices but not the past ones it needs | Run the installer again |
| it cannot see how it is doing | Its account file cannot be read | Look at `sudo docker logs --tail 50 hyperliquid-crash-buyer` |
| too small for the exchange's smallest order | The account has lost so much that its buys would be under $10 | It can only sell what it holds. It buys again if the account recovers |
| the test network does not answer | Only play money is affected | Wait for the UP email |
| Hyperliquid does not answer | It gets prices, but its account cannot be reached | Wait for the UP email. If it holds coins and none comes for hours, sell them [by hand](#while-it-runs) |
| the key of its API wallet no longer works | It has run out, which happens after 180 days at most, or you removed it, or the account is empty | Make another key, for [play money](#set-it-up) or for [real money](#while-it-runs). An empty account needs money first |
| the key of its API wallet ends within a week | It buys nothing more in the last two days | Make [another key](#while-it-runs) now |
| buying is locked | Real money needs [more than there is now](#real-money). The email says what. It still sells what it holds | Look at the `status` of the other two crash buyers |
| its account has too little money for a crash | There is less than a third of the amount it counts with | Put money back. If it is there but under Spot, transfer it to Perps |

- Trouble that lasts less than half an hour causes no email, so a short outage or an update does not wake you.
- When something else goes wrong while the alarm is on already, two emails come at once: UP, and DOWN with the new
  reason. The same happens half an hour after a restart that did not help.
- If you remove the crash buyer on purpose, pause the check there afterwards. Not before: the next signal would
  start it again.
- If `status` says that the alarm is not working, Healthchecks.io cannot be reached or no longer knows the address.
  If it stays so for an hour, do steps 2 and 3 again.
- Healthchecks.io deletes an account that nobody has logged in to for a year, and the alarm with it. It writes to
  you a month before. Log in then.
- A signal says which coins are held and what is wrong. It holds no amounts, wallet addresses or keys.
- The alarm also works for the crash buyer inside the main bot: take another address of its own, and use the
  command of step 3 with the name of that container. The main bot itself has [another alarm](email-alarm.md).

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

- 400 random orders, half for the test network and half for the real exchange, carried exactly the signature that
  Hyperliquid's own Python toolkit gives. None of them was valid on the other network.
- The real test network read an order signed with a new key correctly: it answered that the wallet does not
  exist, and named its address.
- The rule for booking what an order traded fits all 7,762 instant orders found in public order histories.
- Over a thousand random runs against a stand-in exchange, with lost answers, orders that arrive late or
  twice, missing data, thin markets and sales by hand. The books ended equal to the exchange in all of them.

What only you can check is an order that really trades there, because that takes an account with play money.
The drill does it.

## Real money

**This is locked.** The crash buyer can trade real money on Hyperliquid, but it buys nothing with it before the two
practice accounts have shown what past prices cannot: what order books cost in a crash, and that ordering works in one.

| It needs | |
|---|---|
| 3 crashes that the [paper account](#run-it) has bought and sold | Crashes less than a day apart count as one |
| Order books that cost the paper account under 0.65% per buy or sale, on average | The tests still made money at that cost |
| A paper account that has not stopped for good | It does so after losing 30% |
| [Test orders](#test-orders) that have bought and sold in a crash | None may have been waiting for an answer for over an hour |
| An [email alarm](#email-alarm) of its own | You must notice when it stops while it holds coins |
| To install it, a server that nobody can log in to with a password | Whoever guesses one could trade with your money. See [a safer login](#a-safer-login) |

All but the last are looked at again before every buy, so the lock can also shut again. It never stops a sale. Since
2020, three crashes usually took one to three months, and about four at most.

Three crashes cannot prove the rule. That evidence is the [history above](#evidence-25-december-2026), where 18% of
the one-year accounts lost money before server costs. Hyperliquid itself can also fail or be hacked, and nobody
insures money there. Use only money that you can lose.

### Start it

1. **Check that you may use Hyperliquid.** Its [terms](https://app.hyperliquid.xyz/terms) exclude people in the US, in
   Ontario and in sanctioned countries, and forbid hiding where you are.
2. **Give it an account of its own,** and never trade there by hand. It needs at least 600 USDC that can trade
   perpetuals, and at least half of the amount that the crash buyer is to count with.
3. **Make an API wallet** for it at <https://app.hyperliquid.xyz/API>, which can trade but not withdraw. Copy its private
   key, click MAX beside "Days Valid", and authorize it.
4. **Let your server accept only a key file,** if it still takes a password. See [a safer login](#a-safer-login).
5. **On your server:**

```bash
curl -fsSL https://raw.githubusercontent.com/johnfaf/hyperliquid-trading-bot/main/deploy/crash-buyer/install.sh | sudo bash -s -- real-orders
```

While the lock is shut, this says what is missing and starts nothing. Otherwise it asks for the address of your
account, the key of the API wallet, and the amount. The key stays hidden while you paste it and is kept only on
the server. Then it says what you risk, and goes on only if you type `REAL MONEY`.

Its first trade is small: it buys about $11 of Bitcoin and sells it again, which costs a few cents. Only if the books then
match the exchange does it start, in a third container. At the end it asks for the address of its email alarm, and
it buys nothing before it has one.

**As of December 2026, no order with real money has ever been sent.** The signatures were compared with Hyperliquid's
own toolkit, and the rest was tried on a stand-in exchange: a thousand random runs, with lost answers and a lock that
opened and shut. The books always matched it, and nothing was bought while the lock was shut. So that small trade is the
first real test: read what it prints.

### While it runs

```bash
sudo docker exec hyperliquid-crash-buyer-real python -m scripts.crash_buyer status --real-orders
```

Sell everything and stop for good:

```bash
sudo docker exec hyperliquid-crash-buyer-real python -m scripts.crash_buyer close --real-orders
```

- **Leave the other two crash buyers running.** The lock reads their files.
- **The key ends after 180 days at most.** An email tells you a week before. Make a new API wallet, delete
  `/var/lib/hyperliquid-crash-buyer-real/real_key.json` and run the installer again. This also works while the lock is shut.
- **Take money out only while it holds nothing.** It goes on counting with the amount you gave it plus its results, but
  it stops buying at 1.5 times the money that is really there.
- **To begin again,** with another amount or after it has stopped for good, wait until it holds nothing. Then run
  `sudo docker rm -f hyperliquid-crash-buyer-real`, move `/var/lib/hyperliquid-crash-buyer-real/bot.crash_real.sqlite3`
  somewhere else, and run the installer again.
- **If the server is gone while it holds coins,** nothing sells them. Do it by hand: open
  <https://app.hyperliquid.xyz/trade> and close each line under "Positions" at the market price. Then remove the API
  wallet at <https://app.hyperliquid.xyz/API>, so that nobody else can use it.

### A safer login

A password can be guessed, a key file cannot. Switching takes about ten minutes. Write the address of your server
instead of `SERVER`.

1. **On your own computer,** open PowerShell and make the key. Press Enter when it asks for a file, then choose a
   passphrase. If it says that the file already exists, answer `n`: you have a key already.

```powershell
ssh-keygen -t ed25519
```

2. **Copy its public half to the server.** This still asks for the server's password:

```powershell
type $env:USERPROFILE\.ssh\id_ed25519.pub | ssh ubuntu@SERVER "mkdir -p ~/.ssh && cat >> ~/.ssh/authorized_keys && chmod 700 ~/.ssh && chmod 600 ~/.ssh/authorized_keys"
```

3. **Try it.** Now it may ask for the passphrase of the key, but no longer for the password of the server. If it still
   asks for that password, stop here, or the next step locks you out.

```powershell
ssh ubuntu@SERVER
```

4. **Turn passwords off,** in that same window, which is now on the server. Leave it open afterwards:

```bash
printf 'PasswordAuthentication no\nKbdInteractiveAuthentication no\n' | sudo tee /etc/ssh/sshd_config.d/00-keys-only.conf && sudo sshd -t && sudo systemctl reload ssh
```

5. **Log in once more from a second window.** If that fails, undo step 4 in the first one:

```bash
sudo rm /etc/ssh/sshd_config.d/00-keys-only.conf && sudo systemctl reload ssh
```

Keep a copy of the files `id_ed25519` and `id_ed25519.pub`, for example on a USB stick. They are in the folder `.ssh`
of your user on that computer. Without them, only your host's website lets you back in.

## Check the rule again

With the coins you download (include ones that no longer trade, or the result looks too good):

```bash
python -m scripts.strategy_check download --coins BTC,ETH,SOL,XRP,DOGE,BNB,ADA,LINK,AVAX,LTC,BCH,DOT,TRX,ATOM --from 2020-10 --to 2026-11
```

```bash
python -m scripts.strategy_check run --strategies crash_buyer --holdout 2023-01-01
```
