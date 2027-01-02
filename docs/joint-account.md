# Joint account

One account of $2,000 for the two strategies that pass the [strategy check](strategy-check.md), the
[crash buyer](crash-buyer.md) and the [index dip buyer](index-dip-buyer.md), with **half of its money in Hyperliquid's own
pool.** In October 2025, in the crash buyer's worst two weeks since 2023, that pool gained 8.8%. **It is paper money only:**
the account makes no trades, and there is no key and no code that could move money. With real money you would put that
half into the pool [by hand](#real-money).

## How it works

Hyperliquid's pool is called [Hyperliquidity Provider](https://app.hyperliquid.xyz/vaults/0xdfc24b077bc1425ad1dea75bcb6f8158e10df303),
or HLP. Everybody can put money in. It offers to buy and to sell in the exchange's markets, and takes over the positions of
traders who have lost too much. So it earns little in calm times and much in a crash.

| | |
|---|---|
| In the pool | Half of the account. It gets what the pool earns, and the exchange keeps no share of that |
| The two buyers | They trade for the whole account, each as large as in its own one. The half outside the pool carries their trades |
| Once an hour | It looks what the two accounts and the pool have earned in percent, and earns the same |
| Back to half | Money is moved when the pool's part is below 40% or above 60%. On past prices that happened about once in two and a half years |
| Loss limits | One for everything. Down 15% from the start: each buyer counts half as soon as it holds nothing, until half of the loss is won back. Down 30%: everything out, for good |
| Warning | When the pool is 2% below its best value |

## Evidence (2 January 2027)

The same code was led through past days: the daily results that the two buyers would have had, and the pool's own history,
which the exchange shows. That one half goes into the pool was fixed before anybody looked at the results.

| $2,000, before the server | June to December 2024 | 2025 | January to 25 November 2026 |
|---|---|---|---|
| The two buyers without the pool | +25.5% | +9.6% | +14.2% |
| **With half of the money in the pool** | **+33.1%** | **+18.1%** | **+19.3%** |
| Largest fall without, and with the pool | 2.2%, 1.7% | 7.2%, 6.5% | 5.9%, 5.9% |

A server of $20 a month takes 12% of $2,000 every year. These are one-year accounts that pay it, 543 of them, one started
on each day from June 2024 to November 2025. They overlap, so they are worth far fewer than 543 tests:

| One year, $2,000 | In the middle | Worst | Lost money | In the middle with a $5 server |
|---|---|---|---|---|
| The crash buyer alone | -6% | -16% | 76% | +3% |
| The two buyers | +1% | -16% | 34% | +10% |
| The crash buyer, half in the pool | +3% | -6% | 12% | +12% |
| **All three** | **+10%** | **-4%** | **1%** | **+20%** |

More tests:

| Test | Result |
|---|---|
| Does the pool earn when the crash buyer trades? | Since June 2024: on average +1.3% in two weeks with a crash, and +0.2% in calm ones. It gained in all ten stretches in which the crash buyer lost. But nine of those losses were small, and one counts: from 1 to 15 October 2025 the pool gained 8.8% and the crash buyer lost 5.7% |
| What if the pool had missed its two best stretches, in October 2025 and January 2026? | Then it made 5% a year since 2025 instead of 14%, and the last line of the table above would be +3%, -12%, 15% and +13% |
| Do people with money in the pool get what its history says? | Yes. In an hour and a half on 2 January 2027 all 100 depositors that the exchange lists gained 0.0018%, as the history did |
| What if the pool earns nothing at all? | 2,160 one-year accounts, one for each day since 2020, before the server: +25% in the middle, -18% at worst. None reached the limit of -30% |
| Can half of the money carry the trades? | In every case since 2020. The two buyers together hold at most 150% of the account, which is three times that half, and their worst losses took 52% of it |

## What could go wrong

- **The pool needs crashes.** A dollar in it earned 17% in 2025 and 9% in 2026 until 25 November, but more than half of that
  came from two crashes. Without one, expect 3% to 5% a year. In the last half year it was 3%.
- **Its history is short.** It began in May 2023, so nobody knows what it does in a crash like that of March 2020.
- **The pool can lose.** Since June 2024 it was never more than 0.9% below its best, but the exchange shows only one value
  every two weeks. On 26 March 2025 somebody [attacked it](https://www.theblock.co/post/348314/hyperliquid-delists-jellyjelly-memecoin-amid-whale-manipulation-fiasco)
  through a small coin, and for a while it was about $13 million down, a fifteenth of what was in it. Those who run the
  exchange then closed that market at a price of their own choice, and the pool ended with a gain.
- **Everything is on one exchange.** If Hyperliquid fails or is hacked, both halves are gone. No loss limit helps then.
- **Money in the pool is locked for four days** after each time that you put some in.
- **The other half carries more.** After a loss larger than any since 2020, the exchange could close the trades by force.

## Follow it

The main bot runs it in the background. There is nothing to install: it starts with $2,000 on the day on which the bot gets
the version that has it. The dashboard shows it on the page **Joint Account**, and this does on the server:

```bash
sudo docker exec hyperliquid-bot python -m scripts.joint_account status
```

- **Look at the weeks.** The pool has to earn in those in which the crash buyer loses. In most weeks little happens.
- **It does not hear from the crash buyer?** In a container of its own on the same server, that one tells the bot once a
  minute how it is doing. If it does not, [install it again](crash-buyer.md#run-it). Nothing is lost: what it earned
  meanwhile is added as soon as it is heard again.
- The [email alarm](email-alarm.md) of the main bot tells you when it stops, and when the pool has lost money.

| Variable | Default | |
|---|---|---|
| `JOINT_ACCOUNT_ENABLED` | `true` | Run it inside the main bot |
| `JOINT_ACCOUNT_BALANCE` | `2000` | Starting balance of a new account, at least 500 |
| `JOINT_ACCOUNT_SERVER_COST` | `20` | What your server costs a month. The page shows the result with and without it |

Its account is a file beside the bot's database (`bot.db` gives `bot.joint_account.sqlite3`), and the backups of the bot
include it. Take everything out and stop for good. The accounts that it follows go on:

```bash
sudo docker exec hyperliquid-bot python -m scripts.joint_account close
```

## Real money

Wait until you have seen it work on paper, and until the crash buyer [may use real money](crash-buyer.md#real-money). The
index dip buyer cannot, so for now only the third line of the second table above is possible. Then, for $2,000:

1. **Put $2,000 into the account** that you will give to the crash buyer, as Perps balance.
2. **Open the pool's page:** <https://app.hyperliquid.xyz/vaults/0xdfc24b077bc1425ad1dea75bcb6f8158e10df303>. Other pools have
   similar names, so check that the address ends in `10df303`.
3. **Click "Deposit",** type `1000` and confirm. The money comes from your Perps balance. If yours is under Spot, transfer
   it to Perps first.
4. **Start the crash buyer** [as its guide says](crash-buyer.md#start-it). As the amount, type what both halves are worth
   together, so `2000`. It takes at most twice what is left in its account.
5. **Look at both once a month.** If less than 40% or more than 60% of your money is in the pool, bring it back to half.
   Take money away from the crash buyer only while it holds nothing.

To take money out, click "Withdraw" on the same page, at the earliest four days after you last put some in.

**When an email says that the pool has lost money,** look for news about Hyperliquid. If it speaks of an attack or of missing
money, take yours out. If prices just moved a lot, waiting was right so far, but there have been only few such cases.

The loss limits of this account are on paper only. The crash buyer keeps its own and counts only its own trades, so add
up both halves yourself: at $1,400 of $2,000, stop it and empty the pool.
