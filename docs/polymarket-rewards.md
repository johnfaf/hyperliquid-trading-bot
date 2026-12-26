# Reward offers on Polymarket

Polymarket pays people every day for offers that just stand there, so that its order books stay full. This part
of the main bot earns such rewards **with practice money**: real order books, real trades and real reward pools,
but no account, no key and no code that could send an order.

## The rule

Every half hour it compares all questions that pay rewards and picks the best. Once a minute it looks at their
order books and moves its offers.

| | |
|---|---|
| Offers | One to buy and one to sell in each question, inside the distance that Polymarket pays for |
| Protection | At least $200 of other people's offers stand in front of each of ours, so it is seldom hit |
| Questions | Pay at least $3 a day, stay open for 5 more days, price between 10 and 90 cents, moved at most 25 cents in the last 4 days. No matches that start within 5 days |
| Choice | Where the reward, less the loss to expect from being hit, is highest for the money tied up |
| Limits | 5% of the account can be lost in one question, 15% in one event or narrow topic, 40% in a broad one such as politics |
| After a hit | It pulls its offers and offers the shares again near the best price. What is left after 8 hours is sold at the market price. The question then rests until a day has passed since the hit |
| Loss limits | Down 15% from the start: half the offers. Down 30%: sell everything and stop for good |

Rewards follow Polymarket's formula: a share's points fall with the square of its distance from the middle price,
every minute counts, and each question's daily pool is split by points. It is paid at midnight UTC, and a day
below $1 pays nothing.

## Evidence (26 December 2026)

**Real accounts.** Polymarket's payments and trades are public. These are all accounts that were paid rewards on
1 July, 1 September or 26 November 2026 and had $1,000 to $5,000. They were sorted by the 30 days before that day
and judged by the 30 days after it.

| | Accounts | Gained money | Middle result in 30 days | Worst tenth |
|---|---|---|---|---|
| Careful: lived on rewards, not on trading | 78 | 79% | +9.0% | -11.6% or worse |
| Everybody | 1,482 | 56% | +2.1% | -48% or worse |

Careful means that the rewards of those 30 days were over 5% of their money and came on at least 15 days, and that
trading had changed the account by less than a quarter of the rewards.

**What a hit costs.** Whoever takes a resting offer usually knows more. All trades of 11 to 26 December in the
5,945 questions that paid rewards show what offers like ours would have lost:

| | |
|---|---|
| 3,629 hits, shares offered again at once and sold after 8 hours at the latest | -1.8 cents a share |
| The same, sold at once | -2.2 cents a share |
| Loss a day for each share offered, if the price moved at most 8 cents in 4 days | 0.14 to 0.26 cents |
| The same, if it moved more | 0.95 cents |
| Hits a day in a question whose last hit was 1 to 3 hours ago | 1.8 |
| The same, after 4 quiet days | 0.18 |

So the rule looks for calm questions, stands behind others, and leaves a question alone for a day after a hit.

**What a choice promises.** A question looks best while its order book happens to be thin. In an hour of recorded
order books, offers earned 80% of what the choice had promised for the next half hour. So only 80% is counted on.

## What could go wrong

- **It is shrinking.** Polymarket paid $133,030 on 1 July, $96,999 on 1 December and $65,992 on 26 December. The
  careful accounts' middle result per 10 days fell from 6.0% to 3.2% within a month.
- **News.** One announcement can move a question from 40 cents to 1 cent before an offer is pulled. That is what the
  limits per question and topic are for, and it still hurts.
- **Its own estimates look too good.** On 26 December the rule expected $12 to $18 a day on $2,000, after losses.
  The careful accounts made about $6 a day on that much money. Believe the accounts.
- The expected losses were worked out from 15 days in December. Other months can be worse.
- Practice cannot show everything. Others might react to our offers, and Polymarket's own count of points can
  differ. Where the public numbers leave room, the less favourable one is used: rivals get the higher of two counts,
  no more than half of a pool is ever counted, every trade through our price hits us, and after a pause the offers
  count as standing for one more minute.
- About $10,000 a day was in questions where nobody had two paying offers. Alone, the bot would get such a pool.
  The rule leaves them out, because practice cannot tell what happens next to a lone offer.

## Run it

It starts with the main bot. See how it is doing on the dashboard under **Rewards**, or in the terminal:

```bash
python -m scripts.polymarket_rewards status
```

On the server, that is `sudo docker exec hyperliquid-bot python -m scripts.polymarket_rewards status`. Pull all
offers, sell everything and stop for good:

```bash
python -m scripts.polymarket_rewards close
```

| Setting | Default | |
|---|---|---|
| `POLYMARKET_REWARDS_ENABLED` | `true` | Run it inside the main bot |
| `POLYMARKET_REWARDS_BALANCE` | `2000` | Practice money of a new account; at least 500 |

The account is a file beside the bot's database (`bot.db` gives `bot.polymarket_rewards.sqlite3`), and a restart
carries on where it stopped. The off-host capture and the VPS rollout back it up. To start over, stop the bot and
move the file away. It needs access to `clob.polymarket.com`, `gamma-api.polymarket.com` and
`data-api.polymarket.com`. The first choice takes about five minutes.

## Before any real money

1. **Check your country.** Polymarket refuses new positions from many countries, the United States, the United
   Kingdom, Germany and France among them. Open <https://polymarket.com/api/geoblock> at home and on the server:
   it must say `"blocked":false` in both places. Do not post the whole answer anywhere, it contains your internet
   address.
2. Let it practise for at least four weeks, and compare it with the careful accounts above. By then the rewards may
   have shrunk further.
3. Only then talk about real money. It would need an account, a key and code that does not exist yet.
