# Email alarm of the main bot

The bot cannot tell you that its own server is down. [Healthchecks.io](https://healthchecks.io) can: it gets a signal
every five minutes, and sends you an email when none has come for an hour. The free plan is enough.

An email also comes when the bot runs but does not do its job: when it hangs, when an account inside it cannot work (the
[index dip buyer](index-dip-buyer.md), the [coin dip buyer](coin-dip-buyer.md) or the [joint account](joint-account.md)), or
when the disk is nearly full. The crash buyers run on their own and have [alarms of their own](crash-buyer.md#email-alarm).

## Set it up

1. **Log in** at Healthchecks.io, or sign up there with your email address.
2. **Click "Add Check"** if another alarm uses the first one already. With one address for two, each would hide that the
   other has stopped. Type a name such as `Main bot`, which the emails will show, and leave the rest as it is.
3. **Copy the address** of the new check. It starts with `https://hc-ping.com/`. Keep it to yourself: whoever has it can
   silence the alarm.
4. **On your server:**

```bash
sudo docker exec -it hyperliquid-bot python -m scripts.email_alarm
```

Paste the address there. Two emails should come: a test alarm, **DOWN**, at once, and **UP** within ten minutes, when the
bot reports that it is ready. From then on the dashboard page **Status** shows whether the alarm works. The same command
shows it too: press Enter to change nothing.

## When an email comes

The reason stands at its top or under "Last Ping Body":

| The email says | What happened | What to do |
|---|---|---|
| success signal did not arrive on time | Nothing was heard for an hour. The server, the bot or its network is down | [Restart it](#restart-it). If you cannot log in to the server, restart that on your host's website |
| it gets no prices from Hyperliquid | Its paper trades are not looked after. Mostly Hyperliquid is down then | Wait for the UP email. If Hyperliquid's website works, [restart it](#restart-it) |
| it hangs or keeps failing | For a quarter of an hour no round of it has worked, so its paper trades are not looked after | [Restart it](#restart-it) |
| it cannot look for new trades | It still closes its paper trades, but opens none | [Restart it](#restart-it) |
| the index dip buyer, the coin dip buyer or the joint account has not started, or does not work any more | It buys and sells nothing, and adds nothing up | [Restart the bot](#restart-it) |
| one of them gets no answer from the exchange | Mostly Hyperliquid is down then | Wait for the UP email. If Hyperliquid's website works, [restart the bot](#restart-it) |
| the index dip buyer could not act on the last close | The closing prices of the US stock market are missing | Wait for the UP email. It asks for them every minute. It can sell late, and buy until the next session opens |
| the coin dip buyer could not act on the prices of the last hour | The exchange did not send the prices of some coins | Wait for the UP email. It asks again every minute |
| one of them has stopped for good | It lost 30%, or you used `close` | Look at the results of the [index dip buyer](index-dip-buyer.md#follow-it), the [coin dip buyer](coin-dip-buyer.md#follow-it) or the [joint account](joint-account.md#follow-it) |
| Hyperliquid's own pool has lost money | It is 2% or more below its best value. In the joint account half of the money lies there, on paper | If you have real money in the pool, read [what to do](joint-account.md#real-money). Otherwise nothing |
| the joint account does not hear from the crash buyer | The crash buyer does not run, or its container does not tell the bot how it is doing | [Install the crash buyer again](crash-buyer.md#run-it). Nothing is lost |
| the joint account does not hear from the index dip buyer | The index dip buyer does not work | [Restart the bot](#restart-it) |
| the index dip buyer buys nothing | The fee of its markets went up, and its rules do not earn that much | Nothing. It buys again when the fee is lower, and sells what it holds |
| the disk is nearly full | Less than 2 GB are left. At zero everything on the server stops | [Disk space](paper-vps-storage.md) says what grows and how to shrink it |
| a part of it has failed | The email names it. The page **Status** says what it does and why it failed | [Restart the bot](#restart-it). Without that part the rest goes on |
| it cannot see how it is doing | One of its files cannot be read | Look at the last lines of its log, see below |

### Restart it

```bash
sudo docker restart -t 120 hyperliquid-bot
```

Open paper trades stay. If the same email comes again, its last lines say more:

```bash
sudo docker logs --tail 50 hyperliquid-bot
```

## Good to know

- Trouble that lasts less than half an hour causes no email, so a short outage or an update does not wake you.
- When something else goes wrong while the alarm is on already, two emails come at once: UP, and DOWN with the new
  reason. The same happens half an hour after a restart that did not help.
- Some trouble can last: an account that has stopped, a fee that is too high, a pool that has lost money, a crash buyer
  that is not heard from, a full disk, a failed part. After a day the alarm turns to UP though nothing has changed, and its
  text says so. Otherwise nobody would hear that the bot itself has stopped, because a check that is down sends no second
  email.
- If you switch the bot off for good, pause the check there afterwards. Not before: the next signal would start it again.
- If the page **Status** says that no signal gets through, Healthchecks.io cannot be reached or no longer knows the
  address. If it stays so for an hour, set it up again.
- Healthchecks.io deletes an account that nobody has logged in to for a year, and the alarm with it. It writes to you a
  month before. Log in then.
- A signal says how many paper trades are open and what is wrong. It holds no amounts, wallet addresses or keys.
- The address is in the file `bot.alarm` beside the bot's database. Backups leave it out, so set the alarm up again after
  a move to another server.
