# Update a server

One command updates everything that runs there: the crash buyers and the paper bot. Run it on the server whenever
`main` has something new:

```bash
curl -fsSL https://raw.githubusercontent.com/johnfaf/hyperliquid-trading-bot/main/deploy/update-server.sh | sudo bash
```

Accounts, open trades, keys and alarms stay.

1. It takes the newest version, but only if that passed all its tests on GitHub.
2. It lists what it is going to do and asks once. After your yes you can close the window: it goes on by itself.
3. It updates the crash buyers. Each of them cannot buy for about six minutes.
4. It saves a copy of the paper bot's data, checks it and then changes over. If the new version does not come up within
   three minutes, the old one goes on.

With a database of 8 GB this took three to five minutes on a test machine. The paper bot was off for half a minute, or for
two minutes when it was in the middle of a round. On a real server, saving the copy of a 25 GB database took three minutes.
You see how far that is. The check ends after five minutes, because a slow drive would need hours for all of it. It takes
the smallest tables first, and the trades are in small ones.

A crash buyer with real money is left alone. Its own installer updates it, see [Crash buyer](crash-buyer.md#real-money).

## If it stops

It says why, and what runs now. Running it again goes on from there. Two files on the server hold the rest:

- `/var/log/hyperliquid-update.log`: what it told you
- `/var/log/hyperliquid-update-details.log`: what the tools said meanwhile, with the last lines of a version that did not come up

## Good to know

- **A copy on a second computer.** The copy from step 4 lies on the server. If there is no fresh one on another
  machine, it tells you so before you say yes. The [checklist](INVESTMENT_AUDIT_REMEDIATION.md#hardened-paper-release-checklist)
  says how to make one, and how to set up a paper bot on a new server.
- **Room.** When there is too little for the copy, it compresses the copies of earlier updates, the oldest first. It
  deletes nothing. More about [disk space](paper-vps-storage.md).
- **Settings.** The settings from before are kept in `/etc/hyperliquid-bot/paper-before-` with the date. If somebody
  changed the bot's two Docker files on the server, it shows what was changed before you say yes, because the files of
  the new version take their place.
- **A certain version.** Add its full commit: `... | sudo bash -s -- COMMIT`.
