#!/usr/bin/env bash
# Run the crash buyer in a small Docker container of its own.
# It does not touch the main bot, its data or its settings.  See docs/crash-buyer.md.
#
# On paper:
#   curl -fsSL https://raw.githubusercontent.com/johnfaf/hyperliquid-trading-bot/main/deploy/crash-buyer/install.sh | sudo bash
#
# With orders on Hyperliquid's test network, which uses play money, in a second container:
#   curl -fsSL https://raw.githubusercontent.com/johnfaf/hyperliquid-trading-bot/main/deploy/crash-buyer/install.sh | sudo bash -s -- test-orders
#
# With REAL MONEY, in a third one.  While that is still locked, this says what is missing and starts nothing:
#   curl -fsSL https://raw.githubusercontent.com/johnfaf/hyperliquid-trading-bot/main/deploy/crash-buyer/install.sh | sudo bash -s -- real-orders
#
# Run it again to update; the account is kept.  Add a full 40-character commit to pick a version.
# At the end it offers to set up an email alarm, unless there is one already.
set -euo pipefail

fail() {
    printf '%s\n' "$*" >&2
    exit 1
}

# Can people log in to this server with a password?  Also yes when that cannot be found out.
password_login() {
    command -v sshd >/dev/null || return 1
    [[ $(sshd -T 2>/dev/null | grep -cixE '(passwordauthentication|kbdinteractiveauthentication) no') != 2 ]]
}

# In a function, so a download that breaks off halfway runs nothing.
main() {
    local version=main name=hyperliquid-crash-buyer flag="" money="on paper money" account=bot.crash_buyer.sqlite3
    local paper=/var/lib/hyperliquid-crash-buyer test=/var/lib/hyperliquid-crash-buyer-test real=/var/lib/hyperliquid-crash-buyer-real
    local shown=/var/lib/hyperliquid-crash-status   # Read by the main bot's dashboard.  Holds results, never a key
    local bot=/srv/hyperliquid-bot/paper            # The main bot has an alarm too
    local guide=https://github.com/johnfaf/hyperliquid-trading-bot/blob/main/docs/crash-buyer.md
    local state work commit image started looked argument box alarm other shared locked=""
    for argument in "$@"; do
        if [[ "$argument" == test-orders ]]; then
            name=hyperliquid-crash-buyer-test flag=--test-orders account=bot.crash_test.sqlite3
            money="with test orders, on play money"
        elif [[ "$argument" == real-orders ]]; then
            name=hyperliquid-crash-buyer-real flag=--real-orders account=bot.crash_real.sqlite3
            money="with REAL MONEY"
        elif [[ "$argument" =~ ^(main|[0-9a-f]{40})$ ]]; then
            version=$argument
        else
            fail "Give test-orders, real-orders, a full 40-character commit, or nothing."
        fi
    done
    state=/var/lib/$name alarm=/var/lib/$name/${account%.sqlite3}.alarm
    [[ $(id -u) == 0 ]] || fail "Run this with sudo."
    docker info >/dev/null 2>&1 || fail "Docker is not running on this server."

    work=$(mktemp -d)
    # shellcheck disable=SC2064  # Expand now: the variable is gone when the trap runs.
    trap "rm -rf '$work'" EXIT
    echo "Downloading the crash buyer..."
    curl -fsSL "https://codeload.github.com/johnfaf/hyperliquid-trading-bot/tar.gz/$version" -o "$work/source.tar.gz"
    mkdir "$work/source"
    tar -xzf "$work/source.tar.gz" -C "$work/source" --strip-components=1
    # Git writes the commit into the first bytes of its archives.
    commit=$( (gzip -dc "$work/source.tar.gz" 2>/dev/null || true) | head -c 1024 | grep -aoE '[0-9a-f]{40}' | head -n 1)
    [[ -f "$work/source/deploy/crash-buyer/Dockerfile" ]] || fail "Version $version is from before this installer."

    echo "Building its container (about a minute the first time)..."
    image=hyperliquid-crash-buyer:$commit
    docker build -q -t "$image" -f "$work/source/deploy/crash-buyer/Dockerfile" "$work/source" >/dev/null

    install -d -m 0700 -o 10001 -g 10001 "$state"
    install -d -m 0755 -o 10001 -g 10001 "$shown"
    box=(--read-only --cap-drop ALL --security-opt no-new-privileges --memory 256m --cpus 0.5 --pids-limit 64
        --tmpfs /tmp --mount "type=bind,src=$state,dst=/data"
        --mount "type=bind,src=$shown,dst=/status" -e CRASH_BUYER_STATUS_DIR=/status)
    if [[ "$flag" == --real-orders ]]; then   # The other two show whether real money may be used.  It can only read them
        install -d -m 0700 -o 10001 -g 10001 "$paper" "$test"
        box+=(--mount "type=bind,src=$paper,dst=/paper,readonly" -e CRASH_BUYER_PAPER_FILE=/paper/bot.crash_buyer.sqlite3
            --mount "type=bind,src=$test,dst=/test,readonly" -e CRASH_BUYER_TEST_FILE=/test/bot.crash_test.sqlite3)
        # Only for a new account: one that holds something must be able to sell it, whatever happens
        if [[ ! -s "$state/$account" ]]; then
            printf '\n'
            docker run --rm "${box[@]}" "$image" python -m scripts.crash_buyer real-check || locked=yes
            if password_login; then
                printf '\nPeople can log in to this server with a password, and whoever guesses it could trade with your money.\n'
                printf 'Let it accept only your key file first: %s\n' "$guide#a-safer-login"
                locked=yes
            fi
            [[ -z "$locked" ]] || fail $'\nNothing was started. About real money: '"$guide#real-money"
        fi
        if [[ ! -s "$state/$account" || ! -s "$state/real_key.json" ]]; then
            printf '\nNow your account on Hyperliquid. The key is checked, and stays on this server.\n'
            docker run --rm -it "${box[@]}" "$image" python -m scripts.crash_buyer real-setup </dev/tty \
                || fail "Nothing was started."
        fi
    fi

    if [[ "$flag" == --test-orders && ! -s "$state/testnet_key.json" ]]; then
        printf '\nNow your test-network account. The key is checked, and stays on this server.\n'
        docker run --rm -it "${box[@]}" "$image" python -m scripts.crash_buyer test-setup </dev/tty \
            || fail "No key was saved, so nothing was started."
    fi
    # Only the first time: later it may hold something, and the drill needs an empty account.
    if [[ "$flag" == --test-orders && ! -s "$state/$account" ]]; then
        printf '\nTrying out orders with a made-up crash (up to three minutes)...\n'
        docker run --rm "${box[@]}" "$image" python -m scripts.crash_buyer test-drill \
            || fail "The drill did not pass, so nothing was started. The reason is above."
    fi

    docker stop -t 20 "$name" >/dev/null 2>&1 || true   # Not earlier: until here an older version goes on
    docker rm -f "$name" >/dev/null 2>&1 || true
    started=$(date +%s)
    docker run -d --name "$name" --restart unless-stopped "${box[@]}" \
        --log-driver json-file --log-opt max-size=10m --log-opt max-file=3 \
        "$image" python -m scripts.crash_buyer run $flag >/dev/null

    echo "Started. Waiting for its first price check (up to two minutes)..."
    for _ in {1..40}; do
        sleep 3
        # Must be later than the start, or an update would be judged by the version it replaced.
        looked=$(docker exec "$name" python -c "import sqlite3; print(sqlite3.connect('/data/$account').execute('SELECT seen_ms / 1000 FROM account').fetchone()[0])" 2>/dev/null || true)
        if (( ${looked:-0} > started )); then
            printf '\nThe crash buyer is running, %s. Version %s.\n' "$money" "${commit:0:7}"
            docker exec "$name" python -m scripts.crash_buyer status $flag
            printf '\nIt needs about six minutes to load prices before it can buy. To see how it is doing:\n'
            printf '  sudo docker exec %s python -m scripts.crash_buyer status %s\n\n' "$name" "$flag"

            while { : </dev/tty; } 2>/dev/null; do   # Only when somebody is there to answer
                [[ -e "$alarm" ]] || docker exec -it "$name" python -m scripts.crash_buyer alarm $flag </dev/tty || break
                shared=""
                for other in "$paper"/*.alarm "$test"/*.alarm "$real"/*.alarm "$bot"/*.alarm; do
                    [[ "$other" == "$alarm" ]] || ! cmp -s "$alarm" "$other" || shared=yes
                done
                [[ -n "$shared" ]] || break
                rm "$alarm"
                printf '\nBut another of your alarms has this address too, and each would hide that the other has stopped.\n'
                printf 'This one needs its own.\n\n'
            done
            [[ -e "$alarm" ]] || printf 'To set up the email alarm later:\n  sudo docker exec -it %s python -m scripts.crash_buyer alarm %s\n' "$name" "$flag"
            return
        fi
    done
    docker logs --tail 20 "$name" >&2
    fail "It started but has not seen a price yet. Its last log lines are above."
}

main "$@"
