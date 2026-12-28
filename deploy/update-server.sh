#!/usr/bin/env bash
# Update everything on the server to the newest version: the crash buyers, then the paper bot.
#
#   curl -fsSL https://raw.githubusercontent.com/johnfaf/hyperliquid-trading-bot/main/deploy/update-server.sh | sudo bash
#
# It says what it is going to do and asks once.  From then on it needs nobody, and goes on when your connection breaks.
# Accounts, trades, keys and alarms stay.  The paper bot goes back to its old version by itself when the new one does not
# come up.  A crash buyer with real money is left alone.  See docs/update-server.md.
set -euo pipefail
umask 022
export HOME=/root

repo=johnfaf/hyperliquid-trading-bot
releases=/opt/hyperliquid-releases
settings=/etc/hyperliquid-bot/paper
data=/srv/hyperliquid-bot/paper
rollbacks=/srv/hyperliquid-bot/rollbacks
receipt=/var/lib/hyperliquid-dashboard/offhost-restore.json
log=/var/log/hyperliquid-update.log             # What you see
details=/var/log/hyperliquid-update-details.log # What the tools say meanwhile
lock=/run/hyperliquid-update.lock

fail() {
    printf '\n%s\n' "$*" >&2
    exit 1
}

get() {
    curl -fsSL --retry 3 --connect-timeout 20 "$1" -o "$2"
}

# The commit that a container runs.  Fails when there is no such container.
version_of() {
    local about
    about=$(docker container inspect --format '{{.Config.Image}} {{index .Config.Labels "org.opencontainers.image.revision"}}' "$1" 2>/dev/null) || return 1
    grep -oE '[0-9a-f]{40}' <<<"$about" | tail -n 1 || true
}

# So many copies of its data the update of the paper bot needs room for.  The second is on its way to another computer
copies() {
    [[ -z "$offhost" ]] && echo 2 || echo 1
}

room_for_copies() {
    python3 -I -B "$release/scripts/paper_storage_capacity.py" --paper-db "$data/bot.db" \
        --stock-db /var/lib/hyperliquid-stock-paper/orders.sqlite3 --rollbacks "$rollbacks" --copies "$(copies)" "$@"
}

has_room() {
    room_for_copies --require-rollout-space
}

# How large the copy will be
size() {
    room_for_copies | python3 -I -c 'import json, sys; print(json.load(sys.stdin)["copy_bytes"])' | numfmt --to=iec-i --suffix=B
}

make_room() {
    python3 -I -B "$release/scripts/archive_sqlite_rollback.py" --directory "$rollbacks" --until-room-for "$data/bot.db" --copies "$(copies)"
    has_room
}

main() {
    local version=${1:-main} work commit release name file old todo=() plan="" warning="" offhost="" answer="" worker
    [[ "$version" =~ ^(main|[0-9a-f]{40})$ ]] || fail "Give a full 40-character commit, or nothing for the newest version."
    [[ $(id -u) == 0 ]] || fail "Run this with sudo."
    docker info >/dev/null 2>&1 || fail "Docker is not running on this server."
    exec 8>"$lock"
    flock -n 8 || fail "An update is running already. To see how far it is: sudo tail -n +1 -f $log"

    echo "Downloading the newest version..."
    mkdir -p "$releases"
    work=$(mktemp -d "$releases/.update-XXXXXXXX")
    # shellcheck disable=SC2064  # Expand now: the variable is gone when the trap runs.
    trap "rm -rf '$work'" EXIT
    get "https://codeload.github.com/$repo/tar.gz/$version" "$work/source.tar.gz" || fail "The download failed, so nothing was changed."
    # Git writes the commit into the first bytes of its archives.
    commit=$( (gzip -dc "$work/source.tar.gz" 2>/dev/null || true) | head -c 1024 | grep -aoE '[0-9a-f]{40}' | head -n 1)
    get "https://api.github.com/repos/$repo/commits/$commit/check-runs?per_page=100" "$work/checks.json" \
        || fail "GitHub does not say whether version ${commit:0:7} passed its tests, so nothing was changed. Try again in an hour."
    python3 -I -c 'import json, sys
runs = json.load(open(sys.argv[1]))["check_runs"]
sys.exit(not runs or any(run["conclusion"] not in ("success", "skipped", "neutral") for run in runs))' "$work/checks.json" \
        || fail "Version ${commit:0:7} has not passed all its tests on GitHub (yet), so nothing was changed. Try again later."
    mkdir "$work/source"
    tar -xzf "$work/source.tar.gz" -C "$work/source" --strip-components=1 --no-same-owner
    [[ -f "$work/source/deploy/update-server.sh" ]] || fail "Version ${commit:0:7} is from before this update command."
    release=$releases/$commit
    if [[ ! -d "$release" ]]; then
        chmod -R u=rwX,go=rX "$work/source"
        sha256sum "$work/source.tar.gz" | cut -d ' ' -f 1 >"$work/source/.archive-sha256"
        mv -T "$work/source" "$release"         # In one step, so that there is never half a version
    fi

    for name in hyperliquid-crash-buyer hyperliquid-crash-buyer-test hyperliquid-bot; do
        old=$(version_of "$name") || continue
        [[ "$old" != "$commit" ]] || continue
        todo+=("$name")
        old=${old:-unknown}
        case "$name" in
            hyperliquid-crash-buyer) plan+=$'\n'"- The crash buyer on paper, now version ${old:0:7}. It cannot buy for about six minutes." ;;
            hyperliquid-crash-buyer-test) plan+=$'\n'"- The crash buyer with test orders, now version ${old:0:7}. The same six minutes." ;;
            hyperliquid-bot)
                [[ $(docker container inspect --format '{{.State.Running}}' "$name") == true ]] \
                    || fail "The paper bot is stopped. Start it, wait a minute and run this again: sudo docker start $name"
                plan+=$'\n'"- The paper bot, now version ${old:0:7}. It goes on until a copy of its data ($(size)) is saved and the new version is"
                plan+=$'\n'"  ready, and is then off for one or two minutes. Its trades stay open. If the new version does not come up, the old"
                plan+=$'\n'"  one goes on."
                if ! python3 -I -B "$release/scripts/stop_paper.py" "$data/bot.db" --check-only --receipt "$receipt" >/dev/null 2>&1; then
                    offhost=--without-offhost-copy
                    warning=$'\n\n'"There is no fresh copy of the paper bot's data on a second computer. The update keeps a copy on this server, so"
                    warning+=$'\n'"that only matters if the server itself breaks down: then the history of the paper trades would be gone."
                    warning+=$'\n'"No real money depends on it."
                fi
                has_room >/dev/null 2>&1 || plan+=$'\n'"- To make room: copies of its data from earlier updates are compressed, the oldest first. That takes a while. None is deleted."
                for file in compose.vps.yaml compose.vps.postgres.yaml; do
                    cmp -s "$settings/$file" "$release/deploy/vps/$file" && continue
                    # The file of the version that runs.  If the server's is another one, somebody changed it here
                    get "https://raw.githubusercontent.com/$repo/$old/deploy/vps/$file" "$work/$file" 2>/dev/null \
                        || cp "$release/deploy/vps/$file" "$work/$file"
                    cmp -s "$settings/$file" "$work/$file" && continue
                    plan+=$'\n'"- Somebody changed $settings/$file on this server."
                    plan+=$'\n'"  The new version's file takes its place, and the old one is kept. What was changed, > is what is here now:"
                    plan+=$'\n'$( (diff "$work/$file" "$settings/$file" || true) | sed -nE \
                        's/((TOKEN|KEY|SECRET|PASSWORD|DSN)[^:=]*[:=]).*/\1 (hidden)/I; s/^[<>]/    &/p')
                done
                ;;
        esac
    done
    if old=$(version_of hyperliquid-crash-buyer-real) && [[ "$old" != "$commit" ]]; then
        echo "The crash buyer with real money stays as it is, version ${old:0:7}. Its own installer updates it: docs/crash-buyer.md"
    fi
    [[ ${#todo[@]} -gt 0 ]] || { echo "Nothing to do: the crash buyers and the paper bot here run the newest version already (${commit:0:7})."; return; }

    printf '\nThis will be updated to version %s:\n%s\n\nType yes to start: ' "${commit:0:7}" "$plan$warning"
    { read -r answer </dev/tty; } 2>/dev/null || true
    [[ "${answer,,}" =~ ^y(es)?$ ]] || fail "Nothing was changed."

    (umask 077 && : >"$log" && : >"$details")
    # In a session of its own, so that it outlives this one.
    setsid bash "$release/deploy/update-server.sh" --go "$commit" "$offhost" "${todo[@]}" </dev/null >>"$log" 2>&1 &
    worker=$!
    printf '\nFrom here it goes on by itself, also when this window closes. To look again later:\n  sudo tail -n +1 -f %s\n' "$log"
    tail -n +1 -f --pid="$worker" "$log"
    wait "$worker"
}

# Its output goes to the details, but what it writes to 3 is for you.  A dot every ten seconds shows that it goes on.
quietly() {
    local seconds=0
    "$@" 3>&1 >>"$details" 2>&1 &
    while kill -0 $! 2>/dev/null; do
        sleep 1
        ((++seconds % 10)) || printf .
    done
    wait $!
}

room() {
    df -h --output=avail "$1" | tail -n 1 | tr -d ' '
}

rollout() {
    bash "$release/deploy/rollout-vps-paper.sh" "$commit" "$1" ${offhost:+"$offhost"}
}

stopped() {
    set +e                                      # Whatever else is missing, say what there is
    printf '\n\nIT STOPPED. %s\n' "$1"
    if [[ -s "$details" ]]; then
        printf '\nWhat the tools said last, all of it is in %s:\n' "$details"
        tail -n 30 "$details"
    fi
    printf '\nRoom on the disks:\n'
    df -h / "$data" "$rollbacks" 2>/dev/null | awk '!seen[$0]++'
    find "$data" "$rollbacks" -maxdepth 2 -type f -size +100M -printf '%s %TY-%Tm-%Td %p\n' 2>/dev/null | sort -k 2 | numfmt --to=iec
    docker system df
    exit 1
}

# The part that needs nobody any more
go() {
    local commit=$1 offhost=$2 release=$releases/$1 before name health old
    before=$settings-before-$(date -u +%Y%m%d-%H%M%S)
    shift 2
    for name in "$@"; do
        printf '\n\n'
        case "$name" in
            hyperliquid-crash-buyer)
                echo "THE CRASH BUYER ON PAPER"
                bash "$release/deploy/crash-buyer/install.sh" "$commit" || stopped "The crash buyer on paper was not updated."
                ;;
            hyperliquid-crash-buyer-test)
                echo "THE CRASH BUYER WITH TEST ORDERS"
                bash "$release/deploy/crash-buyer/install.sh" "$commit" test-orders || stopped "The crash buyer with test orders was not updated."
                ;;
            hyperliquid-bot)
                echo "THE PAPER BOT"
                if ! has_room >>"$details" 2>&1; then
                    printf 'Compressing copies of its data from earlier updates, which can take half an hour...'
                    quietly make_room || stopped "There is too little room for the update. The paper bot was not changed."
                    echo
                fi
                printf 'Building the new version, the old one goes on...'
                quietly rollout --prepare-crypto || stopped "The new version could not be built. The paper bot was not changed."

                cp -a "$settings" "$before"
                # Two of them would each buy the same crash, and the dashboard shows the one in its own container.
                if version_of hyperliquid-crash-buyer >/dev/null && ! grep -qx CRASH_BUYER_ENABLED=false "$settings/bot.env"; then
                    sed -i '/^CRASH_BUYER_ENABLED=/d' "$settings/bot.env"
                    printf '\nCRASH_BUYER_ENABLED=false\n' >>"$settings/bot.env"
                fi
                printf '\nSaving a copy of its data (%s)...' "$(size)"
                if ! quietly rollout --crypto-only; then
                    cp -a "$before/." "$settings/"
                    for _ in {1..60}; do
                        health=$(docker container inspect --format '{{.State.Health.Status}}' "$name" 2>/dev/null || echo gone)
                        [[ "$health" != healthy ]] || break
                        sleep 5
                    done
                    old=$(version_of "$name" || true)
                    stopped "The change to the new version failed. The paper bot now runs version ${old:0:7}, and Docker says it is $health."
                fi
                printf '\nThe paper bot runs version %s. Its settings from before are in %s.\n' "${commit:0:7}" "$before"
                printf 'Room left on the disks: %s for the bot, %s for copies of its data.\n' "$(room "$data")" "$(room "$rollbacks")"
                ;;
        esac
    done
    printf '\n\nDONE. All of it runs version %s now.\n' "${commit:0:7}"
}

if [[ "${1:-}" == --go ]]; then
    go "${@:2}"
else
    main "$@"
fi
