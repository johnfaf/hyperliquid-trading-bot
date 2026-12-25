#!/usr/bin/env bash
# Run the crash buyer in a small Docker container of its own.  Paper money only: it holds no keys.
# It does not touch the main bot, its data or its settings.  See docs/crash-buyer.md.
#
#   curl -fsSL https://raw.githubusercontent.com/johnfaf/hyperliquid-trading-bot/main/deploy/crash-buyer/install.sh | sudo bash
#
# Run it again to update; the paper account is kept.  Add "-s -- FULL_GIT_SHA" to pick a version.
set -euo pipefail

fail() {
    printf '%s\n' "$*" >&2
    exit 1
}

# In a function, so a download that breaks off halfway runs nothing.
main() {
    local version=${1:-main} name=hyperliquid-crash-buyer state=/var/lib/hyperliquid-crash-buyer
    local work commit started looked
    [[ "$version" =~ ^(main|[0-9a-f]{40})$ ]] || fail "The version must be main or a full 40-character commit."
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
    docker build -q -t "$name:$commit" -f "$work/source/deploy/crash-buyer/Dockerfile" "$work/source" >/dev/null

    install -d -m 0700 -o 10001 -g 10001 "$state"
    docker stop -t 20 "$name" >/dev/null 2>&1 || true
    docker rm -f "$name" >/dev/null 2>&1 || true
    started=$(date +%s)
    docker run -d --name "$name" --restart unless-stopped --read-only --cap-drop ALL \
        --security-opt no-new-privileges --memory 256m --cpus 0.5 --pids-limit 64 --tmpfs /tmp \
        --log-driver json-file --log-opt max-size=10m --log-opt max-file=3 \
        --mount "type=bind,src=$state,dst=/data" "$name:$commit" >/dev/null

    echo "Started. Waiting for its first price check (up to two minutes)..."
    for _ in {1..40}; do
        sleep 3
        # Must be later than the start, or an update would be judged by the version it replaced.
        looked=$(docker exec "$name" python -c "import sqlite3; print(sqlite3.connect('/data/bot.crash_buyer.sqlite3').execute('SELECT seen_ms / 1000 FROM account').fetchone()[0])" 2>/dev/null || true)
        if (( ${looked:-0} > started )); then
            printf '\nThe crash buyer is running, on paper money. Version %s.\n' "${commit:0:7}"
            docker exec "$name" python -m scripts.crash_buyer status
            printf '\nIt needs about six minutes to load prices before it can buy. To see how it is doing:\n'
            printf '  sudo docker exec %s python -m scripts.crash_buyer status\n' "$name"
            return
        fi
    done
    docker logs --tail 20 "$name" >&2
    fail "It started but has not seen a price yet. Its last log lines are above."
}

main "$@"
