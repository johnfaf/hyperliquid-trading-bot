#!/usr/bin/env bash
# Run as the deployment user from a verified, root-owned release tree.
set -Eeuo pipefail
trap 'printf "Stopped at line %s: %s\n" "$LINENO" "$BASH_COMMAND" >&2' ERR

rev=${1:-}
mode=${2:---prepare-crypto}
offhost=${3:-yes}       # Without it only when the owner says so: deploy/update-server.sh explains what that means, and asks
if [[ $# -gt 3 || ! "$rev" =~ ^[0-9a-f]{40}$ || ! "$mode" =~ ^--(prepare-crypto|crypto-only)$ || ! "$offhost" =~ ^(yes|--without-offhost-copy)$ ]]; then
    printf '%s\n' "usage: rollout-vps-paper.sh FULL_GIT_SHA [--prepare-crypto|--crypto-only [--without-offhost-copy]]" >&2
    exit 2
fi
exec 9>"$HOME/.hyperliquid-paper-rollout.lock"
flock -n 9
release=$(cd -- "$(dirname -- "$0")/.." && pwd -P)
[[ "$release" == "/opt/hyperliquid-releases/$rev" ]]
untrusted=$(sudo -n find "$release" -xdev \( ! -user root -o -perm /022 -o -type l \) -print -quit)
[[ -z "$untrusted" ]]
[[ $(cat "$release/.archive-sha256") =~ ^[0-9a-f]{64}$ ]]
previous=/etc/hyperliquid-bot/paper
env_file="$previous/compose.env"
for path in "$previous" "$env_file" "$previous/bot.env" "$previous/compose.vps.yaml" "$previous/compose.vps.postgres.yaml"; do
    sudo -n test -e "$path"
    sudo -n test ! -L "$path"
    untrusted=$(sudo -n find "$path" -maxdepth 0 \( ! -user root -o -perm /022 \) -print)
    [[ -z "$untrusted" ]]
done
paper_data=/srv/hyperliquid-bot/paper
tag="hyperliquid-bot:paper-$rev"
runtime="hyperliquid-bot:vps"
compose=(sudo -n docker compose --project-directory "$previous" --env-file "$env_file")
overlay=$release/deploy/dashboard/hyperliquid-dashboard.compose.yml
# The files that the running version was started with. The new one brings its own, which take their place once it is up
rollback_compose=("${compose[@]}" -f "$previous/compose.vps.yaml" -f "$previous/compose.vps.postgres.yaml")
compose+=(-f "$release/deploy/vps/compose.vps.yaml" -f "$release/deploy/vps/compose.vps.postgres.yaml" -f "$overlay")

verify_paper() {
    if ! sudo -n docker exec -i "${2:-hyperliquid-bot}" python - <<'PY'
import os
import config
if (os.getenv("BOT_RUN_MODE") != "paper" or config.LIVE_TRADING_ENABLED
        or config.LIGHTER_LIVE_TRADING_ENABLED or bool(os.getenv("HL_AGENT_PRIVATE_KEY"))):
    raise SystemExit("paper-only configuration or signer absence not confirmed")
if config.DB_BACKEND not in {"sqlite", "dualwrite"} or config.DB_PATH != "/data/bot.db":
    raise SystemExit("SQLite is not confirmed as the authoritative paper ledger")
PY
    then
        return 1
    fi
    if [[ "${1:-runtime}" == configuration ]]; then
        return
    fi
    python3 - <<'PY'
import json
from urllib.error import HTTPError, URLError
from urllib.request import urlopen

try:
    response = urlopen("http://127.0.0.1:8080/api/execution-mode", timeout=5)
except HTTPError as exc:
    if exc.code != 503:
        raise
    response = exc
except (URLError, TimeoutError):
    raise SystemExit("execution-mode endpoint still warming up")
with response as body:
    readiness = json.load(body)
if (readiness.get("runtime_bound") is not True or readiness.get("paper_only") is not True
        or readiness.get("live_requested") is not False or readiness.get("signer_available") is not False):
    raise SystemExit("bot is not confirmed paper-only")
if readiness.get("live_entry_hold") != "strategy_evidence_human_approval_required":
    raise SystemExit("crypto live entry hold not confirmed")
PY
}

verify_paper configuration
sudo -n grep -Fx 'BOT_RUN_MODE=paper' "$env_file" >/dev/null
stock_env=/etc/hyperliquid-stock-paper/paper.env
if sudo -n test -e "$stock_env"; then
    stock_orders=$(sudo -n grep -E '^[[:space:]]*STOCK_PAPER_SEND_ORDERS[[:space:]]*=' "$stock_env" || true)
    if [[ -n "$stock_orders" && "$stock_orders" != STOCK_PAPER_SEND_ORDERS=false ]]; then
        printf '%s\n' "The shared stock credentials must stay read-only; use the worker's separate activation file." >&2
        exit 1
    fi
fi

rollback_dir=/srv/hyperliquid-bot/rollbacks
sudo -n findmnt -rn --mountpoint "$rollback_dir" >/dev/null
copies=2                # One of them on its way to the second computer
if [[ "$offhost" != yes ]]; then
    copies=1
fi
check_storage() {
    sudo -n python3 -I -B "$release/scripts/paper_storage_capacity.py" --paper-db "$paper_data/bot.db" \
        --stock-db /var/lib/hyperliquid-stock-paper/orders.sqlite3 --rollbacks "$rollback_dir" --copies "$copies" --require-rollout-space
}
check_storage

if [[ "$mode" != --crypto-only ]]; then
    # A new version takes 0.6 GiB of the disk that the bot writes to. It was several while PyTorch was part of it.
    docker_root=$(sudo -n docker info --format '{{.DockerRootDir}}')
    sudo -n python3 -I -c 'from shutil import disk_usage; import sys; sys.exit(0 if disk_usage(sys.argv[1]).free >= 4*1024**3 else "Docker storage reserve below 4 GiB")' "$docker_root"
    sudo -n docker build --build-arg RUN_AS_USER=bot --build-arg "BOT_BUILD_REVISION=$rev" \
        --label "org.opencontainers.image.revision=$rev" -t "$tag" "$release"
    sudo -n docker run --rm --network=none --entrypoint python "$tag" -B -c \
        'from pathlib import Path; assert Path("/app/deploy/vps/launch.py").is_file(); from src.trading.order_journal import OrderJournal; from src.trading.live_trader import LiveTrader; from scripts.run_stock_paper import AlpacaPaper; from src.ui.v2.app import create_app; create_app()'
fi

check_storage
if [[ "$mode" == --prepare-crypto ]]; then
    printf '%s\n' "Prepared crypto paper release $rev (no running services changed)"
    exit 0
fi
snapshot_dir=$rollback_dir
if [[ "$mode" == --crypto-only ]]; then
    [[ $(sudo -n docker image inspect --format '{{index .Config.Labels "org.opencontainers.image.revision"}}' "$tag") == "$rev" ]]
    if [[ "$offhost" == yes ]]; then
        receipt=/var/lib/hyperliquid-dashboard/offhost-restore.json
        [[ $(sudo -n stat -c '%u %a' "$receipt") == "0 600" ]]
        sudo -n test ! -L "$receipt"
        sudo -n python3 -I -B "$release/scripts/stop_paper.py" "$paper_data/bot.db" --check-only --receipt "$receipt"
    fi
    # Never reuse files from a previous attempt at deploying this revision.
    snapshot_dir=$(sudo -n mktemp -d "$rollback_dir/crypto-pre-$rev.XXXXXXXX")
fi
sudo -n python3 - "$paper_data" "$snapshot_dir" "$rev" <<'PY'
from contextlib import closing
from pathlib import Path
import sqlite3, sys

data, rollbacks = map(Path, sys.argv[1:3])
revision = sys.argv[3]
for kind, filename in (("bot", "bot.db"), ("decisions", "bot.decisions.sqlite3"), ("orders", "bot.orders.sqlite3"),
                       ("risk", "bot.risk.sqlite3"), ("funding", "bot.funding.sqlite3"),
                       ("signals", "bot.signals.sqlite3"), ("crash", "bot.crash_buyer.sqlite3"),
                       ("rewards", "bot.polymarket_rewards.sqlite3"),
                       ("stock", "/var/lib/hyperliquid-stock-paper/orders.sqlite3")):
    source = data / filename
    dest = rollbacks / f"{kind}-pre-{revision}.db"
    if dest.exists() or (kind != "bot" and not source.exists()):
        continue
    temporary = dest.with_suffix(".tmp")
    if temporary.exists():
        raise SystemExit("previous incomplete backup must be inspected first")
    with closing(sqlite3.connect(source.as_uri() + "?mode=ro", uri=True)) as src, closing(sqlite3.connect(temporary)) as out:
        # Pin one WAL snapshot so new bot writes cannot restart the large backup.
        src.execute("BEGIN")
        src.execute("SELECT count(*) FROM sqlite_master").fetchone()
        src.backup(out, pages=1024, sleep=0.05)
        src.rollback()
        if out.execute("PRAGMA quick_check").fetchone() != ("ok",):
            raise SystemExit("pre-rollout SQLite backup failed quick_check")
    temporary.chmod(0o600)
    temporary.replace(dest)
PY
printf '%s\n' "Verified SQLite rollback snapshots: $snapshot_dir"
old_container=$(sudo -n docker inspect --format '{{.Id}}' hyperliquid-bot)
old_id=$(sudo -n docker inspect --format '{{.Image}}' "$old_container")
if sudo -n docker inspect --format '{{range .Config.Env}}{{println .}}{{end}}' "$old_container" |
    grep -Fx 'DASHBOARD_V2_PRIMARY=true' >/dev/null; then
    rollback_compose+=(-f "$overlay")
fi
sudo -n docker tag "$old_id" "hyperliquid-bot:pre-$rev"
rollback() {
    printf '%s\n' "Rollout failed. The last lines of the new version:" >&2
    sudo -n docker logs --tail 15 hyperliquid-bot 2>&1 | cut -c 1-300 >&2 || true
    printf '%s\n' "Restoring previous image (no database restore attempted)." >&2
    sudo -n docker tag "$old_id" "$runtime"
    "${rollback_compose[@]}" up -d --no-build --no-deps --force-recreate bot
}
if [[ "$mode" == --crypto-only ]]; then
    [[ $(sudo -n docker inspect --format '{{.State.Running}}' "$old_container") == true ]]
    [[ $(sudo -n docker inspect --format '{{range .Mounts}}{{if eq .Destination "/data"}}{{.Type}} {{.Source}}{{end}}{{end}}' "$old_container") == "bind $paper_data" ]]
    verify_paper configuration "$old_container"
    # Open paper trades may stay open: the next start fills a stop that was reached in between.
    stop=(docker stop -t 120 "$old_container")
    if [[ "$offhost" == yes ]]; then
        stop=(python3 -I -B "$release/scripts/stop_paper.py" "$paper_data/bot.db" --container "$old_container" --receipt "$receipt")
    fi
    if ! sudo -n "${stop[@]}"; then
        if [[ $(sudo -n docker inspect --format '{{.State.Running}}' "$old_container") == false ]]; then
            sudo -n docker start "$old_container"
        fi
        exit 1
    fi
fi
if ! sudo -n docker tag "$tag" "$runtime"; then
    if [[ "$mode" == --crypto-only ]]; then
        sudo -n docker start "$old_container"
    fi
    exit 1
fi
if ! "${compose[@]}" up -d --no-build --no-deps --force-recreate bot; then
    rollback
    exit 1
fi
ready=false
deadline=$((SECONDS + 180))
while (( SECONDS < deadline )); do
    if [[ $(sudo -n docker inspect --format '{{.State.Health.Status}}' hyperliquid-bot) == healthy ]]; then
        if verify_paper && curl -fsS --max-time 4 http://127.0.0.1:8080/api/health |
            python3 -c 'import json,sys; sys.exit(json.load(sys.stdin)["version"]["commit"] != sys.argv[1])' "$rev" &&
            curl -s --max-time 4 -D - -o /dev/null http://127.0.0.1:8080/decision-coverage |
            grep -i '^location: /login' >/dev/null; then
            ready=true
            break
        fi
    fi
    sleep 3
done
if [[ "$ready" != true ]]; then
    rollback
    exit 1
fi
sudo -n install -m 0644 "$release/deploy/vps/compose.vps.yaml" "$release/deploy/vps/compose.vps.postgres.yaml" "$previous/"
printf '%s\n' "Verified crypto paper release $rev; stock and research services were not changed"
