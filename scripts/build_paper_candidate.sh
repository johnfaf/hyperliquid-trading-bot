#!/usr/bin/env bash
# Build only on the disposable CI Docker host, never the trading VPS.
set -Eeuo pipefail
revision=$(git rev-parse HEAD)
[[ "$revision" =~ ^[0-9a-f]{40}$ && "$revision" == "${GITHUB_SHA:?expected CI source revision}" ]]
tag="hyperliquid-paper-candidate:$revision"
docker build --pull --platform linux/amd64 --build-arg "BOT_BUILD_REVISION=$revision" --tag "$tag" .
image=$(docker image inspect --format '{{.Id}}' "$tag")
python3 -B -m scripts.paper_candidate_drill verify "$revision" "$image" "$@"
