#!/usr/bin/env sh
# make screenshots: the README's screenshots from the self-contained keyless image.
#
# Builds the Dockerfile's deploy stage (the API with its demo database seeded at build
# time from the committed configs, model and judge cache; no key anywhere), runs it on
# a spare port, serves the built web app with vite preview pointing at it, and captures
# every tab at 1280x800 and Overview at 390 px into docs/screenshots/. Then stops both.
set -eu
PORT="${SHOTS_API_PORT:-18000}"
WEB="${SHOTS_WEB_PORT:-4173}"
NAME=roi-engine-shots

docker build --target deploy -t roi-engine:deploy .
docker rm -f "$NAME" >/dev/null 2>&1 || true
# keyless: no OPENROUTER_API_KEY, live judging off (its default)
docker run -d --rm --name "$NAME" -e PORT="$PORT" -e WARM_URL="http://127.0.0.1:$PORT" \
  -p "$PORT:$PORT" roi-engine:deploy >/dev/null
trap 'docker stop "$NAME" >/dev/null 2>&1 || true; [ -n "${PREVIEW:-}" ] && kill "$PREVIEW" 2>/dev/null || true' EXIT
printf "waiting for the API"
until curl -sf "localhost:$PORT/health" >/dev/null 2>&1; do printf "."; sleep 2; done
echo " up"
# the page caches warm in the background; wait so the first capture is not a skeleton
until curl -sf "localhost:$PORT/health" | grep -q '"state":"done"'; do sleep 2; done

cd frontend
npm run build >/dev/null
API_URL="http://localhost:$PORT" npx vite preview --port "$WEB" --strictPort >/dev/null 2>&1 &
PREVIEW=$!
until curl -sf "localhost:$WEB" >/dev/null 2>&1; do sleep 1; done
node scripts/screenshots.mjs "http://localhost:$WEB" "${SHOTS_INDUSTRY:-chatbot}" "${SHOTS_PERIOD:-2026-11}"
