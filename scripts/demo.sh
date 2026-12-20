#!/usr/bin/env sh
# The demo stack, for recording: make demo, make demo-reset (make demo-check is
# scripts/demo_check.py). Postgres, the API and the web app through docker compose, with
# the key from .env at run time (live judging), the seeded data and the judge cache, the
# demo clock, and Live mode at LIVE_RATE (0.3 a second per industry by default).
#
#   scripts/demo.sh up         start it; the first time, snapshot the freshly seeded data
#   scripts/demo.sh snapshot   seed afresh and snapshot it (data/demo-snapshot.dump)
#   scripts/demo.sh reset      restore the snapshot in seconds, for a retake
set -eu
SNAP=data/demo-snapshot.dump

wait_api() {
  printf "waiting for the API"
  until curl -sf localhost:8000/health >/dev/null 2>&1; do printf "."; sleep 3; done
  echo " up"
}

case "${1:-up}" in
  up)
    LIVE_RATE="${LIVE_RATE:-0.3}" docker compose up --build -d
    wait_api
    if [ ! -f "$SNAP" ]; then "$0" snapshot; fi
    ;;
  snapshot)
    docker compose exec -T api roi seed --fresh
    mkdir -p data
    docker compose exec -T db pg_dump -U roi -Fc roi > "$SNAP"
    docker compose restart api >/dev/null
    wait_api
    echo "snapshot: $SNAP"
    ;;
  reset)
    if [ ! -f "$SNAP" ]; then echo "no snapshot yet: run make demo first" >&2; exit 1; fi
    docker compose stop api >/dev/null
    # verdicts bought since the snapshot cost requests: keep them through the restore
    docker compose exec -T db pg_dump -U roi -Fc --data-only -t judge_verdicts roi > data/verdicts.dump
    docker compose exec -T db pg_restore -U roi -d roi --clean --if-exists --single-transaction < "$SNAP"
    docker compose exec -T db psql -q -U roi -d roi -c "TRUNCATE judge_verdicts"
    docker compose exec -T db pg_restore -U roi -d roi --data-only < data/verdicts.dump
    LIVE_RATE="${LIVE_RATE:-0.3}" docker compose up -d api >/dev/null
    wait_api
    echo "restored $SNAP"
    ;;
  *)
    echo "usage: scripts/demo.sh up|snapshot|reset" >&2
    exit 2
    ;;
esac
