#!/usr/bin/env sh
# The demo stack, for recording: make demo, make demo-reset (make demo-check is
# scripts/demo_check.py). Postgres, the API and the web app through docker compose, with
# the key from .env at run time (live judging), the seeded data and the judge cache, the
# demo clock, and Live mode at LIVE_RATE (0.3 a second per industry by default), stopping
# 15 s after the last viewer leaves (LIVE_LINGER): a simulator left running keeps making
# band items, and each costs a judge request. OpenRouter's /key can run a few requests
# behind right after a batch run (6 on 21 Dec, caught up within the hour): set
# JUDGE_KEY_LAG to take that many off its count, so the reserve holds.
#
#   scripts/demo.sh up         start it; snapshot the freshly seeded data when there is no
#                              snapshot, or when it was built from other files
#   scripts/demo.sh snapshot   seed afresh and snapshot it (data/demo-snapshot.dump), with
#                              the fingerprint of the files it was built from beside it
#                              (data/demo-snapshot.json: configs, model, judge answers...)
#   scripts/demo.sh reset      restore the snapshot in seconds, for a retake; refused when
#                              the snapshot is stale (a judge-day run, a retrain, a config)
#   scripts/demo.sh current    exit 0 if the snapshot matches the files on disk
set -eu
SNAP=data/demo-snapshot.dump
META=data/demo-snapshot.json

# Is the snapshot built from the files the API image holds now? Prints why not.
current() {
  [ -f "$SNAP" ] || { echo "no snapshot yet"; return 1; }
  [ -f "$META" ] || { echo "the snapshot has no fingerprint"; return 1; }
  docker compose exec -T api roi fingerprint --compare - < "$META"
}

wait_api() {
  printf "waiting for the API"
  until curl -sf localhost:8000/health >/dev/null 2>&1; do printf "."; sleep 3; done
  echo " up"
}

case "${1:-up}" in
  up)
    LIVE_RATE="${LIVE_RATE:-0.3}" LIVE_LINGER="${LIVE_LINGER:-15}" JUDGE_KEY_LAG="${JUDGE_KEY_LAG:-0}" docker compose up --build -d
    wait_api
    if why=$(current); then
      echo "snapshot: current"
    else
      echo "snapshot: $why; taking a new one"
      "$0" snapshot
    fi
    ;;
  snapshot)
    docker compose exec -T api roi seed --fresh
    # store every month's re-pricing at the next version's prices (like-for-like
    # comparison), so a restored snapshot answers Overview without re-scoring a month
    docker compose exec -T api roi precompute
    mkdir -p data
    docker compose exec -T db pg_dump -U roi -Fc roi > "$SNAP.tmp"
    docker compose exec -T api roi fingerprint > "$META.tmp"
    mv "$SNAP.tmp" "$SNAP" && mv "$META.tmp" "$META"
    docker compose restart api >/dev/null
    wait_api
    echo "snapshot: $SNAP ($META)"
    ;;
  current)
    current
    ;;
  reset)
    if ! why=$(current); then
      echo "the snapshot cannot be restored ($why): run make demo first" >&2
      exit 1
    fi
    docker compose stop api >/dev/null
    # verdicts bought since the snapshot cost requests: keep them through the restore
    docker compose exec -T db pg_dump -U roi -Fc --data-only -t judge_verdicts roi > data/verdicts.dump
    docker compose exec -T db pg_restore -U roi -d roi --clean --if-exists --single-transaction < "$SNAP"
    docker compose exec -T db psql -q -U roi -d roi -c "TRUNCATE judge_verdicts"
    docker compose exec -T db pg_restore -U roi -d roi --data-only < data/verdicts.dump
    LIVE_RATE="${LIVE_RATE:-0.3}" LIVE_LINGER="${LIVE_LINGER:-15}" JUDGE_KEY_LAG="${JUDGE_KEY_LAG:-0}" docker compose up -d api >/dev/null
    wait_api
    echo "restored $SNAP"
    ;;
  *)
    echo "usage: scripts/demo.sh up|snapshot|reset|current" >&2
    exit 2
    ;;
esac
