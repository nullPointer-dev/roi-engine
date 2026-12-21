"""Live judging: the API asks the judge about new band items as they arrive.

The fourth place allowed to call the network (with scripts/llm_status.py, judge_day.py
and summarise_week.py), and only when JUDGE_LIVE is on and OPENROUTER_API_KEY is set at
run time (docker compose passes it from .env; it is never baked into an image, logged,
returned or sent to the browser). Tests and CI use a fake transport.

- **What is asked.** A transaction the classifier leaves in the band (status
  needs_review, decided by ML, with a reply) gets its judge item: the same prompt,
  policy, free models and JSON schema as scripts/judge_day.py, by the same cache key.
  A key already answered (in the committed batch cache or the database) is never asked:
  its transactions are re-scored with the known verdict straight away (and at start-up,
  for any left waiting, say by restoring a snapshot taken before the verdict).
- **Batches.** Up to `batch` items of one policy per request, flushed every `flush_s`
  seconds; a request times out after the client's timeout (60 s: one item took 8.6 s
  on the free tier, and a batch of five can pass 30 s).
- **Never into a new day.** An item waits at most `pending_max_age` (30 min) to be
  asked; everything pending is dropped when the UTC day changes, so the new day's
  allowance goes to the day's batch runs first. Dropped items wait for them, or a person.
- **Failures.** A failed attempt (an error, a timeout, a malformed answer) counts
  against the day like any request, so failures must not repeat at the flush rate. After
  one, automatic asking backs off 60 s, doubling to 10 minutes, reset by a success. An
  item is tried at most MAX_ATTEMPTS (2) times, then waits for a person (logged). A 402,
  or a 429 when /key shows none left (BatchAsker's rule), stops asking until the UTC day
  changes. "Ask the judge now" is a person's click: it skips the backoff and the attempt
  cap, but not the day's stop, the reserve or the hourly cap.
- **Budget.** The free tier's 50 requests a day are per account, shared with judge-day.
  Before each request the remaining count is read from /key (cached for a minute, and
  counted down for each request sent since); asking stops at `reserve` left and at
  `max_per_hour` requests in the last hour.
- **After an answer.** Each verdict is stored (judge_verdicts, with model, time,
  latency, reason, live) and its transactions are re-scored like any judge decision;
  Live mode's viewers get an `update` with the new outcome.
"""

from __future__ import annotations

import logging
import threading
import time
from collections import deque
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from datetime import UTC, date, datetime
from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session, sessionmaker

from roi_api.db.tables import JudgeVerdictRow, ResultRow, TransactionRow
from roi_api.services import scoring
from roi_api.services.configs import DbSource
from roi_api.services.judge import (
    PROMPT_VERSION,
    SCHEMA,
    SYSTEM,
    Answer,
    CachedJudge,
    cache_key,
    parse_verdicts,
    policy_for,
    stored_answers,
)
from roi_api.services.llm import (
    Allowance,
    LLMError,
    Transport,
    allowance,
    content_json,
    is_free,
    structured_chat_body,
    usage_of,
)
from roi_engine.classify import exchange_of

log = logging.getLogger("roi_api.judge_live")

TxnKey = tuple[str, str]

UNREACHABLE = "can't reach OpenRouter to read today's allowance"

MAX_ATTEMPTS = 2
"""Automatic attempts per item; after that it waits for a person."""
BACKOFF_FIRST = 60.0
BACKOFF_MAX = 600.0
"""After a failed request, wait this long before the next automatic one, doubling."""


@dataclass(slots=True)
class Pending:
    key: str
    request: str | None
    reply: str
    policy: str
    models: tuple[str, ...]
    industry: str
    txns: set[TxnKey] = field(default_factory=set)
    attempts: int = 0
    queued_at: float = 0.0
    """When it was first queued (the worker's clock)."""


@dataclass(slots=True)
class Status:
    """What Review shows: whether live judging runs, and the day's budget."""

    live: bool
    key_set: bool
    remaining: int | None
    limit: int | None
    used: int | None
    reserve: int
    max_per_hour: int
    sent_last_hour: int
    failed_last_hour: int
    pending: int
    oldest_pending_s: float | None
    """How long the oldest item has waited to be asked, in seconds."""
    stopped: str | None
    key_remaining: int | None = None
    """What OpenRouter's /key says is left (before the lag is taken off)."""
    key_lag: int = 0
    ask_blocked: str | None = None
    """Why "Ask the judge now" cannot work now (the day's stop, the reserve, the hourly
    cap; a backoff does not block a person's click), or None."""


class LiveJudge:
    def __init__(
        self,
        factory: sessionmaker[Session],
        client: Transport,
        *,
        batch: int = 5,
        reserve: int = 3,
        max_per_hour: int = 20,
        pending_max_age: float = 1800.0,
        key_lag: int = 0,
        allowance_ttl: float = 60.0,
        cached: Callable[[], CachedJudge] | None = None,
        on_update: Callable[[str, list[Any]], object] | None = None,
        clock: Callable[[], float] = time.monotonic,
        today: Callable[[], date] = lambda: datetime.now(UTC).date(),
    ) -> None:
        self.factory = factory
        self.client = client
        self.batch = batch
        self.reserve = reserve
        self.max_per_hour = max_per_hour
        self.allowance_ttl = allowance_ttl
        self.pending_max_age = pending_max_age
        self.key_lag = key_lag
        """OpenRouter's /key count runs behind the requests really sent (by about 6 on 21
        Dec): this many are taken off its remaining count, so the reserve holds."""
        self.cached = cached
        self.on_update = on_update
        self.clock = clock
        self.today = today
        self._inbox: list[TxnKey] = []
        self._pending: dict[str, Pending] = {}
        self._lock = threading.Lock()
        self._ask = threading.Lock()  # one request at a time, for the budget's sake
        self._sent: deque[float] = deque()
        self._allowance: tuple[float, Allowance | None] | None = None
        self._unread: LLMError | None = None
        """The last read of /key failed (cached with it for the TTL)."""
        self._since_read = 0
        self._failed: deque[float] = deque()
        self._backoff = 0.0
        """Seconds to wait after the last failure (0 after a success)."""
        self._resume_at = 0.0
        self._day_stop: tuple[date, str] | None = None
        """Asking stopped until the UTC day changes (a 402, or the daily limit)."""
        self._queue_day: date = today()
        """The UTC day the queue belongs to; it is emptied when the day changes."""
        self._gave_up: set[str] = set()
        """Keys tried MAX_ATTEMPTS times: they wait for a person (Ask now still works)."""
        self.stopped: str | None = None

    # ------------------------------------------------------------------ intake

    def notice(self, results: Sequence[Any]) -> None:
        """Called after scoring: band results join the next batch (thread-safe)."""
        keys = [
            (r.tenant, r.transaction_id)
            for r in results
            if r.status.value == "needs_review" and r.method.value == "ml"
        ]
        if keys:
            with self._lock:
                self._inbox.extend(keys)

    def _items(
        self, session: Session, keys: Sequence[TxnKey]
    ) -> tuple[list[Pending], list[TxnKey]]:
        """For these transactions, if still waiting: the judge items still to ask, and the
        transactions whose verdict is already known (to re-score, never to ask again)."""
        if not keys:
            return [], []
        return split_waiting(session, self.known(session), waiting(session, keys))

    def known(self, session: Session) -> CachedJudge:
        """Every verdict already bought: the committed batch cache and the database."""
        base = self.cached() if self.cached else CachedJudge([])
        return base.with_answers(stored_answers(session))

    def _rescore_known(self, txns: Sequence[TxnKey]) -> list[Any]:
        """Apply verdicts already bought to transactions still waiting: no request."""
        if not txns:
            return []
        with self.factory() as session:
            results = list(scoring.rescore(session, sorted(set(txns)), trigger="judge").results)
        self._announce(results)
        return results

    def _announce(self, results: Sequence[Any]) -> None:
        if not self.on_update or not results:
            return
        by_industry: dict[str, list[Any]] = {}
        for r in results:
            by_industry.setdefault(r.industry, []).append(r)
        for industry, rs in by_industry.items():
            self.on_update(industry, rs)

    # ------------------------------------------------------------------ budget

    def _remaining(self) -> Allowance:
        """The day's free requests left: read from /key at most once per TTL, counted
        down per request sent since. A failed read is cached for the TTL too (raised
        again without a new attempt), so a network outage costs one slow read a minute,
        not one per page, and is logged once."""
        now = self.clock()
        if self._allowance is None or now - self._allowance[0] > self.allowance_ttl:
            try:
                self._allowance = (now, allowance(self.client))
                self._unread = None
            except LLMError as err:
                self._allowance = (now, None)
                self._unread = err
                log.warning("live judge: %s (%s)", UNREACHABLE, err.status or "no answer")
            self._since_read = 0
        if self._unread is not None:
            raise self._unread
        a = self._allowance[1]
        assert a is not None
        if a.remaining is None:
            return a
        used = None if a.used is None else a.used + self.key_lag + self._since_read
        return Allowance(a.limit, used, a.remaining - self.key_lag - self._since_read)

    def can_ask(self, *, manual: bool = False) -> bool:
        """Whether a request may go now. `manual` (Ask now, a person's click) skips the
        backoff after a failure; the day's stop, the reserve and the hourly cap apply."""
        now = self.clock()
        if self._day_stop is not None:
            if self._day_stop[0] == self.today():
                self.stopped = self._day_stop[1]
                return False
            self._day_stop = None  # a new UTC day: the allowance is back
        if not manual and now < self._resume_at:
            self.stopped = (
                f"backing off after a failed request: next try in {self._resume_at - now:.0f} s"
            )
            return False
        while self._sent and now - self._sent[0] > 3600:
            self._sent.popleft()
        if len(self._sent) >= self.max_per_hour:
            self.stopped = (
                f"{len(self._sent)} judge requests in the last hour (cap {self.max_per_hour})"
            )
            return False
        try:
            a = self._remaining()
        except LLMError:
            self.stopped = UNREACHABLE
            return False
        if a.remaining is not None and a.remaining <= self.reserve:
            self.stopped = f"only {a.remaining} free requests left today (reserve {self.reserve})"
            return False
        self.stopped = None
        return True

    def status(self) -> Status:
        unread = False
        try:
            a = self._remaining()
        except LLMError:
            a, unread = Allowance(None, None, None), True
        now = self.clock()
        return Status(
            live=True,
            key_set=True,
            remaining=a.remaining,
            key_remaining=(
                None if a.remaining is None else a.remaining + self.key_lag + self._since_read
            ),
            key_lag=self.key_lag,
            limit=a.limit,
            used=a.used,
            reserve=self.reserve,
            max_per_hour=self.max_per_hour,
            sent_last_hour=sum(1 for t in self._sent if now - t <= 3600),
            failed_last_hour=sum(1 for t in self._failed if now - t <= 3600),
            pending=len(self._pending) + len(self._inbox),
            oldest_pending_s=(
                round(now - min(p.queued_at for p in self._pending.values()), 1)
                if self._pending
                else None
            ),
            # paused at the reserve or the cap even before it next tries to ask; and
            # when today's allowance cannot be read, nothing may be asked
            stopped=UNREACHABLE if unread else self._why_stopped(now) or self._ask_blocked(now, a),
            ask_blocked=UNREACHABLE if unread else self._ask_blocked(now, a),
        )

    def _ask_blocked(self, now: float, a: Allowance) -> str | None:
        if self._day_stop is not None and self._day_stop[0] == self.today():
            return self._day_stop[1]
        sent = sum(1 for t in self._sent if now - t <= 3600)
        if sent >= self.max_per_hour:
            return f"{sent} judge requests in the last hour (cap {self.max_per_hour})"
        if a.remaining is not None and a.remaining <= self.reserve:
            return f"only {a.remaining} free requests left today (reserve {self.reserve})"
        return None

    def _why_stopped(self, now: float) -> str | None:
        """Why asking is paused now: the day's stop, a backoff still running, or the last
        refusal (the reserve, the hourly cap). A backoff that has run out is not news."""
        if self._day_stop is not None and self._day_stop[0] == self.today():
            return self._day_stop[1]
        if now < self._resume_at:
            return f"backing off after a failed request: next try in {self._resume_at - now:.0f} s"
        if self.stopped and self.stopped.startswith("backing off"):
            return None
        return self.stopped

    # ------------------------------------------------------------------ asking

    def _request(self, items: Sequence[Pending], *, manual: bool = False) -> dict[str, Answer]:
        """One request for items of one policy; empty when stopped, failed or timed out."""
        with self._ask:
            if not self.can_ask(manual=manual):
                return {}
            ids = {f"i{n + 1}": it for n, it in enumerate(items)}
            body = structured_chat_body(
                list(items[0].models),
                [
                    {"role": "system", "content": SYSTEM},
                    {
                        "role": "user",
                        "content": f"Policy: {items[0].policy}\n\nItems:\n" + _listing(ids),
                    },
                ],
                SCHEMA,
                max_tokens=max(8192, 600 * len(ids)),
                reasoning_effort="low",
            )
            started = datetime.now(UTC)
            self._sent.append(self.clock())
            self._since_read += 1
            for it in items:
                it.attempts += 1
            log.info("live judge: asking about %d items (%s)", len(ids), items[0].industry)
            try:
                resp = self.client.post("/chat/completions", body)
            except LLMError as err:
                self._failure(items, f"HTTP {err.status}" if err.status else "no answer")
                if err.status == 402:
                    self._stop_for_today("402: the balance is negative, which blocks free models")
                elif err.status == 429 and self._none_left():
                    self._stop_for_today("429: the daily free-model limit is reached")
                return {}
            latency = round((datetime.now(UTC) - started).total_seconds(), 2)
            verdicts = parse_verdicts(resp.body, set(ids))
            if verdicts is None:
                _, finish = content_json(resp.body)
                self._failure(items, f"a malformed answer (finish {finish})")
                return {}
            self._backoff = 0.0
            self._resume_at = 0.0
            log.info("live judge: %d verdicts in %.1f s", len(verdicts), latency)
            u = usage_of(resp.body)
            n = len(ids)
            model = str(resp.body.get("model") or items[0].models[0])
            return {
                ids[i].key: Answer(
                    label=v["label"],
                    confidence=v["confidence"],
                    reason=v["reason"],
                    model=model,
                    tokens_in=round(u.prompt / n),
                    tokens_out=round(u.completion / n),
                    reasoning_tokens=round(u.reasoning / n),
                    batch=n,
                    date=started.date().isoformat(),
                    at=started.isoformat(timespec="seconds"),
                    latency_s=latency,
                    prompt_version=PROMPT_VERSION,
                    live=True,
                )
                for i, v in verdicts.items()
            }

    def _failure(self, items: Sequence[Pending], what: str) -> None:
        """A failed attempt counts against the day: back off, and give up on items tried
        MAX_ATTEMPTS times (they wait for a person)."""
        now = self.clock()
        self._failed.append(now)
        while self._failed and now - self._failed[0] > 3600:
            self._failed.popleft()
        self._backoff = min(BACKOFF_MAX, self._backoff * 2 or BACKOFF_FIRST)
        self._resume_at = now + self._backoff
        self.stopped = f"backing off after a failed request: next try in {self._backoff:.0f} s"
        log.warning(
            "live judge request failed (%s); backing off %.0f s, items stay waiting",
            what,
            self._backoff,
        )
        for it in items:
            if it.attempts >= MAX_ATTEMPTS:
                self._gave_up.add(it.key)
                self._pending.pop(it.key, None)
                log.warning(
                    "live judge: gave up on an item after %d attempts; it waits for a person",
                    it.attempts,
                )

    def _none_left(self) -> bool:
        """After a 429: re-read the day's count; none left means the daily limit."""
        try:
            self._allowance = None
            a = self._remaining()
        except LLMError:
            return False
        return a.remaining is not None and a.remaining <= 0

    def _stop_for_today(self, why: str) -> None:
        self._day_stop = (self.today(), why)
        self.stopped = why
        log.warning("live judge stopped for the day: %s", why)

    def _apply(self, answers: dict[str, Answer], items: Sequence[Pending]) -> list[Any]:
        """Store the verdicts, re-score their transactions; the new results."""
        if not answers:
            return []
        by_key = {it.key: it for it in items}
        with self.factory() as session:
            for key, a in answers.items():
                first = sorted(by_key[key].txns)[0]
                session.merge(
                    JudgeVerdictRow(
                        key=key,
                        label=a.label,
                        confidence=a.confidence,
                        reason=a.reason,
                        model=a.model,
                        tokens_in=a.tokens_in,
                        tokens_out=a.tokens_out,
                        reasoning_tokens=a.reasoning_tokens,
                        batch=a.batch,
                        date=a.date,
                        at=a.at,
                        latency_s=a.latency_s,
                        prompt_version=a.prompt_version,
                        live=True,
                        tenant=first[0],
                        transaction_id=first[1],
                    )
                )
            session.commit()
            txns = sorted({t for k in answers for t in by_key[k].txns})
            report = scoring.rescore(session, txns, trigger="judge")
            return list(report.results)

    def flush(self) -> list[Any]:
        """Ask about everything waiting, in batches of one policy; the re-scored results."""
        with self._lock:
            inbox, self._inbox = self._inbox, []
        done: list[Any] = []
        now = self.clock()
        today = self.today()
        if self._queue_day != today:
            # never carry the queue into a new day: the new allowance is for the day's
            # batch runs first (yesterday's leftovers wait for them, or a person)
            if self._pending or inbox:
                log.info(
                    "live judge: a new UTC day; dropped %d pending items",
                    len(self._pending) + len(inbox),
                )
            self._pending.clear()
            inbox = []
            self._queue_day = today
        if inbox:
            with self.factory() as session:
                items, known = self._items(session, inbox)
            for p in items:
                if p.key in self._gave_up:
                    continue  # tried enough: it waits for a person
                p.queued_at = now
                held = self._pending.setdefault(p.key, p)
                held.txns |= p.txns
            done.extend(self._rescore_known(known))
        stale = [k for k, p in self._pending.items() if now - p.queued_at > self.pending_max_age]
        for k in stale:  # too old to ask live: the next batch run or a person
            del self._pending[k]
        if stale:
            log.info(
                "live judge: %d items waited over %.0f s; left for the batch run or a person",
                len(stale),
                self.pending_max_age,
            )
        if not self._pending:
            return done
        groups: dict[tuple[str, tuple[str, ...]], list[Pending]] = {}
        for p in self._pending.values():
            groups.setdefault((p.policy, p.models), []).append(p)
        for items in groups.values():
            for i in range(0, len(items), self.batch):
                part = items[i : i + self.batch]
                answers = self._request(part)
                if not answers:
                    # stopped (budget, cap, the day) or failed (backing off): the rest
                    # stay waiting for a later flush
                    return done
                for key in answers:
                    self._pending.pop(key, None)
                results = self._apply(answers, part)
                done.extend(results)
                self._announce(results)
        return done

    def ask_now(self, tenant: str, transaction_id: str) -> tuple[list[Any], str | None]:
        """One request for one waiting transaction: its re-scored result, or why not."""
        with self.factory() as session:
            items, known = self._items(session, [(tenant, transaction_id)])
        if known:  # bought before (a batch run, or live before a reset): apply it
            return self._rescore_known(known), None
        if not items:
            return [], "it is not waiting for the judge"
        held = self._pending.get(items[0].key)
        if held is not None:  # the same item, with its attempts so far
            held.txns |= items[0].txns
            items = [held]
        answers = self._request(items, manual=True)
        if not answers:
            return [], self.stopped or "the judge did not answer; it stays waiting"
        self._pending.pop(items[0].key, None)
        self._gave_up.discard(items[0].key)
        results = self._apply(answers, items)
        self._announce(results)
        return results, None


def waiting(session: Session, keys: Sequence[TxnKey] | None = None) -> list[tuple[Any, Any]]:
    """Current results waiting for the judge (needs_review, decided by ML), with their
    transactions: these keys only, or all of them."""
    q = (
        select(ResultRow, TransactionRow)
        .join(
            TransactionRow,
            (TransactionRow.tenant == ResultRow.tenant)
            & (TransactionRow.transaction_id == ResultRow.transaction_id),
        )
        .where(
            ResultRow.is_current.is_(True),
            ResultRow.status == "needs_review",
            ResultRow.method == "ml",
        )
    )
    if keys is None:
        return [(r, t) for r, t in session.execute(q)]
    wanted = set(keys)
    out: list[tuple[Any, Any]] = []
    ids = sorted({txn for _, txn in wanted})
    for i in range(0, len(ids), 500):
        part = ids[i : i + 500]
        for r, t in session.execute(q.where(ResultRow.transaction_id.in_(part))):
            if (r.tenant, r.transaction_id) in wanted:
                out.append((r, t))
    return out


def split_waiting(
    session: Session, judge: CachedJudge, rows: Sequence[tuple[Any, Any]]
) -> tuple[list[Pending], list[TxnKey]]:
    """Waiting transactions, split into judge items still to ask (grouped by cache key)
    and transactions whose verdict is already known. A transaction whose config has no
    judge, or no reply to judge, is neither: it waits for a person."""
    source = DbSource(session)
    out: dict[str, Pending] = {}
    known: list[TxnKey] = []
    for r, t in rows:
        cfg = source.resolve(r.config_name, r.config_version).config
        jc = cfg.classification.ml.judge
        ex = exchange_of(t.signals, cfg)
        if jc is None or ex.reply is None:
            continue
        models = tuple(m for m in jc.models if is_free(m))
        if not models:
            continue
        policy = policy_for(jc, t.journey)
        if judge.answer(policy, ex.request, ex.reply, models) is not None:
            known.append((r.tenant, r.transaction_id))
            continue
        key = cache_key(policy, ex.request, ex.reply)
        p = out.setdefault(key, Pending(key, ex.request, ex.reply, policy, models, r.industry))
        p.txns.add((r.tenant, r.transaction_id))
    return list(out.values()), known


def apply_known(factory: sessionmaker[Session], cached: Callable[[], CachedJudge]) -> int:
    """At start-up: re-score every transaction waiting for the judge whose verdict is
    already known (bought after a snapshot that is then restored, say). No request.
    Returns how many were re-scored."""
    with factory() as session:
        judge = cached().with_answers(stored_answers(session))
        _, known = split_waiting(session, judge, waiting(session))
        if known:
            scoring.rescore(session, sorted(set(known)), trigger="judge")
    if known:
        log.info("applied %d known judge verdicts to waiting transactions", len(known))
    return len(known)


def _listing(ids: dict[str, Pending]) -> str:
    import json

    return json.dumps(
        [{"id": i, "request": it.request or "", "reply": it.reply} for i, it in ids.items()],
        ensure_ascii=False,
        indent=1,
    )


current: LiveJudge | None = None
"""The running worker, when JUDGE_LIVE is on (set by the app); scoring notices to it."""


def notice(results: Sequence[Any]) -> None:
    if current is not None:
        current.notice(results)
