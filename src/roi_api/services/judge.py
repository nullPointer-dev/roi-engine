"""The LLM judge for the classifier's uncertain band.

Two halves, so that only one place ever calls the network:

- **`CachedJudge`**, the engine's Judge, used by the API, the seed and every test. It
  answers only from the cache: the committed `models/judge_cache.jsonl` plus an
  optional run-time file. It never makes a call, with or without a key. Anything in
  the band it has no answer for goes to review.
- **`BatchAsker`**, used only by `scripts/judge_day.py`. It asks free models in
  batches, one journey (so one policy) per request, paced and within the day's
  free-tier allowance, and its answers become the cache.

The cache key is a hash of the prompt version, the policy, the request and the reply,
without the model: an answer is about the text, and each row records which model gave
it, with its share of the batch's tokens and the date.
"""

from __future__ import annotations

import hashlib
import json
import logging
import random
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from roi_api.services.llm import (
    Allowance,
    LLMError,
    Response,
    Transport,
    allowance,
    content_json,
    structured_chat_body,
    usage_of,
)
from roi_engine.compiled import CompiledConfig
from roi_engine.config.schema import JudgeConfig
from roi_engine.models import Outcome, Verdict

log = logging.getLogger("roi_api")

PROMPT_VERSION = "batch-1"
"""Part of every cache key: a change to the prompt or schema must not reuse old answers."""

SYSTEM = (
    "You review replies from an automated support agent. For each item, decide whether "
    "the reply correctly answers the person's request under the policy. A reply that "
    "answers a different question, only points the person somewhere else, or refuses "
    "without reason is wrong. Judge only what the reply says; do not assume facts beyond "
    "it. Ignore typos, filler and informal wording. Return exactly one verdict for every "
    "item id: label (success or wrong), confidence from 0 to 1, and a reason of at most "
    "15 words."
)
SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "verdicts": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "id": {"type": "string"},
                    "label": {"type": "string", "enum": ["success", "wrong"]},
                    "confidence": {"type": "number"},
                    "reason": {"type": "string"},
                },
                "required": ["id", "label", "confidence", "reason"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["verdicts"],
    "additionalProperties": False,
}


def policy_for(jc: JudgeConfig, journey: str | None) -> str:
    return jc.policies.get(journey or "", jc.policies.get("*", ""))


def cache_key(policy: str, request: str | None, reply: str) -> str:
    return hashlib.sha256(
        json.dumps([PROMPT_VERSION, policy, request or "", reply], ensure_ascii=False).encode()
    ).hexdigest()


@dataclass(slots=True, frozen=True)
class Answer:
    label: str
    confidence: float
    reason: str
    model: str
    """The model that answered (a fallback, or the one the free router picked)."""
    tokens_in: int
    tokens_out: int
    reasoning_tokens: int
    """This item's share of the batch's tokens (reasoning is part of tokens_out)."""
    batch: int
    """How many items shared the request."""
    date: str
    at: str | None = None
    """When the request was sent (ISO, UTC); older batch answers carry only `date`."""
    latency_s: float | None = None
    """How long the request took, in seconds."""
    prompt_version: str = PROMPT_VERSION
    live: bool = False
    """Bought by the API at run time (live judging or "Ask the judge now")."""


# ---------------------------------------------------------------------- the cache


def read_cache(path: Path) -> dict[str, Answer]:
    out: dict[str, Answer] = {}
    if not path.exists():
        return out
    for line in path.read_text().splitlines():
        if line.strip():
            row = json.loads(line)
            key = row.pop("key")
            out[key] = Answer(**row)
    return out


def write_cache(path: Path, answers: Mapping[str, Answer]) -> None:
    """One row per key, sorted by key, so the committed file diffs cleanly."""
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        json.dumps({"key": k, **asdict(answers[k])}, ensure_ascii=False, sort_keys=True)
        for k in sorted(answers)
    ]
    path.write_text("".join(line + "\n" for line in lines))


class CachedJudge:
    """The engine's Judge: answers from the cache only, and never calls a model. The
    cache is the committed batch answers, plus any verdicts the API bought at run time
    (`with_answers`, from the database)."""

    def __init__(self, caches: Sequence[Path]) -> None:
        self._answers: dict[str, Answer] = {}
        for path in caches:
            self._answers.update(read_cache(path))

    def with_answers(self, extra: Mapping[str, Answer]) -> CachedJudge:
        """This judge, also answering from `extra` (a batch answer, if both exist, wins:
        it was bought first)."""
        out = CachedJudge([])
        out._answers = {**extra, **self._answers}
        return out

    @property
    def cached(self) -> int:
        return len(self._answers)

    def answer(
        self, policy: str, request: str | None, reply: str, models: Sequence[str]
    ) -> Answer | None:
        """The cached answer, if a model in `models` (the config's list) gave it. An
        answer from any other model counts as not judged, and is asked again."""
        a = self._answers.get(cache_key(policy, request, reply))
        return a if a is not None and a.model in models else None

    def __call__(
        self, request: str | None, reply: str, ctx: Mapping[str, Any], cc: CompiledConfig
    ) -> Verdict | None:
        jc = cc.cfg.classification.ml.judge
        if jc is None:
            return None
        a = self.answer(policy_for(jc, ctx.get("journey")), request, reply, jc.models)
        if a is None:
            return None
        cost = (a.tokens_in * jc.price_in + a.tokens_out * jc.price_out) / 1_000_000
        return Verdict(
            outcome=Outcome.WRONG if a.label == "wrong" else Outcome.SUCCESS,
            confidence=max(0.0, min(1.0, a.confidence)),
            reason=a.reason.strip().rstrip("."),
            model=a.model,
            tokens_in=a.tokens_in,
            tokens_out=a.tokens_out,
            cost=cost,
            currency=jc.currency,
            at=a.at or a.date,
            latency_s=a.latency_s,
            live=a.live,
            prompt_version=a.prompt_version,
        )


def stored_answers(session: Any) -> dict[str, Answer]:
    """The verdicts the API bought at run time, from the database, by cache key."""
    from sqlalchemy import select

    from roi_api.db.tables import JudgeVerdictRow

    return {
        r.key: Answer(
            label=r.label,
            confidence=r.confidence,
            reason=r.reason,
            model=r.model,
            tokens_in=r.tokens_in,
            tokens_out=r.tokens_out,
            reasoning_tokens=r.reasoning_tokens,
            batch=r.batch,
            date=r.date,
            at=r.at,
            latency_s=r.latency_s,
            prompt_version=r.prompt_version,
            live=r.live,
        )
        for r in session.scalars(select(JudgeVerdictRow))
    }


def from_settings(models_dir: Path, runtime_cache: Path) -> CachedJudge:
    """The committed answers, plus any run-time file. No key is read."""
    return CachedJudge([models_dir / "judge_cache.jsonl", runtime_cache])


# ---------------------------------------------------------------------- asking, in batches


@dataclass(slots=True, frozen=True)
class Item:
    key: str
    request: str | None
    reply: str


@dataclass(slots=True)
class BatchAsker:
    """Asks free models for verdicts, one request at a time, within the day's allowance.

    - Before every request (a retry included) the free tier's count is read from
      GET /key, so fallbacks and failed attempts are counted as OpenRouter counts
      them. Asking stops when `daily_requests` are used today or only `reserve`
      remain.
    - Requests start at least `min_interval` seconds apart (20 by default). No threads.
    - A 429 re-reads the count: none left means the daily limit, which ends the run;
      otherwise it waits for Retry-After and tries again. A 402 (a negative balance)
      ends the run.
    - A batch whose answer is malformed (not JSON, an id missing, repeated or unknown,
      a bad label, or cut off) is asked once more; after that its items stay unjudged.
    """

    client: Transport
    daily_requests: int = 45
    reserve: int = 3
    min_interval: float = 20.0
    """Seconds between request starts. Spaced well beyond the 20-a-minute limit, so the
    first-choice model's own provider is less often busy and fallbacks are rarer."""
    max_tokens: int = 8192
    reasoning_effort: str | None = "low"
    sleep: Callable[[float], None] = time.sleep
    clock: Callable[[], float] = time.monotonic
    sent: int = 0
    stopped: str | None = None
    last: Allowance | None = None
    attempts: list[str] = field(default_factory=list)
    """One line per request sent: what came back."""
    started_at: datetime = field(default_factory=lambda: datetime.now(UTC))
    latency_s: float | None = None
    """The last answered request's: when it was sent and how long it took."""
    _start: Allowance | None = field(default=None, repr=False)
    _last_start: float | None = field(default=None, repr=False)

    def can_ask(self) -> bool:
        """Whether one more request fits today. The count is the more cautious of
        OpenRouter's (which may lag, or may not count every failure) and this run's own
        count of requests sent on top of where the day started."""
        if self.stopped:
            return False
        a = self.last = allowance(self.client)
        if self._start is None:
            self._start = a
        used, remaining = a.used, a.remaining
        if self._start.used is not None:
            used = max(used or 0, self._start.used + self.sent)
        if self._start.remaining is not None:
            remaining = min(
                remaining if remaining is not None else self._start.remaining,
                self._start.remaining - self.sent,
            )
        if remaining is not None and remaining <= self.reserve:
            self.stopped = f"only {remaining} free requests left today (reserve {self.reserve})"
        elif used is not None and used >= self.daily_requests:
            self.stopped = f"{used} free requests used today (cap {self.daily_requests})"
        return self.stopped is None

    def _send(self, body: dict[str, Any]) -> Response | None:
        """One request, paced; None when it failed (the reason is logged)."""
        for _ in range(3):  # at most two waits on a per-minute limit
            if not self.can_ask():
                return None
            if self._last_start is not None:
                wait = self._last_start + self.min_interval - self.clock()
                if wait > 0:
                    self.sleep(wait)
            self._last_start = self.clock()
            self.sent += 1
            self.started_at = datetime.now(UTC)
            try:
                resp = self.client.post("/chat/completions", body)
            except LLMError as err:
                self.attempts.append(f"HTTP {err.status}: {err.message[:120]}")
                if err.status == 402:
                    self.stopped = "402: the balance is negative, which blocks free models"
                    return None
                if err.status != 429:
                    log.warning("judge request failed: %s", err)
                    return None
                a = self.last = allowance(self.client)
                if a.remaining is not None and a.remaining <= 0:
                    self.stopped = "429: the daily free-model limit is reached"
                    return None
                retry = err.headers.get("Retry-After") or err.headers.get("retry-after")
                self.sleep(min(float(retry), 120.0) if retry else 60.0)
                continue
            _, finish = content_json(resp.body)
            self.latency_s = round((datetime.now(UTC) - self.started_at).total_seconds(), 2)
            self.attempts.append(f"200 from {resp.body.get('model')}, finish {finish}")
            return resp
        return None

    def ask(
        self, models: list[str], policy: str, items: Sequence[Item], *, seed: int = 0
    ) -> dict[str, Answer]:
        """Verdicts for one batch, by cache key; empty when the batch failed twice."""
        order = list(items)
        random.Random(seed).shuffle(order)  # noqa: S311  (a reproducible order, not a secret)
        ids = {f"i{n + 1}": item for n, item in enumerate(order)}
        listing = [
            {"id": i, "request": it.request or "", "reply": it.reply} for i, it in ids.items()
        ]
        body = structured_chat_body(
            models,
            [
                {"role": "system", "content": SYSTEM},
                {
                    "role": "user",
                    "content": f"Policy: {policy}\n\nItems:\n"
                    + json.dumps(listing, ensure_ascii=False, indent=1),
                },
            ],
            SCHEMA,
            # room for every item's reasoning and verdict: a cut-off batch costs a request
            max_tokens=max(self.max_tokens, 600 * len(order)),
            reasoning_effort=self.reasoning_effort,
        )
        for _ in range(2):  # the first try, and one retry of a malformed batch
            resp = self._send(body)
            if resp is None:
                if self.stopped:
                    return {}
                continue
            verdicts = parse_verdicts(resp.body, set(ids))
            if verdicts is None:
                log.warning("judge batch malformed; asking once more")
                continue
            u = usage_of(resp.body)
            n = len(ids)
            model = str(resp.body.get("model") or models[0])
            today = self.started_at.date().isoformat()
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
                    date=today,
                    at=self.started_at.isoformat(timespec="seconds"),
                    latency_s=self.latency_s,
                )
                for i, v in verdicts.items()
            }
        return {}


def parse_verdicts(body: dict[str, Any], ids: set[str]) -> dict[str, dict[str, Any]] | None:
    """Every id exactly once with a valid label, or None (the batch is malformed)."""
    parsed, finish = content_json(body)
    if finish == "length" or not isinstance(parsed, dict):
        return None
    rows = parsed.get("verdicts")
    if not isinstance(rows, list):
        return None
    out: dict[str, dict[str, Any]] = {}
    for row in rows:
        if not isinstance(row, dict):
            return None
        i, label, conf = row.get("id"), row.get("label"), row.get("confidence")
        if i not in ids or i in out or label not in ("success", "wrong"):
            return None
        if not isinstance(conf, int | float) or isinstance(conf, bool):
            return None
        reason = " ".join(str(row.get("reason") or "").split()[:15])
        out[i] = {"label": label, "confidence": max(0.0, min(1.0, float(conf))), "reason": reason}
    return out if set(out) == ids else None
