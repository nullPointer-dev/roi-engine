"""The LLM judge for the classifier's uncertain band, through OpenRouter.

- Model, prices and the policy text by journey come from the config
  (`classification.ml.judge`); temperature 0; structured output
  `{label, confidence, reason}` through a strict JSON schema.
- Answers are cached by a hash of (model, policy, request, reply). The committed
  cache (`models/judge_cache.jsonl`) holds the answers for the simulator's texts, so
  the image builds and seeds with no API key; new answers append to a writable cache.
- No `OPENROUTER_API_KEY`: the judge answers only from the cache, and anything else
  in the band goes to review. A daily spend cap (`JUDGE_DAILY_CAP_USD`) stops calls
  for the rest of the day once reached.
- `prepare` asks for a whole batch's band at once, on a few threads, before scoring.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import threading
import urllib.error
import urllib.request
from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

from roi_engine.compiled import CompiledConfig
from roi_engine.config.schema import JudgeConfig
from roi_engine.models import Outcome, Verdict

log = logging.getLogger("roi_api")

URL = "https://openrouter.ai/api/v1/chat/completions"
SYSTEM = (
    "You review one reply from an automated agent. Decide whether the reply correctly "
    "answers the person's request under the policy. A reply that answers a different "
    "question, gives a generic pointer, or refuses without reason is wrong. Judge only "
    "what the reply says; do not assume facts beyond it. Answer with JSON: label "
    "(success or wrong), confidence (0 to 1) and reason (one sentence of at most 25 words)."
)
SCHEMA = {
    "type": "object",
    "properties": {
        "label": {"type": "string", "enum": ["success", "wrong"]},
        "confidence": {"type": "number"},
        "reason": {"type": "string"},
    },
    "required": ["label", "confidence", "reason"],
    "additionalProperties": False,
}


def policy_for(jc: JudgeConfig, journey: str | None) -> str:
    return jc.policies.get(journey or "", jc.policies.get("*", ""))


def cache_key(model: str, policy: str, request: str | None, reply: str) -> str:
    return hashlib.sha256(
        json.dumps([model, policy, request or "", reply], ensure_ascii=False).encode()
    ).hexdigest()


def messages(policy: str, request: str | None, reply: str) -> list[dict[str, str]]:
    return [
        {"role": "system", "content": SYSTEM},
        {
            "role": "user",
            "content": (
                f"Policy: {policy}\n\nRequest: {request or '(not recorded)'}\n\nReply: {reply}"
            ),
        },
    ]


@dataclass(slots=True, frozen=True)
class Answer:
    label: str
    confidence: float
    reason: str
    tokens_in: int
    tokens_out: int


class OpenRouterJudge:
    def __init__(
        self,
        api_key: str | None,
        caches: Sequence[Path],
        writable: Path | None,
        daily_cap_usd: float,
        *,
        workers: int = 8,
        timeout: float = 30.0,
    ) -> None:
        self.api_key = api_key
        self.writable = writable
        self.daily_cap_usd = daily_cap_usd
        self.workers = workers
        self.timeout = timeout
        self._answers: dict[str, Answer] = {}
        self._lock = threading.Lock()
        self._spent: dict[date, float] = {}
        self.calls = 0
        for path in caches:
            self._load(path)

    # ------------------------------------------------------------------ cache

    def _load(self, path: Path) -> None:
        if not path.exists():
            return
        for line in path.read_text().splitlines():
            if line.strip():
                row = json.loads(line)
                self._answers[row["key"]] = Answer(
                    row["label"],
                    row["confidence"],
                    row["reason"],
                    row["tokens_in"],
                    row["tokens_out"],
                )

    def _store(self, key: str, model: str, a: Answer) -> None:
        with self._lock:
            self._answers[key] = a
            if self.writable is None:
                return
            try:
                self.writable.parent.mkdir(parents=True, exist_ok=True)
                row = {"key": key, "model": model, **asdict(a)}
                with self.writable.open("a") as f:
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")
            except OSError as exc:  # a read-only image: keep it in memory
                log.warning("judge cache not written (%s)", exc)

    @property
    def cached(self) -> int:
        return len(self._answers)

    # ------------------------------------------------------------------ the engine's Judge

    def __call__(
        self, request: str | None, reply: str, ctx: Mapping[str, Any], cc: CompiledConfig
    ) -> Verdict | None:
        jc = cc.cfg.classification.ml.judge
        if jc is None:
            return None
        policy = policy_for(jc, ctx.get("journey"))
        key = cache_key(jc.models[0], policy, request, reply)
        answer = self._answers.get(key) or self._ask(jc, policy, request, reply, key)
        if answer is None:
            return None
        cost = (answer.tokens_in * jc.price_in + answer.tokens_out * jc.price_out) / 1_000_000
        return Verdict(
            outcome=Outcome.WRONG if answer.label == "wrong" else Outcome.SUCCESS,
            confidence=max(0.0, min(1.0, answer.confidence)),
            reason=answer.reason.strip().rstrip("."),
            model=jc.models[0],
            tokens_in=answer.tokens_in,
            tokens_out=answer.tokens_out,
            cost=cost,
            currency=jc.currency,
        )

    def prepare(
        self, items: Sequence[tuple[str | None, str, Mapping[str, Any], CompiledConfig]]
    ) -> None:
        """Ask for every uncached item at once, on a few threads."""
        todo = []
        seen = set()
        for request, reply, ctx, cc in items:
            jc = cc.cfg.classification.ml.judge
            if jc is None:
                continue
            policy = policy_for(jc, ctx.get("journey"))
            key = cache_key(jc.models[0], policy, request, reply)
            if key not in self._answers and key not in seen:
                seen.add(key)
                todo.append((jc, policy, request, reply, key))
        if not todo or not self.api_key:
            return
        with ThreadPoolExecutor(self.workers) as pool:
            list(pool.map(lambda t: self._ask(*t), todo))

    # ------------------------------------------------------------------ the call

    def spent_today(self) -> float:
        return self._spent.get(datetime.now(UTC).date(), 0.0)

    def _ask(
        self, jc: JudgeConfig, policy: str, request: str | None, reply: str, key: str
    ) -> Answer | None:
        if not self.api_key:
            return None
        if jc.currency == "USD" and self.spent_today() >= self.daily_cap_usd:
            return None
        body = {
            "model": jc.models[0],
            "messages": messages(policy, request, reply),
            "temperature": 0,
            "max_tokens": 400,
            "response_format": {
                "type": "json_schema",
                "json_schema": {"name": "verdict", "strict": True, "schema": SCHEMA},
            },
        }
        req = urllib.request.Request(
            URL,
            data=json.dumps(body).encode(),
            headers={"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"},
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:  # noqa: S310  (fixed https URL)
                data = json.loads(resp.read())
            content = data["choices"][0]["message"]["content"]
            parsed = json.loads(content)
            usage = data.get("usage") or {}
            answer = Answer(
                label=str(parsed["label"]),
                confidence=float(parsed["confidence"]),
                reason=str(parsed["reason"]),
                tokens_in=int(usage.get("prompt_tokens", 0)),
                tokens_out=int(usage.get("completion_tokens", 0)),
            )
        except (urllib.error.URLError, TimeoutError, KeyError, ValueError, TypeError) as exc:
            log.warning("judge call failed (%s); the transaction goes to review", exc)
            return None
        if answer.label not in ("success", "wrong"):
            return None
        cost = (answer.tokens_in * jc.price_in + answer.tokens_out * jc.price_out) / 1_000_000
        with self._lock:
            today = datetime.now(UTC).date()
            self._spent[today] = self._spent.get(today, 0.0) + (
                cost if jc.currency == "USD" else 0.0
            )
            self.calls += 1
        self._store(key, jc.models[0], answer)
        return answer


def from_env(models_dir: Path, runtime_cache: Path) -> OpenRouterJudge:
    """The committed answers plus the run-time cache; calls only with OPENROUTER_API_KEY."""
    return OpenRouterJudge(
        api_key=os.environ.get("OPENROUTER_API_KEY") or None,
        caches=[models_dir / "judge_cache.jsonl", runtime_cache],
        writable=runtime_cache,
        daily_cap_usd=float(os.environ.get("JUDGE_DAILY_CAP_USD", "1.0")),
    )
