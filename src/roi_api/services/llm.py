"""A small OpenAI-compatible HTTP client, shared by the LLM judge and the weekly summary.

The base URL comes from `LLM_BASE_URL` (OpenRouter by default), so another provider
with the same API is a setting, not code. The standard library does the HTTP, so the
image needs no extra package.

The key is sent only in the Authorization header. It never appears in a URL, a log
line, an exception or a return value: errors carry the status code and the provider's
own message, nothing from the request.
"""

from __future__ import annotations

import http.client
import json
import os
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Any, Protocol

DEFAULT_BASE_URL = "https://openrouter.ai/api/v1"


class LLMError(Exception):
    """A failed call: the status (0 when there was no answer) and the provider's message."""

    def __init__(self, status: int, message: str, headers: dict[str, str] | None = None):
        super().__init__(f"HTTP {status}: {message}" if status else message)
        self.status = status
        self.message = message
        self.headers = headers or {}


@dataclass(slots=True)
class Response:
    status: int
    body: dict[str, Any]
    headers: dict[str, str] = field(default_factory=dict)


def _message(raw: bytes) -> str:
    try:
        err = json.loads(raw).get("error", {})
        return str(err.get("message", "")) or raw[:200].decode(errors="replace")
    except (ValueError, AttributeError):
        return raw[:200].decode(errors="replace")


class Transport(Protocol):
    """What callers need from a client: the real one, or a fake in tests."""

    def get(self, path: str) -> Response: ...
    def post(self, path: str, body: dict[str, Any]) -> Response: ...


@dataclass(slots=True)
class LLMClient:
    api_key: str | None
    base_url: str = DEFAULT_BASE_URL
    timeout: float = 60.0

    def __repr__(self) -> str:  # never show the key, even in a debugger or a traceback
        return f"LLMClient(base_url={self.base_url!r}, key={'set' if self.api_key else 'none'})"

    def _request(self, method: str, path: str, body: dict[str, Any] | None) -> Response:
        if not self.api_key:
            raise LLMError(0, "no API key")
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        data = json.dumps(body).encode() if body is not None else None
        url = self.base_url.rstrip("/") + path
        if not url.startswith(("https://", "http://")):
            raise LLMError(0, "LLM_BASE_URL must be an http(s) URL")
        req = urllib.request.Request(url, data=data, headers=headers, method=method)  # noqa: S310 (scheme checked above)
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:  # noqa: S310
                raw = resp.read()
                return Response(resp.status, json.loads(raw) if raw else {}, dict(resp.headers))
        except urllib.error.HTTPError as exc:
            raise LLMError(exc.code, _message(exc.read()), dict(exc.headers or {})) from None
        except (urllib.error.URLError, TimeoutError) as exc:
            reason = getattr(exc, "reason", exc)
            raise LLMError(0, f"no answer from {self.base_url}: {reason}") from None
        except (OSError, http.client.HTTPException) as exc:
            # the connection broke while the answer was read (reset, cut short): the
            # same as no answer, never an unhandled error in the caller
            raise LLMError(0, f"the answer from {self.base_url} broke off: {exc!r}") from None
        except ValueError:
            raise LLMError(0, "the answer was not JSON") from None

    def get(self, path: str) -> Response:
        return self._request("GET", path, None)

    def post(self, path: str, body: dict[str, Any]) -> Response:
        return self._request("POST", path, body)


def from_env() -> LLMClient:
    return LLMClient(
        api_key=os.environ.get("OPENROUTER_API_KEY") or None,
        base_url=os.environ.get("LLM_BASE_URL") or DEFAULT_BASE_URL,
    )


def is_free(model_id: str) -> bool:
    """Only free models are ever called: an ID ending in `:free`, or the free router."""
    return model_id.endswith(":free") or model_id == "openrouter/free"


class PaidModelError(LLMError):
    """A request named a model that is not free: refused before anything is sent."""


def structured_chat_body(
    models: list[str],
    messages: list[dict[str, str]],
    schema: dict[str, Any],
    *,
    max_tokens: int,
    reasoning_effort: str | None = "low",
) -> dict[str, Any]:
    """A Chat Completions request for a strict JSON answer, free models only.

    `models` is sent as OpenRouter's fallback list, in order. `provider.require_parameters`
    keeps it to providers that honour the schema. Reasoning runs at low effort: the free
    tier limits requests, not tokens, so a little reasoning costs nothing, and
    `max_tokens` leaves it room so it never cuts the JSON short."""
    paid = [m for m in models if not is_free(m)]
    if paid or not models:
        raise PaidModelError(0, f"refusing a model that is not free: {', '.join(paid) or 'none'}")
    body: dict[str, Any] = {
        "models": list(models),
        "messages": messages,
        "temperature": 0,
        "max_tokens": max_tokens,
        "provider": {"require_parameters": True},
        "response_format": {
            "type": "json_schema",
            "json_schema": {"name": "answer", "strict": True, "schema": schema},
        },
    }
    if reasoning_effort:
        body["reasoning"] = {"effort": reasoning_effort}
    return body


def content_json(body: dict[str, Any]) -> tuple[Any, str | None]:
    """(the parsed JSON answer or None, the finish reason). Tolerates a fenced answer."""
    choice = (body.get("choices") or [{}])[0]
    text = str((choice.get("message") or {}).get("content") or "").strip()
    if text.startswith("```"):
        text = text.strip("`")
        text = text[text.find("{") :] if "{" in text else text
    try:
        return json.loads(text), choice.get("finish_reason")
    except ValueError:
        return None, choice.get("finish_reason")


@dataclass(slots=True, frozen=True)
class Usage:
    prompt: int
    completion: int
    reasoning: int


def usage_of(body: dict[str, Any]) -> Usage:
    u = body.get("usage") or {}
    details = u.get("completion_tokens_details") or {}
    return Usage(
        int(u.get("prompt_tokens") or 0),
        int(u.get("completion_tokens") or 0),
        int(details.get("reasoning_tokens") or 0),
    )


@dataclass(slots=True, frozen=True)
class Allowance:
    """The free tier's daily request count, read from GET /key."""

    limit: int | None
    used: int | None
    remaining: int | None


def allowance(client: Transport) -> Allowance:
    daily = (client.get("/key").body.get("data") or {}).get("free_model_daily_requests") or {}
    return Allowance(daily.get("limit"), daily.get("used"), daily.get("remaining"))
