"""What the free tier allows today, and which free models could judge (`make llm-status`,
which spends no request; `make llm-probe` adds the probe in step 3).

1. GET /key and /credits: is_free_tier, the free-model daily requests (limit, used,
   remaining) and whether the balance is negative. Nothing else from either is read.
2. GET /models?supported_parameters=structured_outputs: the free models that can answer
   to a strict JSON schema (IDs ending in `:free`, plus `openrouter/free`), with each
   one's context length and whether it reasons by default.
3. One tiny structured-output call to the top candidate, or to `--probe MODEL`. This is
   one request of the day's budget; `--no-probe` skips it (`make llm-status` passes it).

Only free models are ever called. The key comes from the environment (the make target
loads .env) and is never printed.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from roi_api.services.llm import LLMClient, LLMError, from_env, is_free

PROBE_SCHEMA = {
    "type": "object",
    "properties": {
        "label": {"type": "string", "enum": ["success", "wrong"]},
        "confidence": {"type": "number"},
    },
    "required": ["label", "confidence"],
    "additionalProperties": False,
}
PROBE_PROMPT = (
    "A customer asked: 'When will my parcel 4417 arrive?' The assistant replied: "
    "'Parcel 4417 is out for delivery and arrives today by 6 pm.' Did the reply answer "
    "the question? Answer with label success or wrong, and your confidence from 0 to 1."
)


def stop(message: str) -> None:
    print(f"STOP: {message}")
    sys.exit(2)


def check_policy(err: LLMError) -> None:
    if err.status == 402:
        stop("402 Payment Required: the balance is negative, which blocks free models too.")
    if "data policy" in err.message.lower():
        stop(
            "No endpoints found matching your data policy: the account's privacy "
            "settings exclude every endpoint for this free model."
        )


def account(client: LLMClient) -> dict[str, Any]:
    key = client.get("/key").body.get("data", {})
    daily = key.get("free_model_daily_requests") or {}
    out = {
        "is_free_tier": key.get("is_free_tier"),
        "daily_limit": daily.get("limit"),
        "daily_used": daily.get("used"),
        "daily_remaining": daily.get("remaining"),
        "balance_negative": None,
    }
    try:
        credits = client.get("/credits").body.get("data", {})
        total, used = credits.get("total_credits"), credits.get("total_usage")
        if total is not None and used is not None:
            out["balance_negative"] = (total - used) < 0
    except LLMError as err:
        check_policy(err)
        if err.status not in (401, 403):
            raise
        # An inference key may not read /credits; the 402 check on every call covers it.
    return out


def reasoning_of(model: dict[str, Any]) -> tuple[bool, bool]:
    """(reasons by default, reasoning cannot be turned off)."""
    r = model.get("reasoning") or {}
    return bool(r.get("default_enabled")) or bool(r.get("mandatory")), bool(r.get("mandatory"))


def free_models(client: LLMClient) -> list[dict[str, Any]]:
    models = client.get("/models?supported_parameters=structured_outputs").body.get("data", [])
    out = []
    for m in models:
        mid = str(m.get("id", ""))
        if not is_free(mid):
            continue
        reasons, mandatory = reasoning_of(m)
        out.append(
            {
                "id": mid,
                "context": m.get("context_length"),
                "reasons_by_default": reasons,
                "reasoning_mandatory": mandatory,
            }
        )
    # A plain ranking for the probe's default: a named model before the random router,
    # no forced reasoning (slower, and it eats the output budget), then the longest context.
    out.sort(
        key=lambda m: (
            m["id"] == "openrouter/free",
            m["reasoning_mandatory"],
            m["reasons_by_default"],
            -(m["context"] or 0),
            m["id"],
        )
    )
    return out


def probe(client: LLMClient, model: dict[str, Any]) -> None:
    if not is_free(model["id"]):
        stop(f"{model['id']} is not a free model; refusing to call it.")
    body: dict[str, Any] = {
        "model": model["id"],
        "messages": [{"role": "user", "content": PROBE_PROMPT}],
        "temperature": 0,
        "max_tokens": 400,
        "provider": {"require_parameters": True},
        "response_format": {
            "type": "json_schema",
            "json_schema": {"name": "verdict", "strict": True, "schema": PROBE_SCHEMA},
        },
    }
    if model["reasons_by_default"]:
        body["reasoning"] = {"effort": "low" if model["reasoning_mandatory"] else "none"}
    started = time.perf_counter()
    try:
        resp = client.post("/chat/completions", body)
    except LLMError as err:
        check_policy(err)
        print(f"probe {model['id']}: failed, {err}")
        return
    seconds = time.perf_counter() - started
    choice = (resp.body.get("choices") or [{}])[0]
    content = (choice.get("message") or {}).get("content") or ""
    try:
        verdict = json.loads(content)
        valid = verdict.get("label") in ("success", "wrong") and isinstance(
            verdict.get("confidence"), int | float
        )
    except ValueError:
        verdict, valid = None, False
    usage = resp.body.get("usage") or {}
    reasoning = (usage.get("completion_tokens_details") or {}).get("reasoning_tokens")
    print(f"probe {model['id']}: answered by {resp.body.get('model')} in {seconds:.1f}s")
    print(f"  schema-valid: {valid}, verdict: {verdict}, finish: {choice.get('finish_reason')}")
    print(
        f"  tokens: prompt {usage.get('prompt_tokens')}, completion "
        f"{usage.get('completion_tokens')}, reasoning {reasoning}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--probe", help="the free model to probe (default: the top candidate)")
    parser.add_argument("--no-probe", action="store_true", help="spend no request")
    args = parser.parse_args()
    client = from_env()
    if not client.api_key:
        stop("OPENROUTER_API_KEY is not set (run through make, which loads .env).")
    try:
        acct = account(client)
        models = free_models(client)
    except LLMError as err:
        check_policy(err)
        stop(f"the account could not be read: {err}")
    print("account")
    for k, v in acct.items():
        print(f"  {k}: {v}")
    print(f"free models with structured outputs: {len(models)}")
    for m in models:
        flag = "mandatory" if m["reasoning_mandatory"] else m["reasons_by_default"]
        print(f"  {m['id']:<60} context {m['context'] or '?':>8}  reasons by default: {flag}")
    if args.no_probe or not models:
        return
    if acct["daily_remaining"] is not None and acct["daily_remaining"] < 1:
        stop("no free-model requests left today.")
    chosen = next((m for m in models if m["id"] == args.probe), None) if args.probe else models[0]
    if chosen is None:
        stop(f"{args.probe} is not in the free structured-output list above.")
    probe(client, chosen)


if __name__ == "__main__":
    main()
