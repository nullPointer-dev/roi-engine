"""A toy support bot, instrumented with the ROI SDK.

It answers from a small table of canned replies. Every conversation is one
transaction: each user turn is an event with its text and token counts, and the
last event carries the terminal status and the bot's final reply. Run the API,
then:

    uv run python examples/toy_chatbot.py --url http://localhost:8000

One conversation repeats its question, so the engine scores it as looped; one
crashes mid-way, so it ends with error signals.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "sdk"))

from roi_client import RoiClient, Transaction, http_transport

INDUSTRY = "chatbot"
REPLIES = {
    "track": "Your order left the warehouse today and arrives on Friday.",
    "refund": "Your refund was issued and reaches your account in 3 to 5 days.",
    "address": "You can change the address from the order page until it ships.",
}
CONVERSATIONS = [
    ("order_tracking", ["Where is my order?"]),
    (
        "refund_status",
        ["When do I get my refund?", "When do I get my refund??", "when do i get my refund"],
    ),
    ("account_change", ["How do I change my address?"]),
    ("order_tracking", ["crash please"]),
]


def tokens(text: str) -> int:
    return max(1, len(text.split()) * 4 // 3)


def reply(question: str) -> str:
    if "crash" in question:
        raise RuntimeError("the knowledge base timed out")
    for key, answer in REPLIES.items():
        if key in question.lower() or (key == "track" and "where" in question.lower()):
            return answer
    return REPLIES["refund"]


def converse(client: RoiClient, transaction_type: str, turns: list[str]) -> Transaction:
    with client.transaction(transaction_type, channel="web_chat") as txn:
        answer = ""
        for question in turns:
            answer = reply(question)
            txn.event(
                turns=[question],
                turn_tokens=[tokens(question)],
                tokens_in=tokens(question) + 400,
                tokens_out=tokens(answer),
                ai_turns=1,
            )
        txn.finish(status="completed", response_text=answer)
    return txn


def main(client: RoiClient) -> list[Transaction]:
    done = []
    for transaction_type, turns in CONVERSATIONS:
        try:
            done.append(converse(client, transaction_type, turns))
        except RuntimeError as exc:
            print(f"conversation failed: {exc}")
    return done


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://localhost:8000")
    args = parser.parse_args()
    client = RoiClient(industry=INDUSTRY, transport=http_transport(args.url), raise_errors=True)
    for txn in main(client):
        result = (txn.response or {}).get("results", [{}])[0]
        outcome, net = result.get("outcome"), result.get("net_value")
        print(f"{txn.id[:8]}  {txn.transaction_type:15} {outcome}  net {net}")
