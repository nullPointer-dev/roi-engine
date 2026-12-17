from __future__ import annotations

import sys

import pytest

from roi_engine import Outcome, score
from roi_engine.loops import difflib_similarity, sequence_loops, text_loops
from roi_engine.loops.embedding import EmbeddingSimilarity, load_similarity
from roi_engine.pipeline import score_batch
from tests.conftest import BASIC, T0, config_from_yaml, event


def test_sequence_loop_counts_repeated_steps():
    s = sequence_loops(["intake", "review", "intake", "review", "approve"])
    assert s.step_repeats == 2
    assert s.loop_score == pytest.approx(2 / 5)
    assert s.loop_start == 2
    clean = sequence_loops(["a", "b", "c"])
    assert (clean.step_repeats, clean.loop_score, clean.loop_start) == (0, 0.0, None)
    assert sequence_loops([]).loop_score == 0.0
    assert sequence_loops([{"q": 1}, {"q": 1}]).step_repeats == 1


def test_text_loop_finds_repeated_questions():
    s = text_loops(
        ["Where is my parcel?", "hello there", "where is my parcel", "WHERE is my parcel!!"], 0.85
    )
    assert s.loop_score == 1.0
    assert s.step_repeats == 2
    assert s.loop_start == 2
    calm = text_loops(["Where is my parcel?", "Can I change the address?", "Thanks, bye"], 0.85)
    assert calm.loop_score < 0.85 and calm.step_repeats == 0 and calm.loop_start is None
    assert text_loops(["only one"], 0.85).loop_score == 0.0
    assert text_loops(["a", "", None, "a"], 0.85).loop_start == 3  # index in the original turns
    assert difflib_similarity("abc", "abd") == pytest.approx(2 / 3)


def test_text_loop_accepts_a_pluggable_similarity():
    s = text_loops(["x", "y"], 0.5, similarity=lambda a, b: 0.9)
    assert s.loop_score == 0.9 and s.loop_start == 1


LOOPS = BASIC.replace(
    "    - {id: ok,",
    "    - {id: loop, outcome: looped, when: {field: loop_score, op: gte, value: 0.3}}\n    - {id: ok,",
).replace(
    "  - {outcome: no_answer, value: -1}",
    "  - {outcome: no_answer, value: -1}\n  - {outcome: looped, value: -9}",
)


def test_sequence_method_in_the_pipeline():
    cfg = config_from_yaml(
        LOOPS.replace(
            "merge: {status: last}",
            "merge: {status: last}\n  loop_detection: {method: sequence, source: queue}",
        )
    )
    events = [
        event("t", minutes=0, queue="intake", calls=1),
        event("t", minutes=1, queue="review", calls=1),
        event("t", minutes=2, queue=["intake", "review"], calls=1),
        event("t", minutes=3, calls=1, status="done"),
    ]
    r = score(events, cfg, now=T0)[0]
    assert r.signals["step_repeats"] == 2
    assert r.signals["loop_start"] == 2
    assert r.outcome is Outcome.LOOPED
    assert r.outcome_value == -9
    # waste without per-turn tokens: share of steps from the first repeat on
    assert r.waste == pytest.approx(r.cost_to_serve * 2 / 4)


def test_embedding_method_falls_back_to_difflib_and_prices_waste():
    cfg = config_from_yaml(
        LOOPS.replace(
            "merge: {status: last}",
            "merge: {status: last}\n  loop_detection: {method: embedding, source: turns}\n  turn_tokens: turn_tokens",
        )
    )
    events = [
        event("t", minutes=0, turns=["cancel my plan"], turn_tokens=[100], calls=1),
        event("t", minutes=1, turns=["how do I cancel my plan"], turn_tokens=[100], calls=1),
        event("t", minutes=2, turns=["cancel my plan"], turn_tokens=[200], calls=2, status="done"),
    ]
    r = score(events, cfg, now=T0)[0]
    assert r.outcome is Outcome.LOOPED
    assert r.signals["loop_start"] == 2
    assert r.waste == pytest.approx(r.cost_to_serve * 200 / 400)


# ---------------------------------------------------------------- embeddings

TOPICS = {"refund": (1.0, 0.0, 0.0), "money": (1.0, 0.0, 0.0), "order": (0.0, 1.0, 0.0)}


class FakeEncoder:
    """Stands in for MiniLM: texts about the same topic get the same direction."""

    def __init__(self) -> None:
        self.calls: list[list[str]] = []

    def __call__(self, texts: list[str]):
        self.calls.append(list(texts))
        out = []
        for t in texts:
            v = [0.0, 0.0, 0.1]
            for word, d in TOPICS.items():
                if word in t:
                    v = [a + b for a, b in zip(v, d, strict=True)]
            out.append(v)
        return out


def test_embedding_similarity_reads_paraphrases_as_the_same_question():
    sim = EmbeddingSimilarity(FakeEncoder())
    a, b = "where is my refund", "has the money for my refund been sent"
    assert sim(a, b) > 0.95 > difflib_similarity(a, b)  # difflib misses the paraphrase
    assert sim(a, "track my order") < 0.2
    assert sim(a, a) == 1.0


def test_embedding_vectors_are_cached_by_text_and_encoded_in_batches():
    enc = FakeEncoder()
    sim = EmbeddingSimilarity(enc, batch_size=2)
    sim.prepare(["refund a", "refund b", "order c", "refund a"])
    assert [len(c) for c in enc.calls] == [2, 1] and sim.cached == 3
    sim("refund a", "order c")  # both cached: no new encoding
    assert len(enc.calls) == 2


def test_score_batch_primes_every_turn_before_comparing():
    cfg = config_from_yaml(
        LOOPS.replace(
            "merge: {status: last}",
            "merge: {status: last}\n  loop_detection: {method: embedding, source: turns}\n  turn_tokens: turn_tokens",
        )
    )
    enc = FakeEncoder()
    events = [
        event("t", minutes=0, turns=["Where is my REFUND?"], turn_tokens=[100], calls=1),
        event(
            "t",
            minutes=1,
            turns=["has the money for my refund been sent"],
            turn_tokens=[100],
            calls=1,
        ),
        event("t", minutes=2, turns=["ok"], turn_tokens=[100], calls=1, status="done"),
    ]
    (r,) = score_batch(
        events, {cfg.name: [cfg]}, now=T0, similarity=EmbeddingSimilarity(enc)
    ).results
    assert enc.calls[0] == sorted(
        ["where is my refund", "has the money for my refund been sent", "ok"]
    )
    assert len(enc.calls) == 1  # one batch, nothing encoded one at a time
    assert r.outcome is Outcome.LOOPED and r.signals["loop_score"] > 0.95


def test_embeddings_fall_back_to_difflib(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("EMBEDDINGS", "off")
    assert load_similarity() is difflib_similarity
    monkeypatch.setenv("EMBEDDINGS", "on")
    monkeypatch.setitem(sys.modules, "fastembed", None)  # the ml extra is missing
    assert load_similarity() is difflib_similarity


def test_onnx_encoder_returns_one_vector_per_text(monkeypatch: pytest.MonkeyPatch):
    """The fastembed encoder, with a stand-in model so the test needs no download."""
    import types

    import numpy as np

    from roi_engine.loops.embedding import onnx_encoder

    seen: dict[str, object] = {}

    class FakeModel:
        def __init__(self, model_name: str, cache_dir: str | None = None) -> None:
            seen["model"], seen["cache"] = model_name, cache_dir

        def embed(self, texts: list[str], batch_size: int = 0):
            return (np.array([float(len(t)), 1.0]) for t in texts)

    monkeypatch.setitem(sys.modules, "fastembed", types.SimpleNamespace(TextEmbedding=FakeModel))
    monkeypatch.setenv("FASTEMBED_CACHE_PATH", "/somewhere")
    vectors = onnx_encoder("some/model")(["ab", "abcd"])
    assert vectors.shape == (2, 2) and vectors[1][0] == 4.0
    assert seen == {"model": "some/model", "cache": "/somewhere"}

    sim = EmbeddingSimilarity(onnx_encoder("some/model"))
    assert sim("ab", "abcd") == pytest.approx((8 + 1) / ((5**0.5) * (17**0.5)))


def test_onnx_embeddings_match_pytorch():
    """scripts/check_embedding_parity.py compared fastembed (ONNX) with
    sentence-transformers (PyTorch) on demo text; its committed report must show
    the two agree (cosine above 0.99 for every text)."""
    import json
    from pathlib import Path

    from roi_engine.loops.embedding import MODEL

    report = json.loads(
        (Path(__file__).resolve().parents[2] / "models" / "embedding_parity.json").read_text()
    )
    assert report["model"] == MODEL
    assert report["texts_compared"] >= 500
    assert report["cosine_onnx_vs_pytorch"]["min"] > 0.99
    assert report["cosine_onnx_vs_pytorch"]["below_0_99"] == 0
    assert report["pair_similarity_abs_gap"]["max"] < 0.01
