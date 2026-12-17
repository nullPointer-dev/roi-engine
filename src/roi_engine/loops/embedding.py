"""Embedding similarity for text loop detection (`loop_detection.method: embedding`).

Cosine similarity of sentence embeddings from all-MiniLM-L6-v2, so "is it done
yet" and "has that gone through now" read as the same question, which difflib's
character matching misses. The model runs on ONNX Runtime through fastembed, not
PyTorch: the same weights exported to ONNX, a tenth of the install, and
`scripts/check_embedding_parity.py` shows the vectors match the PyTorch ones
(cosine above 0.99 on demo text). Vectors are cached by a hash of the (normalised) text,
because demo and real conversations repeat a lot, and `prepare` encodes a whole
batch at once before scoring. If the model cannot load (no network on first use, no
`ml` extra, or EMBEDDINGS=off), `load_similarity` falls back to difflib.

The engine's own default stays difflib, so scoring is deterministic and cheap in
tests; the API and the seed opt in.
"""

from __future__ import annotations

import hashlib
import logging
import os
from collections.abc import Callable, Iterable, Sequence
from typing import Any

from roi_engine.loops.text import Similarity, difflib_similarity

log = logging.getLogger("roi_engine")

MODEL = "sentence-transformers/all-MiniLM-L6-v2"
Encoder = Callable[[list[str]], Any]
"""Texts in, one vector per text out (any array-like of shape (n, d))."""


def text_key(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


class EmbeddingSimilarity:
    """Cosine similarity in 0..1 of two texts' embeddings, cached by text hash."""

    def __init__(self, encode: Encoder, batch_size: int = 256) -> None:
        self._encode = encode
        self._batch = batch_size
        self._vectors: dict[str, Any] = {}
        self.name = "embedding"

    @property
    def cached(self) -> int:
        return len(self._vectors)

    def prepare(self, texts: Iterable[str]) -> None:
        """Encode every text not cached yet, in batches."""
        import numpy as np

        missing = sorted({t for t in texts if t and text_key(t) not in self._vectors})
        for i in range(0, len(missing), self._batch):
            chunk = missing[i : i + self._batch]
            vectors = np.asarray(self._encode(chunk), dtype=np.float32)
            norms = np.linalg.norm(vectors, axis=1, keepdims=True)
            vectors = vectors / np.where(norms == 0, 1.0, norms)
            for text, vector in zip(chunk, vectors, strict=True):
                self._vectors[text_key(text)] = vector

    def vectors(self, texts: list[str]) -> Any:
        """Unit vectors for texts, through the cache (an empty text gives zeros). The
        classifier reads requests and replies through this, sharing the loop cache."""
        import numpy as np

        self.prepare(texts)
        width = next(iter(self._vectors.values())).shape[0] if self._vectors else 0
        zero = np.zeros(width, dtype=np.float32)
        return np.stack([self._vectors[text_key(t)] if t else zero for t in texts])

    def __call__(self, a: str, b: str) -> float:
        if a == b:
            return 1.0
        self.prepare([a, b])
        cos = float(self._vectors[text_key(a)] @ self._vectors[text_key(b)])
        return max(0.0, min(1.0, cos))


def load_similarity(model: str | None = None) -> Similarity:
    """MiniLM embeddings when they can load, else difflib. EMBEDDINGS=off forces difflib."""
    if os.environ.get("EMBEDDINGS", "on").strip().lower() in ("off", "0", "false", "no"):
        return difflib_similarity
    try:
        encode = onnx_encoder(model or MODEL)
    except Exception as exc:  # no ml extra, no network for the first download, a bad model
        log.warning("embeddings unavailable (%s); loop detection uses difflib", exc)
        return difflib_similarity
    return EmbeddingSimilarity(encode)


def onnx_encoder(model: str = MODEL) -> Encoder:
    """MiniLM on ONNX Runtime (fastembed): mean-pooled, normalised vectors, as
    sentence-transformers gives. FASTEMBED_CACHE_PATH says where the model lives."""
    import numpy as np
    from fastembed import TextEmbedding

    fe = TextEmbedding(model_name=model, cache_dir=os.environ.get("FASTEMBED_CACHE_PATH"))

    def encode(texts: list[str]) -> Any:
        return np.stack(list(fe.embed(texts, batch_size=128)))

    return encode


def similarity_name(similarity: Similarity) -> str:
    return getattr(similarity, "name", "difflib")


def prepare(similarity: Similarity, texts: Sequence[str]) -> None:
    """Prime a similarity's cache when it has one (difflib needs none)."""
    hook = getattr(similarity, "prepare", None)
    if hook is not None and texts:
        hook(texts)
