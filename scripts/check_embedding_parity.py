"""Check that MiniLM on ONNX Runtime (fastembed) gives the same embeddings as PyTorch.

The engine embeds text with fastembed. This one-off check encodes a sample of demo
text, generated from every config's simulation block, with both fastembed and
sentence-transformers on PyTorch, and reports the cosine between the two vectors of
each text. It also compares what loop detection actually uses: the similarity of
pairs of texts. The report goes to models/embedding_parity.json.

PyTorch is not installed by default (it is what the ONNX move takes out of the
image). Run it with the parity group:

    uv run --group parity python scripts/check_embedding_parity.py
"""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

import numpy as np
import typer

from roi_api.settings import get_settings
from roi_engine import load_dir, resolve
from roi_engine.loops.embedding import MODEL, onnx_encoder
from roi_engine.simulate import day_end, simulate

ROOT = Path(__file__).resolve().parents[1]


def demo_texts(configs: Path, days: int) -> list[str]:
    """Every distinct piece of text the simulator writes into signals."""
    source = load_dir(configs)
    end_day = get_settings().demo_end_date
    texts: set[str] = set()
    for name in source.industries():
        cfg = resolve(name, max(source.versions(name)), source).config
        if cfg.simulation is None:
            continue
        g = simulate(name, cfg, end=day_end(end_day, cfg.timezone), days=days, scale=0.25)
        for event in g.events:
            for value in event["signals"].values():
                items = value if isinstance(value, list) else [value]
                texts.update(v for v in items if isinstance(v, str) and len(v.split()) > 1)
    return sorted(texts)


def unit(v: Any) -> Any:
    v = np.asarray(v, dtype=np.float64)
    return v / np.linalg.norm(v, axis=1, keepdims=True)


def main(
    sample: int = 1000,
    pairs: int = 5000,
    days: int = 14,
    out: Path = ROOT / "models" / "embedding_parity.json",
) -> None:
    from sentence_transformers import SentenceTransformer

    rng = random.Random(7)
    texts = demo_texts(ROOT / "configs", days)
    chosen = rng.sample(texts, min(sample, len(texts)))

    onnx = unit(onnx_encoder(MODEL)(chosen))
    torch_vectors = unit(SentenceTransformer(MODEL, device="cpu").encode(chosen, batch_size=128))

    same = (onnx * torch_vectors).sum(axis=1)
    idx = [(rng.randrange(len(chosen)), rng.randrange(len(chosen))) for _ in range(pairs)]
    a, b = np.array([i for i, _ in idx]), np.array([j for _, j in idx])
    pair_gap = np.abs((onnx[a] * onnx[b]).sum(1) - (torch_vectors[a] * torch_vectors[b]).sum(1))

    report = {
        "model": MODEL,
        "texts_available": len(texts),
        "texts_compared": len(chosen),
        "cosine_onnx_vs_pytorch": {
            "min": round(float(same.min()), 9),
            "mean": round(float(same.mean()), 9),
            "below_0_99": int((same < 0.99).sum()),
        },
        "pair_similarity_abs_gap": {
            "pairs": pairs,
            "max": float(pair_gap.max()),
            "mean": float(pair_gap.mean()),
        },
    }
    out.write_text(json.dumps(report, indent=2) + "\n")
    typer.echo(json.dumps(report, indent=2))
    if report["cosine_onnx_vs_pytorch"]["below_0_99"]:
        raise typer.Exit(1)


if __name__ == "__main__":
    typer.run(main)
