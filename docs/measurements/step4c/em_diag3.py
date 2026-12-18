"""Per industry: November successes in traffic by reply template, ranked by how much
of EM's excess they carry (sum of q at the true share)."""
import sys
from collections import defaultdict
from pathlib import Path
sys.path.insert(0, "scripts")
import numpy as np
from ml_data import industries
from roi_engine.ml.corpus import _templates_in
from roi_engine.simulate import aligned_answers
from roi_engine.ml.model import load, unshift, estimate_prior
from roi_engine.loops.embedding import load_similarity
from roi_engine.models import State, Outcome
from roi_engine.pipeline import score_batch

sim = load_similarity(); enc = getattr(sim, "vectors", None)
for ind in industries(Path("configs"), 1.0):
    if ind.name not in sys.argv[1:]:
        continue
    cfg = ind.latest.config; prior = cfg.classification.ml.expected_wrong_share
    s = cfg.simulation; al = aligned_answers(s, cfg.signals.ml_text)
    where = {sp: _templates_in(ind.name, s.texts, sp, al) for sp in ("train", "calibration", "test")}
    def split(t):
        pool, _, i = t.rpartition("#")
        return next((sp for sp, w in where.items() if int(i) in w.get(pool, [])), "?")
    clf = load(Path("models"), enc)
    res = score_batch(ind.generated.events, {ind.name: ind.versions}, now=ind.end, classifier=clf, similarity=sim).results
    rows = []
    for r in res:
        if r.state is not State.CLOSED or r.p_wrong is None or r.ts.strftime("%Y-%m") != "2026-11":
            continue
        t = ind.generated.truth.get(r.transaction_id) or {}
        rows.append((float(unshift(r.p_wrong, prior)), bool(t) and cfg.outcome_of(t["outcome"]) is Outcome.WRONG, t.get("template") or ""))
    pcs = np.array([x[0] for x in rows]); w = np.array([x[1] for x in rows]); true = w.mean()
    q = true * pcs / (true * pcs + (1 - true) * (1 - pcs))
    print(f"{ind.name}: EM {estimate_prior(pcs, prior):.4f} true {true:.4f}; mean q {q.mean():.4f}; successes' sum q {q[~w].sum():.0f} of {q.sum():.0f}")
    g = defaultdict(list)
    for (p, wr, t), qq in zip(rows, q):
        if not wr: g[t].append((p, qq))
    for t, v in sorted(g.items(), key=lambda kv: -sum(a[1] for a in kv[1]))[:6]:
        a = np.array(v); pool, _, i = t.rpartition("#")
        qpool = {v2: k for k, v2 in al.items()}.get(pool)
        qtext = s.texts[qpool][int(i)][:55] if qpool else "-"
        print(f"  {t} [{split(t)}] n={len(a)} mean p_clean {a[:,0].mean():.3f} sum q {a[:,1].sum():.0f} | {s.texts[pool][int(i)][:60]!r} <- {qtext!r}")
