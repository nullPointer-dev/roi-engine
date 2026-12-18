# Run from a checkout of 3f06352 (the Step 4 model and code) to measure its automatic wrong calls
# on held-out simulated traffic at scale 1; output in step4-automatic-calls-before.json.
# Kept exactly as it ran, so it is excluded from linting.
"""Automatic wrong calls on held-out simulated traffic, split by how they were made,
with the EM estimate per month. Run from a checkout's root: python measure_auto.py OUT"""
import json, math, sys
from pathlib import Path
sys.path.insert(0, "scripts")
from collections import defaultdict
from ml_data import industries
from roi_engine.loops.embedding import load_similarity
from roi_engine.ml.model import load, estimate_prior, unshift
from roi_engine.ml.corpus import splits_of
from roi_engine.ml.text import held_out
from roi_engine.models import State, Outcome
from roi_engine.pipeline import score_batch

def wilson(k, n, z=1.96):
    if n == 0: return None
    p = k / n; d = 1 + z*z/n; c = p + z*z/(2*n); h = z*math.sqrt(p*(1-p)/n + z*z/(4*n*n))
    return [(c-h)/d, (c+h)/d]

sim = load_similarity(); clf = load(Path("models"), getattr(sim, "vectors", None))
out = {}
for ind in industries(Path("configs"), 1.0):
    texts = ind.latest.config.simulation.texts
    def in_test(t, name=ind.name):
        pool, _, i = t.rpartition("#"); size = len(texts.get(pool, []))
        return bool(size) and splits_of(name, pool, size)[int(i)] == "test"
    test = {t: r for t, r in ind.generated.truth.items() if (in_test(r["template"]) if r["template"] else held_out(t, ind.name))}
    res = score_batch(ind.generated.events, {ind.name: ind.versions}, now=ind.end, classifier=clf, similarity=sim).results
    closed = {r.transaction_id: r for r in res if r.state is State.CLOSED}
    cfg = ind.latest.config
    kinds = defaultdict(lambda: [0, 0])  # calls, correct
    true_wrong = 0; auto_tp = 0
    for t, row in test.items():
        r = closed.get(t)
        if r is None: continue
        is_wrong = cfg.outcome_of(row["outcome"]) is Outcome.WRONG
        true_wrong += is_wrong
        if r.outcome is not Outcome.WRONG: continue
        kind = "rule" if r.method.value == "rule" else ("band" if r.status.value == "needs_review" or r.method.value == "judge" else "automatic")
        kinds[kind][0] += 1; kinds[kind][1] += is_wrong
        if kind == "automatic": auto_tp += is_wrong
    prior = cfg.classification.ml.expected_wrong_share
    months = defaultdict(list)
    for t, r in closed.items():
        if r.p_wrong is None: continue
        tr = ind.generated.truth.get(t)
        months[r.ts.strftime("%Y-%m")].append((float(unshift(r.p_wrong, prior)), bool(tr and cfg.outcome_of(tr["outcome"]) is Outcome.WRONG)))
    a = kinds["automatic"]
    out[ind.name] = {
        "automatic": {"calls": a[0], "correct": a[1], "precision": a[1]/a[0] if a[0] else None, "wilson": wilson(a[1], a[0]), "recall": auto_tp/true_wrong if true_wrong else None},
        "band": dict(zip(("calls","correct"), kinds["band"])), "rule": dict(zip(("calls","correct"), kinds["rule"])),
        "true_wrong": true_wrong,
        "prior": {m: {"replies": len(v), "true": sum(w for _, w in v)/len(v), "estimated": estimate_prior([p for p, _ in v], start=prior or 0.5)} for m, v in sorted(months.items())},
    }
    print(ind.name, json.dumps(out[ind.name]["automatic"]), flush=True)
Path(sys.argv[1]).write_text(json.dumps(out, indent=1))
