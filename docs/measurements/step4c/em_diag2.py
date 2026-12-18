"""(1) chatbot order_tracking successes in traffic by reply template and its split;
(2) retrain only the chosen candidate (lr[A], C=1) with no wrong:other anywhere, and
re-run EM on chatbot's traffic."""
import sys
from collections import defaultdict
from pathlib import Path
sys.path.insert(0, "scripts")
import numpy as np
from ml_data import industries
from train import text_industries
import roi_engine.ml.corpus as corpus
from roi_engine.ml.corpus import splits_of
from roi_engine.ml.training import _set
from roi_engine.ml.model import load, unshift, fit_calibrator, Candidate, estimate_prior
from roi_engine.loops.embedding import load_similarity
from roi_engine.models import State, Outcome
from roi_engine.pipeline import score_batch

name = "chatbot"
sim = load_similarity()
enc = getattr(sim, "vectors", None)

def run(clf, ind, label):
    res = score_batch(ind.generated.events, {ind.name: ind.versions}, now=ind.end, classifier=clf, similarity=sim).results
    cfg = ind.latest.config; prior = cfg.classification.ml.expected_wrong_share
    out = []
    for r in res:
        if r.state is not State.CLOSED or r.p_wrong is None or r.ts.strftime("%Y-%m") != "2026-11":
            continue
        t = ind.generated.truth.get(r.transaction_id) or {}
        wrong = bool(t) and cfg.outcome_of(t["outcome"]) is Outcome.WRONG
        out.append((float(unshift(r.p_wrong, prior)), wrong, t.get("recipe"), r.transaction_type, t.get("template") or "", r.transaction_id))
    pcs = np.array([x[0] for x in out]); w = np.array([x[1] for x in out])
    print(f"[{label}] November EM {estimate_prior(pcs, prior):.4f} true {w.mean():.4f}; success mean p_clean {pcs[~w].mean():.4f}", flush=True)
    return out

ind = next(i for i in industries(Path("configs"), 1.0) if i.name == name)
texts = ind.latest.config.simulation.texts
clf = load(Path("models"), enc)
rows = run(clf, ind, "current model")
g = defaultdict(list)
for p, w, recipe, tt, tmpl, txn in rows:
    if tt == "order_tracking" and not w and tmpl:
        g[tmpl].append(p)
qsplit = splits_of(name, "order_questions", len(texts["order_questions"]))
print("order_tracking successes by reply template (split of its question): n, mean p_clean, share>0.5")
for k, v in sorted(g.items(), key=lambda kv: -np.mean(kv[1]))[:12]:
    i = int(k.split("#")[1])
    print(f"  {k} [{qsplit[i]}] n={len(v)} mean {np.mean(v):.3f} >0.5 {np.mean(np.array(v)>0.5):.2f}  | {texts['order_answers'][i][:70]!r} <- {texts['order_questions'][i][:50]!r}")
means = [np.mean(v) for v in g.values()]
print(f"  templates: {len(g)}; with mean p_clean > 0.3: {sum(m > 0.3 for m in means)}")

# (2) retrain without wrong:other
orig = corpus.pairs
corpus.pairs = lambda c: [p for p in orig(c) if p.label != "wrong:other"]
found = text_industries(Path("configs"))
corpus.pairs = orig
examples = [e for _, (_, ex) in sorted(found.items()) for e in ex]
tr = _set([e for e in examples if e.split == "train"])
names = sorted(found)
model = Candidate("lr", {"C": 1.0}, industries=names, features="A").fit(tr.rows, tr.y, enc)
twin = Candidate("lr", {"C": 1.0}, False, names, "A").fit(tr.rows, tr.y, enc)
clf2 = load(Path("models"), enc)
clf2.model.model, clf2.model.text_only = model, twin
for n in names:
    cal = _set([e for e in examples if e.split == "calibration" and e.industry == n])
    raw = model.score(cal.rows, enc)
    clf2.model.industries[n].calibrator = fit_calibrator(raw, cal.y, "noisy_platt", found[n][0].classification.ml.corpus.label_noise)
rows2 = run(clf2, ind, "retrained without wrong:other")
for v in [i for i in industries(Path("configs"), 1.0) if i.name == "voice_agent"]:
    run(load(Path("models"), enc), v, "voice_agent current")
    run(clf2, v, "voice_agent retrained without wrong:other")
