"""Where does chatbot's EM excess come from? Traffic replies by group, against the
calibration split."""
import sys
from collections import defaultdict
from pathlib import Path
sys.path.insert(0, "scripts")
import numpy as np
from ml_data import industries
from roi_engine import load_dir, resolve
from roi_engine.compiled import compile_config
import roi_engine.ml.corpus as corpus
from roi_engine.ml.training import _set
from roi_engine.ml.model import load, unshift
from roi_engine.loops.embedding import load_similarity
from roi_engine.models import State, Outcome
from roi_engine.pipeline import score_batch

name = sys.argv[1] if len(sys.argv) > 1 else "chatbot"
sim = load_similarity()
clf = load(Path("models"), getattr(sim, "vectors", None))
source = load_dir(Path("configs"))
rc = resolve(name, max(source.versions(name)), source)
cfg = rc.config
prior = cfg.classification.ml.expected_wrong_share
im = clf.model.industries[name]

# calibration split: pc by kind
ex = corpus.generate(name, cfg, compile_config(rc), splits=("calibration",))
d = _set(ex, truth=True)
raw, twin = clf.model.raw(d.rows, clf.encode)
pc = np.asarray(im.calibrator(raw))
wrong_pools = {"wrong_answers"}
def kind(e):
    if e.true_label == "success": return "success"
    return "wrong:offtopic" if e.reply_template.split("#")[0] in wrong_pools else "wrong:other"
print("calibration split, mean p_clean by kind:")
for k in ("success", "wrong:offtopic", "wrong:other"):
    m = [pc[i] for i, e in enumerate(ex) if kind(e) == k]
    print(f"  {k}: n={len(m)} mean {np.mean(m):.4f} median {np.median(m):.4f} share>0.5 {np.mean(np.array(m)>0.5):.3f}")

ind = next(i for i in industries(Path("configs"), 1.0) if i.name == name)
res = score_batch(ind.generated.events, {ind.name: ind.versions}, now=ind.end, classifier=clf, similarity=sim).results
closed = [r for r in res if r.state is State.CLOSED and r.p_wrong is not None and r.ts.strftime("%Y-%m") == "2026-11"]
rows = []
for r in closed:
    t = ind.generated.truth.get(r.transaction_id) or {}
    wrong = cfg.outcome_of(t.get("outcome", "success")) is Outcome.WRONG if t else False
    p = float(unshift(r.p_wrong, prior))
    rows.append((p, wrong, t.get("recipe"), r.transaction_type, (t.get("template") or "").split("#")[0], r.outcome.value, r.status.value))
pcs = np.array([x[0] for x in rows]); w = np.array([x[1] for x in rows])
true = w.mean()
q = true * pcs / (true * pcs + (1 - true) * (1 - pcs))
print(f"\nNovember traffic: n={len(rows)} true {true:.4f}; mean q at the true share {q.mean():.4f} (calibrated -> equal)")
print(f"  successes: mean p_clean {pcs[~w].mean():.4f}, sum q {q[~w].sum():.1f}; wrongs: mean p_clean {pcs[w].mean():.4f}, sum q {q[w].sum():.1f}, count {w.sum()}")
g = defaultdict(list)
for x, qq in zip(rows, q):
    g[(x[1], x[2], x[3], x[4])].append((x[0], qq))
print("  by (wrong, recipe, type, reply pool): n, mean p_clean, sum q, share p_clean>0.5")
for k, v in sorted(g.items(), key=lambda kv: -sum(a[1] for a in kv[1])):
    a = np.array(v)
    print(f"   {k}: n={len(a)} mean {a[:,0].mean():.4f} sumq {a[:,1].sum():.1f} >0.5 {np.mean(a[:,0]>0.5):.3f}")
# the same at calibration split, weighted to the true share
wts = np.where(np.array([e.true_label=='wrong' for e in ex]), true/0.5, (1-true)/0.5)
qc = true*pc/(true*pc+(1-true)*(1-pc))
print(f"\ncalibration split at the true share: weighted mean q {np.average(qc, weights=wts):.4f}")
for k in ("success",):
    m = np.array([kind(e)==k for e in ex])
    print(f"  successes: mean p_clean {pc[m].mean():.4f}; traffic successes {pcs[~w].mean():.4f}")
# behaviour levels of traffic successes vs corpus successes
