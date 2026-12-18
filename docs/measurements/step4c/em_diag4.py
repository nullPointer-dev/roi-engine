"""Option check: the calibrator fitted on out-of-fold scores of the training templates
(the corpus's 5 template folds) plus the calibration split, so it sees 80% of the
templates instead of 20%. Same model; EM on November traffic."""
import sys
from pathlib import Path
sys.path.insert(0, "scripts")
import numpy as np
from ml_data import industries
from train import text_industries
from roi_engine.ml.training import _set
from roi_engine.ml.model import load, unshift, fit_calibrator, estimate_prior, prior_interval
from roi_engine.loops.embedding import load_similarity
from roi_engine.models import State, Outcome
from roi_engine.pipeline import score_batch

sim = load_similarity(); enc = getattr(sim, "vectors", None)
found = text_industries(Path("configs"))
base = load(Path("models"), enc)
cand = base.model.model
examples = [e for _, (_, ex) in sorted(found.items()) for e in ex]
train = [e for e in examples if e.split == "train"]
oof = {}
for k in range(5):  # out-of-fold scores on the training templates
    fit_idx = [e for e in train if e.fold != k]; held = [e for e in train if e.fold == k]
    s = _set(fit_idx)
    from roi_engine.ml.model import Candidate
    c = Candidate(cand.kind, dict(cand.params), cand.behaviour, list(cand.industries), cand.features).fit(s.rows, s.y, enc)
    h = _set(held); sc = c.score(h.rows, enc)
    for e, v in zip(held, sc): oof[id(e)] = v
clf = load(Path("models"), enc)
for n, (cfg, ex) in found.items():
    cal = [e for e in ex if e.split == "calibration"]; tr = [e for e in ex if e.split == "train"]
    rc = cand.score(_set(cal).rows, enc)
    raw = np.concatenate([np.array([oof[id(e)] for e in tr]), rc])
    y = np.concatenate([_set(tr).y, _set(cal).y])
    clf.model.industries[n].calibrator = fit_calibrator(raw, y, "noisy_platt", cfg.classification.ml.corpus.label_noise)
    print(n, "calibrator a,b:", base.model.industries[n].calibrator.fitted, "->", clf.model.industries[n].calibrator.fitted, flush=True)
for ind in industries(Path("configs"), 1.0):
    cfg = ind.latest.config; prior = cfg.classification.ml.expected_wrong_share
    res = score_batch(ind.generated.events, {ind.name: ind.versions}, now=ind.end, classifier=clf, similarity=sim).results
    for m in ("2026-10", "2026-11"):
        v = [(float(unshift(r.p_wrong, prior)), cfg.outcome_of(ind.generated.truth[r.transaction_id]["outcome"]) is Outcome.WRONG if r.transaction_id in ind.generated.truth else False)
             for r in res if r.state is State.CLOSED and r.p_wrong is not None and r.ts.strftime("%Y-%m") == m]
        pc = np.array([a for a, _ in v]); est = estimate_prior(pc, prior)
        print(f"{ind.name} {m}: EM {est:.4f} {tuple(round(x,4) for x in prior_interval(pc, est))} true {np.mean([b for _, b in v]):.4f}", flush=True)
