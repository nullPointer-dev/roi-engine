"""Step 4c check: refit only the calibrator on a calibration split without wrong:other,
then re-run EM on held-out traffic. Prints both, per industry."""
import sys, json
from pathlib import Path
sys.path.insert(0, "scripts")
import numpy as np
from evaluate import checks
from ml_data import industries
from roi_engine import load_dir, resolve
from roi_engine.compiled import compile_config
import roi_engine.ml.corpus as corpus
from roi_engine.ml.training import _set
from roi_engine.ml.model import load, fit_calibrator, unshift
from roi_engine.loops.embedding import load_similarity
from roi_engine.ml.corpus import splits_of
from roi_engine.ml.text import held_out
from roi_engine.models import State
from roi_engine.pipeline import score_batch

names = sys.argv[1:] or ["chatbot", "voice_agent"]
source = load_dir(Path("configs"))
sim = load_similarity()
orig_pairs = corpus.pairs

def calibrators(name, clf):
    rc = resolve(name, max(source.versions(name)), source)
    cfg, cc = rc.config, compile_config(rc)
    out = {}
    for variant in ("all", "no_other"):
        corpus.pairs = orig_pairs if variant == "all" else (
            lambda c: [p for p in orig_pairs(c) if p.label != "wrong:other"])
        ex = corpus.generate(name, cfg, cc, splits=("calibration",))
        corpus.pairs = orig_pairs
        noisy = _set(ex)
        raw, _ = clf.model.raw(noisy.rows, clf.encode)
        noise = cfg.classification.ml.corpus.label_noise
        out[variant] = fit_calibrator(raw, noisy.y, "noisy_platt", noise)
        print(name, variant, len(ex), "examples, a,b =", out[variant].fitted, flush=True)
    return out

for ind in industries(Path("configs"), 1.0):
    if ind.name not in names:
        continue
    texts = ind.latest.config.simulation.texts
    def in_test(t, name=ind.name, texts=texts):
        pool, _, i = t.rpartition("#"); size = len(texts.get(pool, []))
        return bool(size) and splits_of(name, pool, size)[int(i)] == "test"
    test = {t: r for t, r in ind.generated.truth.items()
            if (in_test(r["template"]) if r["template"] else held_out(t, ind.name))}
    clf0 = load(Path("models"), getattr(sim, "vectors", None))
    cals = calibrators(ind.name, clf0)
    for variant, cal in cals.items():
        clf = load(Path("models"), getattr(sim, "vectors", None))
        clf.model.industries[ind.name].calibrator = cal
        res = score_batch(ind.generated.events, {ind.name: ind.versions}, now=ind.end,
                          classifier=clf, similarity=sim).results
        closed = {r.transaction_id: r for r in res if r.state is State.CLOSED}
        c = checks(ind, test, closed, Path("models"))
        print(ind.name, variant, json.dumps({k: c[k] for k in ("automatic", "band")}))
        for m in c["prior_by_month"]:
            print(f"  {m['month']}: EM {m['estimated']:.4f} {m['interval']} true {m['true_share']:.4f} n={m['replies']}")
        # band leanings on held-out traffic
        sys.stdout.flush()
