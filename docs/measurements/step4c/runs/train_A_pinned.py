"""The Step 4c pipeline with the model pinned to lr[A](C=1.0) (the Step 4b choice), into a
scratch folder: cross-fitted calibration, calibrated twin, the new corpus."""
import json, sys, time
from pathlib import Path
sys.path.insert(0, "scripts")
from train import text_industries, encoder, DRAW_SEEDS
from roi_engine.loops.embedding import MODEL
from roi_engine.ml.model import Candidate, file_hash, save
from roi_engine.ml.training import train

out = Path(sys.argv[1])
started = time.time()
found = text_industries(Path("configs"))
configs = {n: c for n, (c, _) in found.items()}
corpora = {n: ex for n, (_, ex) in found.items()}
draws = [[e for _, (_, ex) in sorted(text_industries(Path("configs"), None, s).items()) for e in ex] for s in DRAW_SEEDS]
names = sorted(corpora)
pool = [Candidate("rules_only", industries=names), Candidate("lr", {"C": 1.0}, industries=names, features="A")]
t = train(corpora, configs, encoder(MODEL), embedding=MODEL, extra_draws=draws, pool=pool)
path = save(t.model, out)
report = {**t.report, "hash": file_hash(path), "seconds": round(time.time() - started)}
(out / "classifier_metrics.json").write_text(json.dumps(report, indent=2) + "\n")
for n, r in report["test"].items():
    print(n, "pr", round(r["pr_auc"], 3), "prec", r["cascade"]["precision_wrong"], "exact", [round(x, 3) for x in r["precision_wrong_exact"]["interval"]], "cal", {k: round(report["calibration"][n][k], 4) for k in ("lo", "hi", "band_share")})
