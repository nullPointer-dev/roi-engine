"""Write docs/ml.md from the committed evaluation reports, so every figure in it is the
one the models produced.

    uv run python scripts/ml_report.py

Reads models/classifier_metrics.json (scripts/train.py), models/judge_metrics.json
(scripts/evaluate_judge.py, if present), models/metrics.json (scripts/evaluate.py)
and models/embedding_parity.json (scripts/check_embedding_parity.py).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / "models"
OUT = ROOT / "docs" / "ml.md"
SYMBOL = {"INR": "₹", "USD": "$"}


def load(name: str) -> dict[str, Any]:
    path = MODELS / name
    return json.loads(path.read_text()) if path.exists() else {}


def f2(v: float | None) -> str:
    return "n/a" if v is None else f"{v:.2f}"


def f3(v: float | None) -> str:
    return "n/a" if v is None else f"{v:.3f}"


def pct(v: float | None) -> str:
    return "n/a" if v is None else f"{v:.0%}"


def ci(pair: list[float] | None, fmt: Any = f2) -> str:
    return f"{fmt(pair[0])} to {fmt(pair[1])}" if pair else "n/a"


def money(v: float | None, currency: str, small: bool = False) -> str:
    if v is None:
        return "n/a"
    digits = 2 if small and abs(v) < 10 else 0
    return f"{SYMBOL.get(currency, currency + ' ')}{v:,.{digits}f}"


def kind_name(kind: str) -> str:
    return {
        "rules_only": "Rules on behaviour flags",
        "tfidf_lr": "TF-IDF, logistic regression",
        "embedding_lr": "Shared L2 logistic regression",
        "gbm": "Gradient boosting",
    }[kind]


def candidates_table(rows: list[dict[str, Any]]) -> str:
    best: dict[str, dict[str, Any]] = {}
    for r in rows:
        if r["pr_auc"] is not None and (
            r["kind"] not in best or r["pr_auc"] > best[r["kind"]]["pr_auc"]
        ):
            best[r["kind"]] = r
    out = [
        "| Model | Best setting | Grouped-CV PR-AUC | Spread across folds |",
        "|---|---|---|---|",
    ]
    for kind in ("rules_only", "tfidf_lr", "embedding_lr", "gbm"):
        r = best.get(kind)
        if r is None:
            continue
        setting = r["candidate"][len(kind) :].strip("()") or "none"
        out.append(f"| {kind_name(kind)} | {setting} | {f3(r['pr_auc'])} | ±{f3(r['pr_auc_sd'])} |")
    return "\n".join(out)


def curve_table(rows: list[dict[str, Any]]) -> str:
    out = [
        "| Training templates used | Training PR-AUC | Validation PR-AUC | Gap |",
        "|---|---|---|---|",
    ]
    for r in rows:
        gap = (r["train_pr_auc"] or 0) - (r["pr_auc"] or 0)
        out.append(
            f"| {r['fraction']:.0%} | {f3(r['train_pr_auc'])} | {f3(r['pr_auc'])} | {f3(gap)} |"
        )
    return "\n".join(out)


def calibration_table(cal: dict[str, Any], test: dict[str, Any]) -> str:
    out = [
        "| Industry | Calibration | Out-of-fold Brier (isotonic, Platt) | Success below | Wrong from | Band on calibration | Review cost |",
        "|---|---|---|---|---|---|---|",
    ]
    for name, c in cal.items():
        cur = test.get(name, {}).get("currency", "")
        b = c["brier_oof"]
        out.append(
            f"| {name} | {c['calibration']} | {f3(b['isotonic'])}, {f3(b['platt'])} | {f2(c['lo'])} | "
            f"{f2(c['hi'])} | {pct(c['band_share'])} | {money(c['review_cost'], cur, small=True)} |"
        )
    return "\n".join(out)


def results_table(test: dict[str, Any]) -> str:
    out = [
        "| Industry | Examples (reply templates) | PR-AUC | Brier | Precision of automatic wrong calls | Recall of wrong, automatic | Decided automatically |",
        "|---|---|---|---|---|---|---|",
    ]
    for name, t in test.items():
        i, c = t["intervals"], t["cascade"]
        out.append(
            f"| {name} | {t['examples']:,} ({t['templates']}) | {f2(t['pr_auc'])} ({ci(i['pr_auc'])}) | "
            f"{f2(t['brier'])} ({ci(i['brier'])}) | {f2(c['precision_wrong'])} ({ci(i['precision_wrong'])}) | "
            f"{f2(c['recall_wrong'])} ({ci(i['recall_wrong'])}) | {pct(c['automatic'])} ({ci(i['automatic'], pct)}) |"
        )
    return "\n".join(out)


def per_class_table(test: dict[str, Any]) -> str:
    out = [
        "| Industry | Success P / R / F1 | Wrong P / R / F1 | Confusion: success called wrong | Confusion: wrong called success |",
        "|---|---|---|---|---|",
    ]
    for name, t in test.items():
        s, w = t["per_class"]["success"], t["per_class"]["wrong"]
        cm = t["confusion"]
        out.append(
            f"| {name} | {f2(s['precision'])} / {f2(s['recall'])} / {f2(s['f1'])} | "
            f"{f2(w['precision'])} / {f2(w['recall'])} / {f2(w['f1'])} | "
            f"{cm['success']['wrong']} of {cm['success']['success'] + cm['success']['wrong']} | "
            f"{cm['wrong']['success']} of {cm['wrong']['success'] + cm['wrong']['wrong']} |"
        )
    return "\n".join(out)


def money_table(test: dict[str, Any]) -> str:
    out = [
        "| Industry | Misattributed by automatic mistakes, per 1,000 test transactions | 95% interval | Text-only guard held back |",
        "|---|---|---|---|",
    ]
    for name, t in test.items():
        cur = t["currency"]
        lohi = t["intervals"]["misattributed_per_1000"]
        out.append(
            f"| {name} | {money(t['cascade']['misattributed_per_1000'], cur)} | "
            f"{money(lohi[0], cur) + ' to ' + money(lohi[1], cur) if lohi else 'n/a'} | {t['guard_blocked']} calls |"
        )
    return "\n".join(out)


def reliability_table(rows: list[dict[str, Any]]) -> str:
    out = [
        "| Predicted band | Mean predicted | Observed share wrong | Examples |",
        "|---|---|---|---|",
    ]
    for r in rows:
        out.append(
            f"| {r['lo']:.1f} to {r['hi']:.1f} | {f2(r['predicted'])} | {f2(r['observed'])} | {r['n']} |"
        )
    return "\n".join(out)


def _ci(v: float | None, lohi: list[float] | None, fmt: Any = None) -> str:
    fmt = fmt or f2
    return f"{fmt(v)} ({fmt(lohi[0])} to {fmt(lohi[1])})" if lohi else fmt(v)


def judge_section(judge: dict[str, Any]) -> str:
    rows = {n: r for n, r in judge.get("industries", {}).items() if "judge" in r}
    if not rows:
        return (
            "_The judge has not answered any of its evaluation sample yet "
            "(`make judge-day`, then `make evaluate-judge`). Until then the band goes to review._"
        )
    out = [
        "**The judge alone**, against the true labels of its sample, with 95% cluster-bootstrap "
        "intervals over reply templates:",
        "",
        "| Industry | Judged (of the sample) | Accuracy | Wrong: precision | Wrong: recall | Wrong: F1 | Answered by |",
        "|---|---|---|---|---|---|---|",
    ]
    for name, r in rows.items():
        j, w = r["judge"], r["judge"]["wrong"]
        by = ", ".join(f"{m} {v['items']}" for m, v in r["by_model"].items())
        out.append(
            f"| {name} | {r['answered']} ({r['sample']}) | "
            f"{_ci(j['accuracy'], j['accuracy_interval'], f3)} | "
            f"{_ci(w['precision'], w['intervals']['precision'])} | "
            f"{_ci(w['recall'], w['intervals']['recall'])} | {_ci(w['f1'], w['intervals']['f1'])} | {by} |"
        )
    cascades = {n: r for n, r in rows.items() if "cascade" in r}
    if cascades:
        out += [
            "",
            "**The cascade at each industry's expected wrong share**, with and without the "
            "judge (the sample weighted to the test split's mix, then to the prior). The "
            "classifier's side is provisional until it is retrained on this corpus.",
            "",
            "| Industry | Expected wrong share | Agrees with the classifier in the band | Automatic: without, with the judge | Precision of wrong calls: without, with | Misattributed per 1,000: without, with | To review: without, with |",
            "|---|---|---|---|---|---|---|",
        ]
        for name, r in cascades.items():
            a, b = r["cascade_without_judge"], r["cascade"]
            out.append(
                f"| {name} | {r['expected_wrong_share']:.1%} | {pct(r['agreement_in_band'])} | "
                f"{pct(a['automatic'])}, {pct(b['automatic'])} | "
                f"{f2(a['precision_wrong'])}, {f2(b['precision_wrong'])} | "
                f"{money(a['misattributed_per_1000'], r['currency'])}, "
                f"{money(b['misattributed_per_1000'], r['currency'])} | "
                f"{pct(a['review'])}, {pct(b['review'])} |"
            )
    out += [
        "",
        "| Industry | Tokens per item: in | out | of which reasoning |",
        "|---|---|---|---|",
    ]
    for name, r in rows.items():
        t = r["tokens_per_item"]
        out.append(f"| {name} | {t['in']:.0f} | {t['out']:.0f} | {t['reasoning']:.0f} |")
    return "\n".join(out)


def chain_table(chain: dict[str, Any]) -> str:
    out = [
        "| Industry | Held-out demo transactions | Accuracy | Macro F1 | Wrong: P / R | Decided by rules, classifier |",
        "|---|---|---|---|---|---|",
    ]
    for name, m in chain.items():
        w = m["per_class"]["wrong"]
        d = m["decided_by"]
        out.append(
            f"| {name} | {m['transactions']:,} | {f3(m['accuracy'])} | {f3(m['macro_f1'])} | "
            f"{f2(w['precision'])} / {f2(w['recall'])} | {pct(d.get('rule', 0))}, {pct(d.get('ml', 0))} |"
        )
    return "\n".join(out)


def main() -> None:
    r = load("classifier_metrics.json")
    judge = load("judge_metrics.json")
    chain = load("metrics.json")
    parity = load("embedding_parity.json")
    test, cal = r["test"], r["calibration"]
    corpus = r["corpus"]
    total = {s: sum(c[s] for c in corpus.values()) for s in ("train", "calibration", "test")}
    chosen = next(c for c in r["candidates"] if c["candidate"] == r["chosen"])
    reliability_of = max(test, key=lambda n: test[n]["examples"])
    text = TEMPLATE.format(
        version=r["version"],
        hash=r["hash"],
        chosen=kind_name(chosen["kind"]).lower(),
        chosen_auc=f3(chosen["pr_auc"]),
        industries=len(test),
        train=total["train"],
        cal=total["calibration"],
        test=total["test"],
        seconds=r["seconds"],
        tmin=min(t["templates"] for t in test.values()),
        tmax=max(t["templates"] for t in test.values()),
        candidates=candidates_table(r["candidates"]),
        curve=curve_table(r["learning_curve"]),
        calibration=calibration_table(cal, test),
        results=results_table(test),
        per_class=per_class_table(test),
        money=money_table(test),
        reliability_of=reliability_of,
        reliability=reliability_table(test[reliability_of]["reliability"]),
        judge=judge_section(judge),
        judge_model=judge.get("model") or "the model in each config",
        chain=chain_table(chain),
        parity_min=f"{parity['cosine_onnx_vs_pytorch']['min']:.6f}" if parity else "n/a",
        parity_n=parity.get("texts_compared", 0),
        parity_gap=f"{parity['pair_similarity_abs_gap']['max']:.1e}" if parity else "n/a",
    )
    OUT.write_text(text)
    print(f"wrote {OUT}")


TEMPLATE = """# The wrong-answer ML: method and results

This is how the engine decides whether a reply was a success or wrong, and how well
it does. Every figure below comes from the reports in `models/`, written by the
scripts named in each section, and this page is rendered from them by
`scripts/ml_report.py`.

Model version **{version}**, file hash `{hash}`. Every result the classifier scores
records both, as it records the config version and hash.

## The cascade

1. **Rules** run first, in config order. A rule marked `verify_with_ml` (the bot
   answered) hands its transaction on.
2. **The calibrated classifier** gives the probability that the reply is wrong. It
   calls it wrong at or above an upper threshold and success below a lower one, both
   set per industry from that industry's money (below).
3. **The LLM judge** reads the band between the thresholds: the request, the reply and
   the journey's policy from config. If it agrees with the classifier's leaning, it
   decides; if not, the transaction goes to review.
4. **A person** decides what is left in the review queue. With no API key, the whole
   band goes there. Every label re-scores the transaction's ROI and joins the next
   training run (`scripts/train.py --with-reviews`).

## Training data

A labelled corpus is generated from each text industry's own templates
(`roi_engine/ml/corpus.py`), separate from the demo data. The demo is a realistic mix,
with few wrong replies, while a classifier needs both classes in quantity.

- **Size:** 3,000 examples per industry, half success and half wrong
  (`classification.ml.corpus`). Across the {industries} text industries that is
  {train:,} training, {cal:,} calibration and {test:,} test examples.
- **Success:** a question with its own answer. Question and answer pools are
  index-aligned, and the order number, product or doctor is the same in both.
- **Wrong**, half and half: an off-topic reply, or a reply written for another
  transaction type (on topic for the business, wrong for this question).
- **Noise:** requests are retyped (case, punctuation, typos), replies are paraphrased
  (synonyms, filler, word order, typos), and 4% of labels are flipped, as real labels
  are.
- **Behaviour after the reply** (rephrasing, asking for a person, an unhappy reply, a
  repeat contact) is drawn from the recipe's own distributions. A wrong reply is
  rephrased 40% of the time and a good one 8%, so behaviour correlates with the label
  without settling it.
- **Splits by template:** within each pool, templates are ranked by a stable hash and
  cut 60/20/20 into train, calibration and test. A question and its answer share one
  split, and an example draws both from its own split. No template appears in two
  splits, so the test measures new wording, not memory.

**What the judge found.** In the first version, each answer was drawn at random from
its type's pool, with its own random values. Evaluated on that corpus, the judge
called 263 of 286 test "successes" wrong, and it was right: "where is #a2391" had been
answered about #A3105, and "change my email" with "a login code was sent". The pairing
above, and new config versions with re-aligned answers (chatbot v7, ecommerce v5,
hospital_admin v3), fixed the labels and the demo data alike, and that run's answers
were discarded. A third kind of wrong reply was tried and dropped: the same type's
answer to a different question. Answers within a type are often interchangeable
("order #X arrives on Friday" fits most status questions), so the label would often be
wrong itself; with it, ecommerce's calibration failed on held-out templates.

## Features

All are named in each config's `classification.ml.features`:
- MiniLM embeddings of the request (the first turn) and of the reply, and their cosine
  similarity: does the reply answer what was asked?
- Four behaviour columns, each 0 to 1: rephrased, escalated, negative, recontacted.
  The kinds are the engine's; which signal carries each is the config's.
- The industry, one-hot, so a small industry borrows strength from the others in one
  shared model.

MiniLM runs on ONNX Runtime (fastembed). On {parity_n:,} demo texts, its vectors match
the PyTorch ones with a lowest cosine of {parity_min}, and the similarity of 5,000
pairs differs by at most {parity_gap} (`scripts/check_embedding_parity.py`).

## Choosing the model

Every candidate was scored by 5-fold cross-validation on the **training split only**,
grouped by reply template, by PR-AUC with wrong as the positive class. The best by
that score is the model: **{chosen}**, at {chosen_auc}.

{candidates}

- **TF-IDF** sees the words of the request and the reply, but not whether one answers
  the other; the embeddings and their cosine do.
- **Rules on behaviour alone** reach a fair score, which is why behaviour is not
  allowed to decide on its own (below).
- **The shared logistic regression** and gradient boosting are close; the agreed rule
  picks the higher score, and docs and DECISIONS.md show both.

**Learning curve** (the chosen model, the same grouped folds, a growing share of
training templates):

{curve}

The validation score is still rising at the full training set, so more templates
would help more than a bigger model. The training score is at or near 1: gradient
boosting fits the templates it has seen. The gap shrinks as templates are added, and
the held-out results below are the honest figure.

## Calibration and thresholds

On the **calibration split**, per industry, isotonic and Platt scaling are compared by
out-of-fold Brier score, and the better one is used.

The two thresholds then minimise expected cost on out-of-fold calibrated scores, in
the industry's own money from its value rules:
- calling a good reply wrong costs the swing between the success's value and the wrong
  penalty;
- missing a wrong reply costs that swing plus the penalty, the harm left unseen;
- the band costs `review_cost`, a person's check;
- precision on automatic wrong calls must be at least 0.8 (`min_precision`).

{calibration}

**Behaviour never decides alone.** A text-only twin of the model, with no behaviour
columns, must lean the same way for an automatic call. Otherwise the transaction goes
to the band, so behaviour can move a call into the band but never make one.

## Results on held-out templates

Scored once, at the end, on the test split. The 95% intervals come from a cluster
bootstrap that resamples reply templates (1,000 resamples), because templates, not
single replies, are what differs between splits. With {tmin} to {tmax} test reply templates
per industry the intervals are wide, and they say so.

{results}

At a 0.5 cut-off, precision (P), recall (R) and F1 by class, and the confusion matrix:

{per_class}

**Money misattributed.** Each automatic mistake books a success's value as a penalty,
or the reverse. The test corpus is half wrong replies, so these figures are far above
what the demo's mix would show; they compare industries and models, not dashboards.

{money}

**Reliability** for {reliability_of}: the calibrated probability against the share
actually wrong.

{reliability}

## The LLM judge

The judge (`roi_api/services/judge.py`) works as follows:
- **Asking:** only `scripts/judge_day.py` calls a model, once a day on the free tier.
  A request carries up to 10 items from one journey, so one policy, and names the
  config's free models as fallbacks ({judge_model} first), at temperature 0, with
  reasoning at low effort and a strict JSON schema for
  `{{verdicts: [{{id, label, confidence, reason}}]}}`. Every id must come back once;
  a malformed batch is asked once more.
- **Budget:** before every request the day's free-model count is read from OpenRouter,
  and asking stops at `JUDGE_DAILY_REQUESTS` used or 3 left. Requests are at least
  3.5 seconds apart.
- **Cache:** answers are kept by a hash of the prompt version, policy, request and
  reply, with the model that gave each one. The committed cache is all the API, the
  seed and the image ever read: they never call a model.
- **Not cached:** the rest of the band goes to review.
- **Cost:** the free models cost nothing; each judged transaction still carries the
  judge's tokens as its own cost line, so a paid model would show its price there.

On its sample of the frozen test split (`models/judge_sample.json`: 120 items per
industry, stratified by journey and true label):

{judge}

## The whole chain on demo data

`scripts/evaluate.py` scores the demo data with rules, loop detection and the
classifier, against the outcome each recipe was written to produce. The held-out
transactions are those whose reply came from a test template, plus a stable quarter
of those with no reply text.

{chain}

Hospital admin and the voice agent show a low macro F1 because their held-out set
contains almost no loops or errors (classes with no support score 0); their accuracy
is the better guide.

## Retraining from people's labels

Every review label is stored with the reply it judged. `scripts/train.py
--with-reviews` reads them from the database and adds each to the training split as
its own group, so cross-validation never splits one person's label across folds. The
model version changes with the training data, and results scored afterwards record
the new version and hash.

## Limits

- The corpus is synthetic: it is as varied as the templates, and the test split has
  {tmin} to {tmax} reply templates per industry. Real labelled conversations would replace it,
  with the same splits and the same report.
- "Rephrased" is written by the simulator. In production it would come from the
  similarity of the follow-up turn to the request, which the engine already computes
  for loops.
- The review cost is one figure per industry. With the judge in front of the queue, a
  person sees only the disagreements, so the true cost of the band is lower and the
  thresholds are conservative.

## Reproduce

```
uv run python scripts/train.py              # corpus, model choice, calibration, thresholds, test
uv run python scripts/evaluate.py           # the whole chain on held-out demo data
make judge-day                              # once a day: free-tier verdicts into the cache
uv run python scripts/evaluate_judge.py     # the judge on its sample, from the cache (no key)
uv run python scripts/ml_report.py          # this page
```

Training took {seconds} seconds on a laptop.
"""

if __name__ == "__main__":
    main()
