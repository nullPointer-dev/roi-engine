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


def pct1(v: float | None) -> str:
    return "n/a" if v is None else f"{v:.1%}"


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
        "lr": "L2 logistic regression",
        "gbm": "Gradient boosting",
    }[kind]


def setting(c: dict[str, Any]) -> str:
    name = c["candidate"]
    return name[name.index("(") + 1 : -1] if "(" in name else "none"


def check_cell(c: dict[str, Any]) -> str:
    """The nested precision check for one industry: precision at the share and the
    right calls out of all, or the recall when nothing was called wrong."""
    if c["precision"] is None:
        return "no calls (passes)"
    mark = "" if c["precision"] >= c["min_precision"] else " **fails**"
    return f"{c['precision']:.2f} ({c['right_calls']}/{c['calls']}){mark}"


def candidates_table(rows: list[dict[str, Any]], chosen: str) -> str:
    """The selection: the mean over the 5 fold means, the K-fold SE, the paired
    difference from the best and its SE, their ratio (within one SE at 1 or less), the
    noisy-label mean beside it when the report has it, and the nested precision check
    per industry (for the record) when the report has it."""
    noisy = any(r.get("noisy_mean") is not None for r in rows)
    checked = all("precision_check" in r for r in rows)
    names = sorted(rows[0]["precision_check"]) if checked and rows else []
    head = "| Learner | Features | Setting | PR-AUC, mean ± SE | Behind the best ± SE | Ratio |"
    rule = "|---|---|---|---|---|---|"
    if noisy:
        head += " Against noisy labels |"
        rule += "---|"
    if checked:
        head += "".join(f" {n} nested precision |" for n in names)
        rule += "---|" * len(names)
    head += " Training PR-AUC (gap) | Seconds |"
    rule += "---|---|"
    out = [head, rule]
    for r in sorted(rows, key=lambda r: -r["mean"]):
        ratio = r["diff_from_best"] / r["diff_se"] if r["diff_se"] > 0 else 0.0
        if r["candidate"] == chosen:
            mark = " **(chosen)**"
        elif r["kind"] != "rules_only" and ratio <= 1:
            mark = " (within one SE)"
        else:
            mark = ""
        line = (
            f"| {kind_name(r['kind'])}{mark} | {r['features'] or 'behaviour'} | {setting(r)} | "
            f"{r['mean']:.4f} ± {r['se']:.4f} | {r['diff_from_best']:.4f} ± {r['diff_se']:.4f} | "
            f"{ratio:.2f} |"
        )
        if noisy:
            line += f" {f3(r.get('noisy_mean'))} |"
        if checked:
            line += "".join(f" {check_cell(r['precision_check'][n])} |" for n in names)
        line += f" {f3(r['train_pr_auc'])} ({r['gap']:+.3f}) | {r['seconds']:.0f} |"
        out.append(line)
    return "\n".join(out)


def switch_table(cal: dict[str, Any], test: dict[str, Any]) -> str:
    """Per industry: the chosen model's nested check and what it switched."""
    out = [
        "| Industry | Wrong share | Nested precision at the share (right / calls) | Nested recall | Minimum | Automatic wrong calls | lo | hi |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for name, c in sorted(cal.items()):
        n = c.get("nested") or {}
        prec = n.get("precision")
        on = c.get("automatic_wrong_switch", "on")
        hi = f2(c["hi"]) if c.get("automatic_wrong") else "none"
        out.append(
            f"| {name} | {pct1(c['expected_wrong_share'])} | "
            f"{f2(prec)} ({n.get('right_calls', 0):,} / {n.get('calls', 0):,}) | "
            f"{f2(n.get('recall'))} | {f2(n.get('min_precision'))} | {on} | {f3(c['lo'])} | {hi} |"
        )
    return "\n".join(out)


def cap_table(cal: dict[str, Any], test: dict[str, Any]) -> str:
    """The noise cap per industry, beside the chosen model's test-split PR-AUC against
    the noisy and the true labels."""
    out = [
        "| Industry | Wrong share π | Label noise ρ | Cap on PR-AUC against noisy labels | Test PR-AUC against noisy labels | Against true labels |",
        "|---|---|---|---|---|---|",
    ]
    for name, c in sorted(cal.items()):
        pi, rho = c["expected_wrong_share"], c["label_noise"]
        cap = pi * (1 - rho) / (pi * (1 - rho) + (1 - pi) * rho)
        t = test.get(name, {})
        noisy = t.get("against_noisy_labels", {}).get("pr_auc")
        out.append(
            f"| {name} | {pct1(pi)} | {pct(rho)} | {f3(cap)} | {f3(noisy)} | {f3(t.get('pr_auc'))} |"
        )
    return "\n".join(out)


def curve_table(rows: list[dict[str, Any]]) -> str:
    out = [
        "| Training templates used | Training PR-AUC | Validation PR-AUC | Gap |",
        "|---|---|---|---|",
    ]
    for r in rows:
        gap = (r["train_pr_auc"] or 0) - (r["pr_auc"] or 0)
        out.append(
            f"| {r['fraction']:.0%} | {f3(r['train_pr_auc'])} | {f3(r['pr_auc'])} | {gap:.3f} |"
        )
    return "\n".join(out)


def calibration_table(cal: dict[str, Any], test: dict[str, Any]) -> str:
    out = [
        "| Industry | Expected wrong share | Slope a, intercept b | Out-of-fold Brier, noisy labels | p_clean range | Success below | Wrong from | Leans wrong from | Band on calibration | Band cost (review cost) |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for name, c in cal.items():
        cur = test.get(name, {}).get("currency", "")
        hi = f3(c["hi"]) if c["automatic_wrong"] else "never"
        lo_p, hi_p = c["p_clean_range"]
        out.append(
            f"| {name} | {c['expected_wrong_share']:.1%} | {c['a']:.2f}, {c['b']:.2f} | "
            f"{f3(c['brier_oof_noisy'])} | {lo_p:.4f} to {hi_p:.4f} | {f3(c['lo'])} | {hi} | "
            f"{f2(c['lean'])} | {c['band_share']:.1%} | {money(c['band_cost'], cur, small=True)} "
            f"({money(c['review_cost'], cur, small=True)}) |"
        )
    return "\n".join(out)


def results_table(test: dict[str, Any]) -> str:
    out = [
        "| Industry | Examples (reply templates) | ROC-AUC | PR-AUC at the expected share | Precision of automatic wrong calls (exact interval) | Recall of wrong, automatic | Decided automatically |",
        "|---|---|---|---|---|---|---|",
    ]
    for name, t in test.items():
        i, c = t["intervals"], t["cascade"]
        out.append(
            f"| {name} | {t['examples']:,} ({t['templates']}) | {f3(t['roc_auc'])} ({ci(i['roc_auc'], f3)}) | "
            f"{f3(t['pr_auc'])} ({ci(i['pr_auc'], f3)}) | {f2(c['precision_wrong'])} ({ci(t['precision_wrong_exact']['interval'])}) | "
            f"{f2(c['recall_wrong'])} ({ci(i['recall_wrong'])}) | {pct(c['automatic'])} ({ci(i['automatic'], pct)}) |"
        )
    return "\n".join(out)


def confusion_table(test: dict[str, Any]) -> str:
    out = [
        "| Industry | Successes called wrong | Wrong replies called success | Calls the text-only guard sent to the band |",
        "|---|---|---|---|",
    ]
    for name, t in test.items():
        cm = t["confusion"]
        ok, bad = cm["success"], cm["wrong"]
        out.append(
            f"| {name} | {ok['wrong']} of {ok['success'] + ok['wrong']} | "
            f"{bad['success']} of {bad['success'] + bad['wrong']} | {t['guard_blocked']} |"
        )
    return "\n".join(out)


def money_table(test: dict[str, Any]) -> str:
    out = [
        "| Industry | Misattributed by automatic mistakes, per 1,000 replies at the expected share | 95% interval | With the band's leanings too, per 1,000 |",
        "|---|---|---|---|",
    ]
    for name, t in test.items():
        cur = t["currency"]
        lohi = t["intervals"]["misattributed_per_1000"]
        band = t["cascade"].get("misattributed_with_band_per_1000")
        out.append(
            f"| {name} | {money(t['cascade']['misattributed_per_1000'], cur)} | "
            f"{money(lohi[0], cur) + ' to ' + money(lohi[1], cur) if lohi else 'n/a'} | "
            f"{money(band, cur) if band is not None else 'n/a'} |"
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


def _and(names: list[str]) -> str:
    return names[0] if len(names) == 1 else f"{', '.join(names[:-1])} and {names[-1]}"


def band_section() -> str:
    """The seed's uncertain band (models/judge_band.json) against the committed cache: how
    much the daily batch runs have judged, and what is left for a person."""
    band_path = MODELS / "judge_band.json"
    if not band_path.exists():
        return ""
    from roi_api.services.judge import read_cache

    cache = read_cache(MODELS / "judge_cache.jsonl")
    band = json.loads(band_path.read_text())
    review = {k: v["review_cost"] for k, v in band["summary"].items()}
    rows: dict[str, list[int]] = {}
    weight = cleared = 0.0
    for g in band["groups"]:
        items = g["items"]
        got = sum(
            1 for it in items if (a := cache.get(it["key"])) is not None and a.model in g["models"]
        )
        r = rows.setdefault(g["industry"], [0, 0, 0, 0])
        r[0] += got
        r[1] += len(items)
        r[2] += got == len(items)
        r[3] += 1
        at_risk = sum(it.get("at_risk", 0) for it in items) / review[g["industry"]]
        weight += at_risk
        cleared += at_risk if got == len(items) else 0
    items_done = sum(r[0] for r in rows.values())
    items_all = sum(r[1] for r in rows.values())
    done = sum(r[2] for r in rows.values())
    batches = sum(r[3] for r in rows.values())
    out = [
        f"**The seed's band, judged so far** (`models/judge_band.json` against the cache): "
        f"{items_done:,} of {items_all:,} items in {done} of {batches} batches, "
        f"{cleared / weight:.1%} of the money at risk (each batch's money at stake over the "
        "cost of a person's review). The rest waits for a person.",
        "",
        "| Industry | Items judged | Batches judged |",
        "|---|---|---|",
    ]
    for name, r in sorted(rows.items()):
        out.append(f"| {name} | {r[0]:,} of {r[1]:,} | {r[2]} of {r[3]} |")
    return "\n".join(out)


def judge_section(judge: dict[str, Any]) -> str:
    rows = {n: r for n, r in judge.get("industries", {}).items() if "judge" in r}
    if not rows:
        return (
            "_The judge has not answered any of its evaluation sample yet "
            "(`make judge-day`, then `make evaluate-judge`). Until then the band goes to review._"
        )
    out = [
        "**The judge alone**, against the true labels of its sample, with exact 95% intervals "
        "on items (Clopper-Pearson; F1's from the bounds on precision and recall). Items from "
        "one reply template are correlated, so these intervals are optimistic: the templates "
        "column says how many the sample covers.",
        "",
        "| Industry | Judged (of the sample) | Templates | Accuracy | Wrong: precision | Wrong: recall | Wrong: F1 | Answered by |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for name, r in rows.items():
        j, w = r["judge"], r["judge"]["wrong"]
        by = ", ".join(f"{m} {v['items']}" for m, v in r["by_model"].items())
        out.append(
            f"| {name} | {r['answered']} ({r['sample']}) | {j.get('templates', '')} | "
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
        same = [
            n
            for n, r in cascades.items()
            if abs(
                r["cascade"]["misattributed_per_1000"]
                - r["cascade_without_judge"]["misattributed_per_1000"]
            )
            < 0.005
        ]
        if same:
            out += [
                "",
                f"Money misattributed per 1,000 is the same with and without the judge in "
                f"{_and(same)}: it counts the automatic decisions that were wrong, and the "
                "judge's decisions on the sample added none, so the money it moved from the "
                "band to automatic was all booked right. Its gain shows in the share decided "
                "automatically and the share left for review.",
            ]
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
        "| Industry | Held-out transactions | Automatic wrong calls: right of calls | Precision (Wilson 95%) | Recall | Replies in the band | Band leanings to wrong: right of calls | Rule-made: right of calls | Test split's exact interval | Inside |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for name, m in chain.items():
        k = m.get("checks", {})
        a = k.get("automatic", {})
        b, r = k.get("band", {}), k.get("rule", {})
        out.append(
            f"| {name} | {m['transactions']:,} | {a.get('right', 0):,} of {a.get('calls', 0):,} | "
            f"{f2(a.get('precision'))} ({ci(a.get('interval'))}) | {f2(a.get('recall'))} | "
            f"{pct1(b.get('share'))} of {k.get('classified', 0):,} | "
            f"{b.get('right', 0):,} of {b.get('calls', 0):,} | {r.get('right', 0):,} of {r.get('calls', 0):,} | "
            f"{ci(k.get('test_interval_at_prior'))} | {inside_cell(k.get('inside'))} |"
        )
    return "\n".join(out)


def inside_cell(inside: bool | None) -> str:
    return "n/a (calls off)" if inside is None else ("yes" if inside else "no")


def hard_table(hard: dict[str, Any], per_industry: int = 4) -> str:
    out = [
        "| Industry | Correct-reply template | Split | Replies | Mean p_clean | Adds to EM's count | In the band | Leaning wrong in the band | Called wrong automatically |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for name, rows in sorted(hard.items()):
        for h in rows[:per_industry]:
            out.append(
                f"| {name} | `{h['template']}` | {h['split']} | {h['replies']:,} | "
                f"{h['p_clean']:.3f} | {h['em_excess']:,.0f} | {pct1(h['band'])} | "
                f"{pct1(h['band_leaning_wrong'])} | {pct1(h['called_wrong'])} |"
            )
    return "\n".join(out)


def prior_table(chain: dict[str, Any]) -> str:
    out = [
        "| Industry | Month | Replies the classifier read | Assumed | Estimated by EM (95%) | True share | Held-out templates only: EM (95%) | Their true share |",
        "|---|---|---|---|---|---|---|---|",
    ]

    def est(row: dict[str, Any] | None) -> str:
        if row is None or row.get("estimated") is None:
            return "n/a"
        iv = row.get("interval")
        rng = f" ({iv[0]:.1%} to {iv[1]:.1%})" if iv else ""
        return f"{row['estimated']:.1%}{rng}"

    for name, m in chain.items():
        k = m.get("checks", {})
        held = {r["month"]: r for r in k.get("prior_by_month_held_out", [])}
        for row in k.get("prior_by_month", []):
            h = held.get(row["month"])
            out.append(
                f"| {name} | {row['month']} | {row['replies']:,} | {row['assumed']:.1%} | "
                f"{est(row)} | {row['true_share']:.1%} | {est(h)} | "
                f"{h['true_share']:.1%} |"
                if h
                else f"| {name} | {row['month']} | {row['replies']:,} | {row['assumed']:.1%} | "
                f"{est(row)} | {row['true_share']:.1%} | n/a | n/a |"
            )
    return "\n".join(out)


def old_cal_precision(old: dict[str, Any]) -> str:
    """The first selection's in-sample precision on automatic wrong calls: one value
    if every industry had the same, else the range."""
    vals = sorted(
        {
            round(c["precision_wrong"], 2)
            for c in old.get("calibration", {}).values()
            if c.get("precision_wrong") is not None
        }
    )
    if not vals:
        return "n/a"
    return f"{vals[0]:.2f}" if len(vals) == 1 else f"{vals[0]:.2f} to {vals[-1]:.2f}"


def calls_cell(t: dict[str, Any]) -> str:
    """Precision on automatic wrong calls, or "off" where none are made."""
    prec = t.get("cascade", {}).get("precision_wrong")
    return "off (no automatic wrong calls)" if prec is None else f2(prec)


def old_vs_new(old: dict[str, Any], new: dict[str, Any]) -> str:
    if not old:
        return "(the first selection's report is missing)"
    out = [
        f"| Industry | `{old['chosen']}` PR-AUC | its precision on wrong calls | "
        f"`{new['chosen']}` PR-AUC | its precision on wrong calls |",
        "|---|---|---|---|---|",
    ]
    for name in sorted(new["test"]):
        o, n = old["test"].get(name, {}), new["test"][name]
        out.append(
            f"| {name} | {f3(o.get('pr_auc'))} | {calls_cell(o)} | "
            f"{f3(n['pr_auc'])} | {calls_cell(n)} |"
        )
    return "\n".join(out)


def noise_err(cal: dict[str, Any]) -> str:
    rho = next(iter(cal.values()), {}).get("label_noise", 0.0)
    return f"±{(rho * 150) ** 0.5:.1f}"


def gate_figures() -> dict[str, Any]:
    """The run where the nested check gated the choice (not adopted)."""
    runs = ROOT / "docs" / "measurements" / "step4c" / "runs"
    clf = runs / "fixed-rule-classifier_metrics.json"
    met = runs / "fixed-rule-metrics.json"
    if not clf.exists():
        return dict.fromkeys(
            ("gate_passed", "gate_total", "gate_chosen", "gate_mean", "gate_em_misses"), "n/a"
        )
    g = json.loads(clf.read_text())
    m = json.loads(met.read_text()) if met.exists() else {}
    chosen = next(c for c in g["candidates"] if c["candidate"] == g["chosen"])
    return {
        "gate_passed": sum(bool(c.get("eligible")) for c in g["candidates"]),
        "gate_total": len(g["candidates"]),
        "gate_chosen": g["chosen"],
        "gate_mean": f"{chosen['mean']:.3f}",
        "gate_em_misses": sum(
            bool(v.get("checks", {}).get("em", {}).get("misses")) for v in m.values()
        ),
    }


RUNS = ROOT / "docs" / "measurements" / "step4c" / "runs"


def _figure(path: Path, prefix: str) -> str | None:
    """The value after `prefix` on the first line that starts with it."""
    if not path.exists():
        return None
    for line in path.read_text().splitlines():
        if line.startswith(prefix):
            return line[len(prefix) :].strip().split(";")[0].split(" ")[0]
    return None


def deploy_figures() -> dict[str, str | None]:
    mem = RUNS / "final-deploy-memory.txt"
    plan = ROOT / "docs" / "measurements" / "deploy-free-plan.txt"
    peak = None
    if mem.exists():
        for line in mem.read_text().splitlines():
            if line.startswith("peak while scoring"):
                peak = line.split("):", 1)[1].strip().split(";")[0]

    def secs(v: str | None) -> str | None:
        return f"{float(v.rstrip('s')):.0f} s" if v else None

    return {
        "peak": peak.replace("MiB", " MiB") if peak else None,
        "first_cross": secs(_figure(mem, "ingest chatbot 50 new transactions with text (first):")),
        "first_plain": secs(_figure(plan, "ingest chatbot 50 new transactions with text (first):")),
    }


def cross_left_out(r: dict[str, Any]) -> str:
    d = deploy_figures()
    return (
        "the cross-encoder candidates were left out of this run (`scripts/train.py` takes "
        f"them only with `--cross`): with A+X the deploy image peaked at {d['peak']} of its "
        "512 MiB while scoring new text, over the 450 MB ceiling set for adopting it"
    )


def cross_section(r: dict[str, Any]) -> str:
    """What A+X added in the run that had it (runs/final-*), and why it is not deployed."""
    path = RUNS / "final-classifier_metrics.json"
    if not path.exists():
        return "(the run with the cross-encoder is not recorded)"
    import numpy as np

    g = json.loads(path.read_text())
    rows = {c["candidate"]: c for c in g["candidates"]}
    cross = [n for n, c in rows.items() if c["features"] in ("AX", "D")]
    plain = [
        n for n, c in rows.items() if c["features"] not in ("AX", "D") and c["kind"] != "rules_only"
    ]
    best_x = max(cross, key=lambda n: rows[n]["mean"])
    best_p = max(plain, key=lambda n: rows[n]["mean"])
    d = np.asarray(rows[best_x]["fold_scores"]) - np.asarray(rows[best_p]["fold_scores"])
    gain, se = float(d.mean()), float(d.std(ddof=1) / np.sqrt(len(d)))

    def per_industry(name: str) -> dict[str, float]:
        cells = [f for draw in rows[name]["scores"] for f in draw]
        inds = sorted({k for c in cells for k in c})
        return {i: float(np.mean([c[i] for c in cells if c.get(i) is not None])) for i in inds}

    px, pp = per_industry(best_x), per_industry(best_p)
    table = [
        f"| Industry | CV PR-AUC, `{best_x}` | `{best_p}` | Difference | Test PR-AUC, `{best_x}` | This model ({r['chosen']}) |",
        "|---|---|---|---|---|---|",
    ]
    for i in sorted(px):
        table.append(
            f"| {i} | {px[i]:.3f} | {pp[i]:.3f} | {px[i] - pp[i]:+.3f} | "
            f"{f3(g['test'].get(i, {}).get('pr_auc'))} | {f3(r['test'].get(i, {}).get('pr_auc'))} |"
        )
    dep = deploy_figures()
    return (
        f"A+X is feature set A plus a cross-encoder's score, which reads the request and the "
        f"reply together. In the run that had it (`runs/final-*`), the rule chose "
        f"`{g['chosen']}`: its best beat the best candidate without a cross-encoder "
        f"(`{best_p}`) by {gain:+.4f} ± {se:.4f} in cross-validation against the true labels, "
        f"most of it in {max(px, key=lambda i: px[i] - pp[i])}.\n\n" + "\n".join(table) + "\n\n"
        f"It is not deployed. On the deploy image (`docker run -m 512m --cpus 0.1`), scoring "
        f"new text with it peaked at {dep['peak']} of 512 MiB, over the 450 MB ceiling set "
        f"before the run for adopting it, and the first batch of 50 new transactions took "
        f"{dep['first_cross']} against {dep['first_plain']} without it. The free instance "
        f"sleeps when nobody uses it, so a reviewer typically meets that cold path. "
        f"`scripts/train.py --cross` puts the cross-encoder candidates back."
    )


def main() -> None:
    r = load("classifier_metrics.json")
    judge = load("judge_metrics.json")
    chain = load("metrics.json")
    parity = load("embedding_parity.json")
    hard = load("hard_templates.json")
    old_path = (
        ROOT / "docs" / "measurements" / "step4c" / "runs" / "C-chosen-classifier_metrics.json"
    )
    old = json.loads(old_path.read_text()) if old_path.exists() else {}
    test, cal = r["test"], r["calibration"]
    corpus = r["corpus"]
    total = {s: sum(c[s] for c in corpus.values()) for s in ("train", "calibration", "test")}
    chosen = next(c for c in r["candidates"] if c["candidate"] == r["chosen"])
    reliability_of = max(test, key=lambda n: test[n]["examples"])
    scale = next(iter(chain.values()), {}).get("scale")
    text = TEMPLATE.format(
        version=r["version"],
        hash=r["hash"],
        chosen=f"{kind_name(chosen['kind']).lower()} on feature set {chosen['features']} ({setting(chosen)})",
        best=r["best_by_mean"],
        cross_note=r.get("cross_encoder") or cross_left_out(r),
        n_candidates=len(r["candidates"]),
        folds=chosen["folds"],
        industries=len(test),
        train=total["train"],
        cal=total["calibration"],
        test=total["test"],
        seconds=r["seconds"],
        tmin=min(t["templates"] for t in test.values()),
        tmax=max(t["templates"] for t in test.values()),
        candidates=candidates_table(r["candidates"], r["chosen"]),
        old_chosen=old["chosen"] if old else "n/a",
        old_cal_precision=old_cal_precision(old),
        old_hospital_precision=f2(
            old["test"].get("hospital_admin", {}).get("cascade", {}).get("precision_wrong")
        )
        if old
        else "n/a",
        old_vs_new=old_vs_new(old, r),
        old_candidates=candidates_table(old["candidates"], old["chosen"]) if old else "n/a",
        cap_table=cap_table(cal, test),
        cross_section=cross_section(r),
        switch_table=switch_table(cal, test),
        noise_err=noise_err(cal),
        **gate_figures(),
        curve=curve_table(r["learning_curve"]),
        calibration=calibration_table(cal, test),
        results=results_table(test),
        confusion=confusion_table(test),
        money=money_table(test),
        reliability_of=reliability_of,
        reliability=reliability_table(test[reliability_of]["reliability"]),
        judge=judge_section(judge),
        band=band_section(),
        judge_model=judge.get("model") or "the first model in each config",
        chain=chain_table(chain),
        prior=prior_table(chain),
        hard=hard_table(hard) if hard else "(no report yet: run scripts/evaluate.py)",
        scale=scale if scale is not None else "n/a",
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
2. **The calibrated classifier** gives p', the chance in normal traffic that the reply
   is wrong. It calls it wrong at or above an upper threshold and success below a
   lower one, both set per industry from that industry's money and its expected share
   of wrong replies (below).
3. **The LLM judge** reads the band between the thresholds: the request, the reply and
   the journey's policy from config. If it agrees with the classifier's leaning, it
   decides; if not, the transaction goes to review.
4. **A person** decides what is left in the review queue. Every label re-scores the
   transaction's ROI and joins the next training run (`scripts/train.py --with-reviews`).

## Training data

A labelled corpus is generated from each text industry's own templates
(`roi_engine/ml/corpus.py`), separate from the demo data. The demo is a realistic mix,
with few wrong replies, while a classifier needs both classes in quantity.

- **Size:** 3,000 examples per industry, half success and half wrong. Across the
  {industries} text industries that is {train:,} training, {cal:,} calibration and
  {test:,} test examples.
- **Success:** a question with its own answer, from index-aligned pools, with every
  specific of the question honoured (the day, the doctor, the channel). The judge's
  disagreements were read before its labels were trusted, and the templates it caught
  out were fixed (DECISIONS.md, step 2b).
- **Wrong:** whatever the config's labelled wrong recipes reply with: an off-topic reply
  or a generic pointer elsewhere, or (where a config writes one) a reply written for
  another transaction type, intent confusion, with its own order number or name.
- **Mix:** both classes are drawn by each recipe's weight in traffic (the type's share
  times the recipe's weight within it), so every kind of reply is as common in the
  corpus as in traffic, within its class. Until step 4c the corpus drew another type's
  answer for half of all wrong examples, a kind of reply traffic never produced.
- **Noise:** requests are retyped, replies are paraphrased, and 4% of labels are
  flipped, as real labels are.
- **Behaviour after the reply** (rephrasing, asking for a person, an unhappy reply, a
  repeat contact) is drawn from the recipe's own distributions, so it correlates with
  the label without settling it.
- **Splits by template, frozen:** templates are cut 60/20/20 into train, calibration and
  test by a stable hash; each training template also has one of 5 folds. Every
  example has its own random stream, and the test split's fingerprint is recorded in
  `models/test_split.json`, so a change elsewhere can never move it.

## Features

All are named in each config's `classification.ml.features`. Five sets were compared:

- **A:** the cosine similarity of the MiniLM embeddings of the request (the first turn)
  and the reply, four behaviour columns (0 to 1) and the industry, one-hot.
- **A+X** (`AX`): A plus the relevance score of a cross-encoder
  (`Xenova/ms-marco-MiniLM-L-6-v2` on ONNX Runtime), which reads the request and the
  reply together, so a correct reply worded far from its question can still score as
  relevant. One more column, standardised with the rest.
- **B:** A plus |u - v| and u * v, the matching features of InferSent (Conneau et al.
  2017), which let a model see which directions of meaning the two texts share.
- **C:** B plus the raw embeddings u and v.
- **D:** B plus the same cross-encoder score.

MiniLM runs on ONNX Runtime (fastembed). On {parity_n:,} demo texts, its vectors match
the PyTorch ones with a lowest cosine of {parity_min}, and the similarity of 5,000
pairs differs by at most {parity_gap} (`scripts/check_embedding_parity.py`).

## Choosing the model

Every candidate (L2 logistic regression at three strengths and two regularised
gradient-boosting settings, on each feature set, with behaviour rules as a reference)
was fitted on the noisy labels and scored on the **training split only**: the training
split drawn 3 times, each cut by the same 5 template folds.

- **Against the true labels.** Each fold is scored against the true labels, the
  audited labels the thresholds and the test split already use (see below for why not
  the noisy ones). The noisy-label scores are kept beside them for the record.
- **Per industry, then averaged.** In each fold, PR-AUC (wrong as the positive class)
  is computed for each industry separately, at that industry's expected wrong share,
  and the fold's score is the mean over industries. Deployment never ranks one
  industry's replies against another's: each industry has its own calibrator and
  thresholds.
- **Standard error over the 5 folds.** The 3 draws share each fold's held-out
  templates, so their scores are not independent: they are averaged within the fold,
  and differences are paired over the {folds} fold means, with the K-fold standard
  error sd / sqrt({folds}) (ESL section 7.10).

The **one-standard-error rule** (Hastie, Tibshirani and Friedman, *The Elements of
Statistical Learning*, section 7.10) runs over every candidate (behaviour rules are
never chosen) and takes the simplest whose paired difference from the best is within
one standard error of that difference (a ratio of 1 or less). Simplest means feature
set A before A+X, B, D and C; logistic regression before boosting; stronger
regularisation, fewer leaves and fewer iterations first. A cross-encoder (A+X or D)
must also beat the best candidate without one by more than one standard error, because
it costs memory and time at scoring; here {cross_note}.

The best by mean is `{best}`, and the rule chose **{chosen}**. The nested precision
columns are the check below, computed for every candidate for the record; it does not
take part in the choice.

{candidates}

The gap column is the training PR-AUC minus the validation PR-AUC: a large gap means
a candidate fits the templates it has seen better than new ones.

**Learning curve** (the chosen model, the first draw's folds, a growing share of
training templates):

{curve}

### The cross-encoder (A+X): measured, not deployed

{cross_section}

### Why against the true labels

At an industry's wrong share π, symmetric label noise ρ caps PR-AUC against the noisy
labels. Among the truly wrong replies a perfect ranker puts first, a share ρ carry a
success label, and at a low share they outweigh the rest, so precision there is at most

π(1 − ρ) / (π(1 − ρ) + (1 − π) ρ)

and PR-AUC sits near that cap whatever the ranking does at the top (the cap moves with a
sample's own flip rate, which varies around ρ: a test split with fewer flipped wrong
replies lifts it). Precision at π depends on the false calls at the top, and under the
cap the metric barely sees them. The chosen model on the test split:

{cap_table}

Why not a noise-corrected estimate instead: correcting for noise means subtracting the
expected number of flipped labels among the top-ranked replies, and that count has a
standard error of about √(ρ × TP) false calls ({noise_err} at 150 right calls and the
corpus's noise). At a 1.2% share, precision turns on single false calls, so the
correction's own error is larger than the differences it would have to rank.

### Automatic wrong calls, per industry

Thresholds chosen on a pool do not always hold on wording the pool never saw. The
**nested precision check** measures it: for each training fold, the calibrator and
thresholds are fitted as training fits them on the other folds' out-of-fold scores,
then applied to the fold, and the automatic wrong calls are pooled over the folds and
the draws, weighted to the expected share. It is not part of the choice. For the chosen
model it is the switch: where its nested precision is below the minimum, that industry
makes **no automatic wrong calls** (every reply that leans wrong goes to the judge or a
person) and lo is re-chosen for that, so it stays cost-optimal; where it passes, the
thresholds chosen on the full pool stand. The text-only guard is left out of the check.

{switch_table}

## The first Step 4c selection, and why the rule changed

The first Step 4c selection picked `{old_chosen}`. Its own checks passed: thresholds
are chosen to reach the 0.8 minimum precision on the same scores they are checked on,
so precision on automatic wrong calls read {old_cal_precision} in every industry for
every candidate, and could not fail. The held-out test split then showed it failing
hospital_admin: precision on automatic wrong calls {old_hospital_precision}. On the
test split, PR-AUC at the expected share, per industry:

{old_vs_new}

The cause was the rule, not the candidate. It scored one PR-AUC over all industries'
examples together, which rewards ranking one industry's replies against another's,
something deployment never does; it took the standard error over 15 draw-and-fold
scores that share their held-out templates, which understates it; and its precision
check could not fail. Scored against the noisy labels, it also could not see the
difference at the top of the ranking (above). We fixed the rule and accepted what it
chose, rather than overriding the choice.

A first fix made the nested precision check a gate on the choice, with an industry
without automatic wrong calls counting as a pass. Only {gate_passed} of
{gate_total} candidates passed it, and the rule chose `{gate_chosen}` (PR-AUC
{gate_mean} against the noisy labels), which passed by making no automatic wrong calls
at all; on simulated traffic EM then missed the true share in {gate_em_misses} of 4
industries (`runs/fixed-rule-*`). It was not adopted: the check became the per-industry
switch instead. The first selection, as it was scored then
(`docs/measurements/step4c/runs/C-chosen-classifier_metrics.json`):

{old_candidates}

## Calibration, the prior and thresholds

**Cross-fitted.** Calibration and thresholds are fitted per industry on a pool of
scores that no model trained on the scored template produced: out-of-fold scores on
the training split (a copy of the chosen model fitted without each of the 5 template
folds scores that fold) plus the final model's scores on the calibration split. That
is 80% of the templates instead of the calibration split's 20%. It matters because
the hard cases are templates, not examples: a correct reply worded far from its
question (chatbot's "The rider has {{order}} and is three stops away from you" for "My
order says out for delivery since morning") is one template in sixteen, and with about
three templates per pool in the calibration split the calibrator often never sees one.
It then underrates how many correct replies score high, and the monthly estimate of
the wrong share comes out too high (step 4c in DECISIONS.md). The test split stays
untouched.

**Calibration, with the label noise inside it.** The classifier learns from a balanced
corpus with 4% of labels flipped, so a plain calibrator would learn the noisy label's
probability, which can never pass 1 - 0.04, and undoing the noise afterwards maps a
whole range of scores onto exactly 0 or 1. Instead, per industry on that pool, the
calibrator models the noisy label directly: P(noisy label wrong | s) =
rho + (1 - 2 rho) sigmoid(a s + b), with s the score's logit and a and b fitted by
maximum likelihood (forward loss correction: Natarajan et al. 2013; Patrini et al.
2017), with a light penalty on the slope. Its output, p_clean = sigmoid(a s + b), is the
clean probability, and it approaches 0 and 1 without reaching them.

**Shift to the expected wrong share** pi (`classification.ml.expected_wrong_share`, a
business assumption set from each simulation's mix): p' = pi p_clean / (pi p_clean +
(1 - pi)(1 - p_clean)) (Saerens, Latinne and Decaestecker 2002).

p' is what the receipt, Review and the thresholds use. The text-only twin gets the same
corrections.

**Thresholds** minimise expected cost on the pool's out-of-fold p', against its true
labels, with every example
reweighted to pi (wrong ones by pi / 0.5, successes by (1 - pi) / 0.5). Calling a good
reply wrong costs the swing between its value and the wrong penalty; missing a wrong
one costs that plus the penalty; the band costs `band_cost`: the judge's price per item
plus the share it passes on to a person times `review_cost`. That share is set at 0.25
until the judge evaluation measures it (DECISIONS.md, step 4b). Precision on automatic
wrong calls must reach `min_precision` at pi too; if no threshold does, nothing is
called wrong automatically. The search runs over the scores' quantiles, because at a
low pi the useful thresholds crowd near 0. In the band the classifier **leans wrong**
when p' times the cost of a miss is at least (1 - p') times the cost of a false call.

**True labels across 80% of the templates are a property of the synthetic corpus.** Here
the thresholds read the label each example was written to have, on every training and
calibration template. A real deployment has no such labels: it would set the
thresholds on an audited sample, a few hundred replies a person has labelled, drawn
across templates, and re-check them as the sample grows.

{calibration}

**Behaviour never decides alone.** A text-only twin of the model (no behaviour columns)
must point the same way for an automatic call: at 0.5 or more for a wrong call, below
0.5 for a success. It is read at the balanced prior, because the question is which way
the text points, not how likely a wrong reply is in traffic. Otherwise the transaction
goes to the band, and its provisional outcome (which the money books until the judge
or a person decides) leans the way the text points, not by p'.

## Results on held-out templates, at the expected share

Scored once, at the end, on the test split, against each example's true label, with
every figure weighted to the industry's expected wrong share. ROC-AUC does not depend
on that share; precision, PR-AUC and money do. The 95% intervals come from a cluster
bootstrap that resamples reply templates (1,000 resamples). With {tmin} to {tmax} test
reply templates per industry the intervals are wide, and they say so.

{results}

{confusion}

The precision interval is exact (Clopper-Pearson intervals for the true- and
false-positive rates, carried to precision at the expected share), because a
percentile bootstrap cannot move off 1.00 when no success is called wrong: with 300
test successes and none called wrong, the false-positive rate could still be about 1%,
which at a share of 1 to 7% wrong is a real loss of precision.

**Money misattributed.** Each automatic mistake books a success's value as a penalty, or
the reverse. A reply in the band is booked provisionally the way the classifier leans
until the judge or a person decides, so the last column also counts the leanings'
mistakes: money booked wrong before anyone looks. Switching automatic calls off lowers
the first figure but moves those replies into the band, where the second still counts
them.

{money}

**Reliability** for {reliability_of}, at the expected share: p' against the share
actually wrong.

{reliability}

## Monitoring the wrong share

The expected wrong share is an assumption, so each month the engine estimates it from
the replies it scored, by EM (Saerens, Latinne and Decaestecker 2002; with a calibrated
classifier, as Alexandari, Kundaje and Shrikumar 2020 recommend): re-weight every
reply's p_clean to the current estimate, take the mean, and repeat until it settles.
Each estimate has a 95% interval from the Fisher information of the mixture likelihood.
Review shows the estimate and its interval next to the assumption, and warns only when
the assumption lies more than 2 points outside the interval. On simulated traffic,
against the share the simulator wrote:

{prior}

**The hardest correct replies.** EM is only as good as the calibrator's picture of how
correct replies score. These are the correct-reply templates that add most to its
count of wrong replies, over all of the simulated traffic (every split), with how often
each goes to the band or is called wrong (`models/hard_templates.json`, from
`scripts/evaluate.py`):

{hard}

## The LLM judge

The judge (`roi_api/services/judge.py`) works as follows:
- **Asking:** two places call a model, both on the free tier: `scripts/judge_day.py`,
  once a day, for the evaluation sample and the seed's band; and the API's live judge
  worker (`roi_api/services/judge_live.py`), only with `JUDGE_LIVE` on and a key at run
  time, for band items that arrive while it runs (batches of up to 5, a reserve of 3,
  at most 20 an hour, backing off after a failure).
  A request carries up to `batch_size` items (15) from one journey, so one policy, and names the
  config's free models as fallbacks ({judge_model} first), at temperature 0, with
  reasoning at low effort and a strict JSON schema for
  `{{verdicts: [{{id, label, confidence, reason}}]}}`. Every id must come back once;
  a malformed batch is asked once more.
- **Budget:** before every request the day's free-model count is read from OpenRouter,
  and asking stops at `JUDGE_DAILY_REQUESTS` used or 3 left. Requests are 20 seconds
  apart.
- **Cache:** answers are kept by a hash of the prompt version, policy, request and
  reply, with the model that gave each one; only answers from a model the config still
  lists count. The seed and the image read only the committed cache; the API reads it
  and the verdicts its live worker bought (the `judge_verdicts` table).
- **Not cached:** the rest of the band goes to review.

On its sample of the frozen test split (`models/judge_sample.json`: 120 items per
industry, stratified by journey and true label):

{judge}

{band}

## The whole chain on simulated traffic

`scripts/evaluate.py` generates the demo traffic at scale {scale} and scores it with
rules, loop detection and the classifier, against the outcome each recipe was written
to produce. The held-out transactions are those whose reply came from a test template,
plus a stable quarter of those with no reply text. Its precision on wrong replies is
checked against the test split's interval at the expected share: inside it, the
correction from the corpus to traffic holds. Wrong calls are split by how they were made:
automatically by the classifier (the part the check is about), as a leaning in the band
that waits for the judge or a person, or by a rule. Traffic is already at its own share of
wrong replies, so its precision needs no weights; its interval is Wilson's.

{chain}

## Retraining from people's labels

Every review label is stored with the reply it judged. `scripts/train.py
--with-reviews` reads them from the database and adds each to the training split as
its own group, so cross-validation never splits one person's label across folds. The
model version is the learner and feature set followed by a hash of everything fitted
(the model, its twin, and each industry's calibrator and thresholds), so any retrain
that changes the model changes the version; results scored afterwards record it and
the file's hash.

## Limits

- The corpus is synthetic: it is as varied as the templates, and the test split has
  {tmin} to {tmax} reply templates per industry. Real labelled conversations would
  replace it, with the same splits and the same report.
- The expected wrong share is an assumption per industry; the monitoring above is how
  it would be kept honest in production.
- The band's cost assumes a quarter of it reaches a person; the judge evaluation will
  measure that share, and the next config versions should use it.

## Reproduce

```
uv run python scripts/train.py              # corpus, model choice, calibration, thresholds, test
uv run python scripts/evaluate.py           # the whole chain on simulated traffic, scale 1
make judge-day                              # once a day: free-tier verdicts into the cache
uv run python scripts/evaluate_judge.py     # the judge on its sample, from the cache (no key)
uv run python scripts/ml_report.py          # this page
```

Training took {seconds} seconds on a laptop.
"""


if __name__ == "__main__":
    main()
