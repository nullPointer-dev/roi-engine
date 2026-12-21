"""The wrong classifier: corpus, splits, calibration, thresholds, the guard, training
and evaluation. A made-up industry and a hashed bag-of-words encoder stand in for the
shipped configs and MiniLM, so these run anywhere in a few seconds."""

from __future__ import annotations

import hashlib
from collections import Counter
from types import SimpleNamespace

import numpy as np
import pytest

from roi_engine.compiled import compile_config
from roi_engine.ml import training
from roi_engine.ml.corpus import (
    FOLDS,
    Example,
    fingerprint,
    folds_of,
    generate,
    splits_of,
    template_splits,
)
from roi_engine.ml.evaluation import (
    bootstrap,
    cascade,
    decisions,
    leanings,
    per_class,
    pr_auc,
    reliability,
)
from roi_engine.ml.model import (
    Candidate,
    IndustryModel,
    ModelClassifier,
    Thresholds,
    WrongModel,
    choose_thresholds,
    costs_of,
    embedding_matrix,
    make_rows,
)
from roi_engine.models import ModelStamp, Outcome
from tests.conftest import config_from_yaml

QUESTIONS = [f"where is my parcel number {i} today" for i in range(10)]
ANSWERS = [f"your parcel {i} arrives on friday by the courier" for i in range(10)]
OTHER_Q = [f"how do i reset my login password {i}" for i in range(8)]
OTHER_A = [f"the password reset link {i} is in your email" for i in range(8)]
OFF = [f"our shop is open on sunday from ten variant {i}" for i in range(12)]


def pool(items: list[str]) -> str:
    return "\n" + "\n".join(f"      - {t}" for t in items)


YAML = f"""
version: 1
effective_from: 2026-01-01
currency: USD
transaction_types: [track, login]
signals: {{merge: {{status: last}}, ml_text: reply}}
lifecycle: {{terminal_when: {{field: status, op: eq, value: done}}}}
classification:
  rules: [{{id: answered, outcome: success, when: {{field: reply, op: exists}}, verify_with_ml: true}}]
  ml:
    wrong_classifier: sklearn
    features: {{request: asked, behaviour: {{negative: upset, recontacted: again}}}}
    review_cost: 1
    corpus: {{size: 600, label_noise: 0.04}}
cost_drivers: [{{name: c, category: infra, type: fixed, amount: 1}}]
value_rules:
  - {{type: "*", outcome: success, value: 10}}
  - {{type: "*", outcome: wrong, value: -5}}
simulation:
  daily_volume: 10
  channels: {{chat: 1}}
  types:
    track:
      share: 0.6
      recipes:
        ok: {{weight: 9, turns: {{pool: q_track}}, signals: {{reply: {{text: a_track}}, upset: {{chance: 0.05}}, again: {{chance: 0.1}}}}, label: success}}
        bad: {{weight: 1, turns: {{pool: q_track}}, signals: {{reply: {{text: offtopic}}, upset: {{chance: 0.5}}, again: {{chance: 0.4}}}}, label: wrong}}
        confused: {{weight: 1, turns: {{pool: q_track}}, signals: {{reply: {{text: a_login}}, upset: {{chance: 0.5}}, again: {{chance: 0.4}}}}, label: wrong}}
    login:
      share: 0.4
      recipes:
        ok: {{weight: 9, turns: {{pool: q_login}}, signals: {{reply: {{text: a_login}}, upset: {{chance: 0.05}}}}, label: success}}
  texts:
    q_track:{pool(QUESTIONS)}
    a_track:{pool(ANSWERS)}
    q_login:{pool(OTHER_Q)}
    a_login:{pool(OTHER_A)}
    offtopic:{pool(OFF)}
"""


def encode(texts: list[str]) -> np.ndarray:
    """Hashed bag of words, unit length: related texts are close, as with embeddings."""
    out = np.zeros((len(texts), 64), dtype=np.float32)
    for i, t in enumerate(texts):
        for w in t.lower().split():
            out[i, int(hashlib.md5(w.encode()).hexdigest(), 16) % 64] += 1
    norms = np.linalg.norm(out, axis=1, keepdims=True)
    return out / np.where(norms == 0, 1, norms)


@pytest.fixture(scope="module")
def made_up():
    rc = config_from_yaml(YAML, "parcels")
    return rc.config, generate("parcels", rc.config, compile_config(rc))


# ---------------------------------------------------------------- corpus


def test_splits_cut_every_pool_by_rank():
    for n in (5, 8, 12, 30):
        where = splits_of("x", "pool", n)
        assert where == splits_of("x", "pool", n)  # stable
        counts = Counter(where)
        assert counts["calibration"] >= 1 and counts["test"] >= 1
        assert counts["train"] == round(n * 0.6)


def test_an_answer_is_held_out_with_its_question(made_up):
    """Traffic checks ask whether a reply's template is held out; an index-aligned
    answer pool takes its question's split, so they must not hash the answer pool."""
    cfg, ex = made_up
    where = template_splits("parcels", cfg)
    assert where["a_track#3"] == splits_of("parcels", "q_track", len(QUESTIONS))[3]
    assert where["offtopic#2"] == splits_of("parcels", "offtopic", len(OFF))[2]
    for e in ex:
        assert where[e.reply_template] == e.split


def test_the_corpus_is_balanced_noisy_and_split_by_template(made_up):
    _, ex = made_up
    assert len(ex) == 600
    assert Counter(e.true_label for e in ex) == {"success": 300, "wrong": 300}
    flipped = sum(e.label != e.true_label for e in ex) / len(ex)
    assert 0.01 < flipped < 0.08  # about 4% label noise
    # no template, request or reply, appears in two splits
    seen: dict[str, set[str]] = {}
    for e in ex:
        seen.setdefault(e.request_template, set()).add(e.split)
        seen.setdefault(e.reply_template, set()).add(e.split)
    assert all(len(s) == 1 for s in seen.values())
    assert {e.split for e in ex} == {"train", "calibration", "test"}
    # wrong replies: only what the wrong recipes reply with (off-topic, and the other
    # type's answer), each about as often as its weight makes it in traffic (1 and 1)
    wrong_pools = Counter(e.reply_template.split("#")[0] for e in ex if e.true_label == "wrong")
    assert set(wrong_pools) == {"offtopic", "a_login"}
    assert 0.4 < wrong_pools["a_login"] / wrong_pools.total() < 0.6
    # successes by type in traffic's proportions: 0.6 x 9/11 against 0.4 x 9/9
    ok_types = Counter(e.transaction_type for e in ex if e.true_label == "success")
    assert abs(ok_types["track"] / ok_types.total() - 0.6 * 9 / 11 / (0.6 * 9 / 11 + 0.4)) < 0.07
    # never this type's own answers as a wrong reply: within a type they are interchangeable
    assert not any(
        e.true_label == "wrong" and e.reply_template.startswith(f"a_{e.transaction_type}#")
        for e in ex
    )
    # a success answers its own question: aligned pools, one value per placeholder
    ok = [e for e in ex if e.true_label == "success" and e.transaction_type == "track"]
    assert all(e.request_template.split("#")[1] == e.reply_template.split("#")[1] for e in ok)
    # behaviour correlates with the label, from the recipes' own distributions
    upset = {
        lab: np.mean([e.behaviour["negative"] for e in ex if e.true_label == lab])
        for lab in ("success", "wrong")
    }
    assert upset["wrong"] > upset["success"] + 0.2
    # the money at stake comes from the config's value rules
    assert {(e.value_success, e.value_wrong) for e in ex} == {(10.0, -5.0)}


def test_each_split_has_a_fixed_count_and_training_has_template_folds(made_up):
    _, ex = made_up
    assert Counter(e.split for e in ex) == {"train": 360, "calibration": 120, "test": 120}
    train = [e for e in ex if e.split == "train"]
    assert Counter(e.fold for e in train) == dict.fromkeys(range(FOLDS), 72)
    assert all(e.fold is None for e in ex if e.split != "train")
    # a template belongs to one fold, and an example's request and reply share it
    fold_of: dict[str, set[int | None]] = {}
    for e in train:
        fold_of.setdefault(e.request_template, set()).add(e.fold)
        fold_of.setdefault(e.reply_template, set()).add(e.fold)
    assert all(len(f) == 1 for f in fold_of.values())


def test_folds_deal_every_training_template_and_nothing_else():
    for n in (8, 12, 30):
        where, folds = splits_of("x", "pool", n), folds_of("x", "pool", n)
        assert all((f is None) == (w != "train") for w, f in zip(where, folds, strict=True))
        dealt = Counter(f for f in folds if f is not None)
        assert max(dealt.values()) - min(dealt.values()) <= 1


def test_changing_the_training_templates_leaves_the_test_split_alone(made_up):
    _, ex = made_up
    test = [e for e in ex if e.split == "test"]
    # rewrite every training template of the off-topic pool: training changes, test does not
    where = splits_of("parcels", "offtopic", len(OFF))
    edited = [t if where[i] != "train" else f"{t} and more" for i, t in enumerate(OFF)]
    rc = config_from_yaml(YAML.replace(pool(OFF), pool(edited)), "parcels")
    again = generate("parcels", rc.config, compile_config(rc))
    assert fingerprint([e for e in again if e.split == "test"]) == fingerprint(test)
    train = [e.reply for e in ex if e.split == "train"]
    assert [e.reply for e in again if e.split == "train"] != train


def test_a_reply_written_for_another_type_names_other_values():
    import re

    yaml = (
        YAML.replace("where is my parcel number", "where is parcel {order} number")
        .replace("the password reset link", "the reset link for {order}")
        .replace("  texts:\n", "  fills: {order: [A1, B2, C3, D4, E5, F6]}\n  texts:\n")
    )
    rc = config_from_yaml(yaml, "parcels")
    ex = generate("parcels", rc.config, compile_config(rc))
    other = [
        e for e in ex if e.reply_template.startswith("a_login#") and e.transaction_type == "track"
    ]
    same = [
        e
        for e in other
        if re.search(r"[A-F]\d", e.request.upper()).group(0)
        == re.search(r"[A-F]\d", e.reply.upper()).group(0)
    ]
    assert other and len(same) / len(other) < 0.4  # about 1 in 6 by chance, never always


# ---------------------------------------------------------------- calibration and thresholds


def test_the_noise_aware_calibrator_recovers_the_clean_probability_and_never_saturates():
    from roi_engine.ml.model import fit_calibrator

    rng = np.random.default_rng(0)
    n, rho = 6000, 0.04
    s = rng.normal(0, 2.5, n)
    clean = 1 / (1 + np.exp(-s))
    true = (rng.uniform(size=n) < clean).astype(int)
    noisy = np.where(rng.uniform(size=n) < rho, 1 - true, true)  # 4% flipped
    raw = 1 / (1 + np.exp(-s))  # the model's score, whose logit is s
    cal = fit_calibrator(raw, noisy, "noisy_platt", rho)
    assert cal.clean and cal.fitted[0] == pytest.approx(1.0, abs=0.15)
    grid = np.array([0.001, 0.2, 0.5, 0.8, 0.999])
    got = cal(grid)
    assert got == pytest.approx(grid, abs=0.06)  # the clean probability, not the noisy one
    # a plain fit to the noisy labels would cap near 1 - rho; this one goes past it,
    # but never reaches 0 or 1, so the prior shift can still move every reply
    assert got[-1] > 1 - rho and got.min() > 0 and got.max() < 1


def test_shift_undoes_label_noise_then_moves_to_the_prior():
    from roi_engine.ml.model import shift, unshift

    # with 4% of labels flipped, the most certain case calibrates to 0.96: it is certain
    assert shift(np.array([0.96, 0.04, 0.5]), 0.04, None).tolist() == pytest.approx([1, 0, 0.5])
    # a balanced 0.5 means the prior itself once the prior is applied
    assert shift(np.array([0.5]), 0.04, 0.05)[0] == pytest.approx(0.05)
    # Bayes: 0.9 at a balanced prior is 0.9*0.05 / (0.9*0.05 + 0.1*0.95) at 5%
    assert shift(np.array([0.9]), 0.0, 0.05)[0] == pytest.approx(0.045 / (0.045 + 0.095))
    # monitoring inverts the prior step
    p = np.array([0.02, 0.3, 0.8])
    assert unshift(shift(p, 0.0, 0.05), 0.05) == pytest.approx(p)


def test_thresholds_are_weighted_to_the_prior_and_may_call_nothing_wrong():
    rng = np.random.default_rng(2)
    y = rng.integers(0, 2, 2000)
    p = np.clip(np.where(y == 1, rng.uniform(0.3, 1, 2000), rng.uniform(0, 0.7, 2000)), 0, 1)
    ok, bad = np.full(2000, 10.0), np.full(2000, -5.0)
    cost = costs_of(ok, bad, review_cost=1.0)
    balanced = choose_thresholds(p, y, cost, min_precision=0.8, prior=None)
    rare = choose_thresholds(p, y, cost, min_precision=0.8, prior=0.02)
    # at a 2% prior the same scores are far less precise, so wrong calls need more
    assert rare.hi >= balanced.hi
    if rare.automatic_wrong:
        w = np.where(y == 1, 0.02 / y.mean(), 0.98 / (1 - y.mean()))
        called = p >= rare.hi
        assert (w[called & (y == 1)].sum() / w[called].sum()) >= 0.8
    # scores that never separate: no threshold reaches the precision, so none is used
    flat = choose_thresholds(np.full(2000, 0.5), y, cost, min_precision=0.9, prior=0.05)
    assert not flat.automatic_wrong
    # the leaning follows the money: missing a wrong reply (15 + 5) costs more than a
    # false wrong call (15), so the classifier leans wrong from below one half
    assert balanced.lean == pytest.approx(15 / (15 + 20))


def test_the_one_standard_error_rule_takes_the_simplest_close_candidate():
    from roi_engine.ml.training import one_se_choice

    ind = ["x"]
    simple = Candidate("lr", {"C": 0.01}, industries=ind, features="A")
    rich = Candidate("gbm", {"max_leaf_nodes": 15, "max_iter": 200}, industries=ind, features="C")
    cross = Candidate("lr", {"C": 0.1}, industries=ind, features="D")
    # one score per template fold (the draws already averaged within it); the swing is
    # the fold-to-fold noise, sd 0.02, so the K-fold SE of a difference is 0.02 / sqrt 5
    base = np.linspace(0.86, 0.94, 5)
    swing = np.array([0.02, -0.02, 0.02, -0.02, 0.0])
    scores = {
        simple.name: list(base - 0.002 + swing),  # behind by 0.005, within one SE
        rich.name: list(base + 0.003),  # the best without a cross-encoder
        cross.name: list(base + 0.004 + swing),  # better still, but only by noise
    }
    chosen, stats, note = one_se_choice(scores, [simple, rich, cross])
    gap = stats[simple.name]
    assert gap["diff_se"] == pytest.approx(float(np.std(swing, ddof=1) / np.sqrt(5)))
    assert 0 < gap["diff_from_best"] <= gap["diff_se"]  # behind the best, within one SE
    assert chosen.name == simple.name  # so the simplest is chosen
    assert note is not None and "set aside" in note  # D did not clear one SE
    assert stats[rich.name]["diff_from_best"] == 0.0
    # a clear winner is kept even though it is more complex
    scores[rich.name] = list(base + 0.05)
    chosen2, _, _ = one_se_choice(scores, [simple, rich, cross])
    assert chosen2.name == rich.name
    # A+X (A with the cross-encoder's score) is held to the same bar, and kept when it
    # clears it: it is simpler than any B, C or D candidate
    ax = Candidate("lr", {"C": 1.0}, industries=ind, features="AX")
    assert ax.needs_cross and simple.simplicity() < ax.simplicity() < rich.simplicity()
    scores[ax.name] = list(base + 0.09 + swing / 4)
    chosen3, _, note3 = one_se_choice(scores, [simple, rich, cross, ax])
    assert chosen3.name == ax.name and note3 is not None and "kept" in note3


def _ex(industry: str, label: str, template: str) -> SimpleNamespace:
    return SimpleNamespace(
        industry=industry,
        true_label=label,
        reply_template=template,
        value_success=1.0,
        value_wrong=-5.0,
    )


def test_pr_auc_is_scored_per_industry_then_averaged():
    from roi_engine.ml.training import _mean_of, _per_industry

    # each industry is ranked perfectly within itself, but a's correct replies outscore
    # b's wrong ones: one PR-AUC over both would punish a ranking deployment never makes
    ex = [_ex("a", "wrong", "w")] * 10 + [_ex("a", "success", "s")] * 10
    ex += [_ex("b", "wrong", "w")] * 10 + [_ex("b", "success", "s")] * 10
    y = np.array(([1] * 10 + [0] * 10) * 2)
    p = np.concatenate([np.full(10, 0.9), np.full(10, 0.7), np.full(10, 0.4), np.full(10, 0.1)])
    assert pr_auc(y, p) < 0.9
    by = _per_industry(ex, y, p, None)
    assert by == {"a": 1.0, "b": 1.0} and _mean_of(by) == 1.0


def test_the_nested_precision_check_can_fail_on_a_held_out_fold():
    from roi_engine.ml.training import Policy, _nested_calls, nested_precision, passes

    rng = np.random.default_rng(0)
    folds = np.repeat(np.arange(5), 200)
    truth = np.tile(np.r_[np.ones(100), np.zeros(100)], 5).astype(int)
    raw = np.where(truth == 1, 0.9, 0.1) + rng.normal(0, 0.02, len(truth))
    ex = [
        _ex("x", "wrong" if t else "success", f"f{k}{'w' if t else 's'}{i % 20}")
        for i, (k, t) in enumerate(zip(folds, truth, strict=True))
    ]
    policies = {"x": Policy(0.0, 0.05, 0.8, 1.0)}
    clean = _nested_calls(raw, folds, ex, truth, policies)
    assert nested_precision(clean["x"]) == 1.0 and passes(clean["x"], 0.8)
    # fold 0's correct replies score like wrong ones: thresholds fitted on the other
    # folds call them wrong, which a check on the thresholds' own data never sees
    hard = raw.copy()
    hard[(folds == 0) & (truth == 0)] = 0.9 + rng.normal(0, 0.02, 100)
    called = _nested_calls(hard, folds, ex, truth, policies)
    assert nested_precision(called["x"]) < 0.8 and not passes(called["x"], 0.8)
    # an industry with no automatic wrong calls passes, with no precision
    none = {"x": {"called": 0.0, "right": 0.0, "wrong": 5.0, "calls": 0.0, "right_calls": 0.0}}
    assert nested_precision(none["x"]) is None and passes(none["x"], 0.8)


def test_feature_set_ax_is_a_plus_the_cross_encoders_score():
    rows = make_rows([("x", "where is my parcel", "it arrives friday", {}), ("x", None, "hi", {})])

    class WithCross:
        def __call__(self, texts):
            return encode(texts)

        def cross(self, pairs):
            return np.array([7.0 if q else 3.0 for q, _ in pairs])

    a = embedding_matrix(rows, WithCross(), ["x"], features="A")
    ax = embedding_matrix(rows, WithCross(), ["x"], features="AX")
    assert ax.shape[1] == a.shape[1] + 1
    assert np.allclose(ax[:, :-1], a) and ax[:, -1].tolist() == [7.0, 0.0]  # no request: 0
    with pytest.raises(ValueError, match="AX needs a cross-encoder"):
        embedding_matrix(rows, encode, ["x"], features="AX")


def test_thresholds_follow_the_economics_and_respect_precision():
    rng = np.random.default_rng(1)
    y = rng.integers(0, 2, 2000)
    p = np.clip(
        y * 0.6 + rng.uniform(0, 0.4, 2000), 0, 1
    )  # 0..0.4 good, 0.6..1 wrong, some overlap
    p[:200] = rng.uniform(0.3, 0.7, 200)  # an uncertain middle
    ok, bad = np.full(2000, 10.0), np.full(2000, -5.0)
    cheap = choose_thresholds(p, y, costs_of(ok, bad, review_cost=0.5), min_precision=0.8)
    dear = choose_thresholds(p, y, costs_of(ok, bad, review_cost=50.0), min_precision=0.8)
    assert cheap.lo <= cheap.hi and dear.lo <= dear.hi
    assert cheap.band_share > dear.band_share  # a cheap check widens the band
    assert cheap.precision_wrong is None or cheap.precision_wrong >= 0.8
    strict = choose_thresholds(p, y, costs_of(ok, bad, 0.5), min_precision=0.99)
    assert strict.precision_wrong is None or strict.precision_wrong >= 0.99


def test_missing_a_wrong_reply_costs_its_penalty_on_top():
    c = costs_of([10.0], [-5.0], review_cost=2)
    assert (c.false_wrong[0], c.missed_wrong[0], c.band) == (15.0, 20.0, 2)


# ---------------------------------------------------------------- the runtime guard


class Fixed:
    """A stand-in candidate: scores from a lookup on the reply."""

    def __init__(self, scores: dict[str, float]) -> None:
        self.scores = scores

    def score(self, rows, encode):
        return np.array([self.scores[r] for r in rows.reply])


def classifier(
    full: dict[str, float], text: dict[str, float], twin_scale: float | None = None
) -> ModelClassifier:
    from roi_engine.config.schema import MLFeatures

    class Same:  # an identity calibrator, giving clean probabilities
        clean = True

        def __call__(self, raw):
            return np.asarray(raw)

    class Scaled(Same):  # a twin calibrator that shrinks the twin's probability
        def __call__(self, raw):
            return np.asarray(raw) * twin_scale

    identity = Same()
    twin_cal = Scaled() if twin_scale is not None else None
    model = WrongModel(
        version="v-test",
        model=Fixed(full),  # type: ignore[arg-type]
        text_only=Fixed(text),  # type: ignore[arg-type]
        industries={
            "alpha": IndustryModel(
                identity,
                Thresholds(0.3, 0.7, 0, 1, 0.2),
                MLFeatures(request="asked"),
                twin_calibrator=twin_cal,  # type: ignore[arg-type]
            )
        },
        embedding=None,
    )
    return ModelClassifier(model, None, ModelStamp("v-test", "h"))


def test_behaviour_alone_never_decides():
    clf = classifier(
        full={
            "clear wrong": 0.9,
            "pushed by behaviour": 0.9,
            "calmed by behaviour": 0.1,
            "clear ok": 0.1,
            "middle": 0.5,
        },
        text={
            "clear wrong": 0.8,
            "pushed by behaviour": 0.2,
            "calmed by behaviour": 0.7,
            "clear ok": 0.1,
            "middle": 0.5,
        },
    )
    ctx = {"industry": "alpha", "asked": ["where is it"]}
    wrong = clf.predict("clear wrong", ctx)
    assert wrong.outcome is Outcome.WRONG and wrong.decided and wrong.model.version == "v-test"
    # the text disagrees: the band, leaning the way the text points, not by p'
    pushed = clf.predict("pushed by behaviour", ctx)
    assert pushed.outcome is Outcome.SUCCESS and pushed.decided is False
    assert pushed.p_wrong == 0.9 and pushed.confidence == 0.8
    assert "the text alone reads it as a success" in pushed.reason
    calmed = clf.predict("calmed by behaviour", ctx)
    assert calmed.outcome is Outcome.WRONG and calmed.decided is False
    # with the twin calibrated, it leans by the twin's own p' against the same lean
    # point: a text at 0.7 at the balanced prior may still be a likely success
    calibrated = classifier(
        full={"calmed by behaviour": 0.1, "pushed by behaviour": 0.9},
        text={"calmed by behaviour": 0.7, "pushed by behaviour": 0.2},
        twin_scale=0.8,
    )
    calmed2 = calibrated.predict("calmed by behaviour", ctx)  # twin p' 0.56 >= lean 0.5
    assert calmed2.outcome is Outcome.WRONG and calmed2.decided is False
    weak = classifier(
        full={"calmed by behaviour": 0.1}, text={"calmed by behaviour": 0.7}, twin_scale=0.5
    )
    calmed3 = weak.predict("calmed by behaviour", ctx)  # twin p' 0.35 < 0.5: success
    assert calmed3.outcome is Outcome.SUCCESS and calmed3.decided is False
    assert calibrated.predict("pushed by behaviour", ctx).outcome is Outcome.SUCCESS
    assert clf.predict("clear ok", ctx).decided is True
    middle = clf.predict("middle", ctx)
    assert middle.decided is False and middle.p_wrong == 0.5
    assert clf.predict("anything", {"industry": "beta"}) is None  # no model: abstain


# ---------------------------------------------------------------- evaluation


def test_cascade_counts_automatic_calls_and_the_money_mistakes_misattribute():
    y = np.array([1, 1, 0, 0, 1, 0])
    d = np.array([1, 0, 1, 0, -1, -1])  # one right wrong call, one miss, one false alarm
    c = cascade(y, d, costs_of([10.0] * 6, [-5.0] * 6, 1))
    assert c["automatic"] == pytest.approx(4 / 6) and c["band"] == pytest.approx(2 / 6)
    assert c["precision_wrong"] == 0.5 and c["recall_wrong"] == pytest.approx(1 / 3)
    assert c["misattributed"] == 30.0  # two mistakes, each swaps +10 for -5
    assert "misattributed_with_band" not in c
    # with the band's leanings: the wrong reply in the band leans success (a third
    # mistake, booked until someone decides), the correct one leans success (right)
    lean = np.array([1, 0, 1, 0, 0, 0])
    b = cascade(y, d, costs_of([10.0] * 6, [-5.0] * 6, 1), lean=lean)
    assert b["misattributed"] == 30.0 and b["misattributed_with_band"] == 45.0
    assert b["misattributed_with_band_per_1000"] == pytest.approx(45.0 / 6 * 1000)
    # every call off: nothing automatic misattributes, but the leanings still do
    off = cascade(y, np.full(6, -1), costs_of([10.0] * 6, [-5.0] * 6, 1), lean=lean)
    assert off["misattributed"] == 0.0 and off["misattributed_with_band"] == 45.0


def test_decisions_need_the_text_only_twin_to_agree():
    t = Thresholds(0.3, 0.7, 0, 1, 0)
    p = np.array([0.9, 0.9, 0.1, 0.1, 0.5])
    twin = np.array([0.8, 0.2, 0.1, 0.9, 0.5])
    assert decisions(p, twin, t).tolist() == [1, -1, 0, -1, -1]
    assert decisions(p, None, t).tolist() == [1, 1, 0, 0, -1]
    # where the guard blocked a call, the leaning follows the text; elsewhere p' vs lean
    lean = Thresholds(0.3, 0.7, 0, 1, 0, lean=0.4)
    assert leanings(p, twin, lean).tolist() == [1, 0, 0, 1, 1]
    assert leanings(p, None, lean).tolist() == [1, 1, 0, 0, 1]
    # a calibrated twin leans by its p' at the share against the same lean point
    assert leanings(p, twin, lean, twin * 0.3).tolist() == [1, 0, 0, 0, 1]


def _fold_examples(n: int = 400, noise: float = 0.1) -> list[Example]:
    rng = np.random.default_rng(3)
    out = []
    for i in range(n):
        truth = "wrong" if i % 2 else "success"
        flipped = rng.random() < noise
        label = ("success" if truth == "wrong" else "wrong") if flipped else truth
        out.append(
            Example(
                "x",
                "t",
                f"q{i}",
                f"r{i}",
                {},
                label,
                truth,
                f"q{i % 40}",
                f"t{i % 40}",
                "train",
                1.0,
                -5.0,
                fold=(i % 40) % 5,
            )
        )
    return out


def test_cv_fits_on_noisy_labels_and_scores_against_true_ones(monkeypatch):
    from roi_engine.ml.training import _cv, _set

    ex = _fold_examples()
    wrong = {e.reply for e in ex if e.true_label == "wrong"}
    fitted: list[list[int]] = []

    class Perfect:  # ranks by the true label, so it is perfect against the truth
        def __init__(self, kind, params=None, behaviour=True, industries=(), features="A"):
            pass

        def fit(self, rows, y, encode):
            fitted.append(list(y))
            return self

        def score(self, rows, encode):
            return np.array([0.9 if r in wrong else 0.1 for r in rows.reply])

    monkeypatch.setattr(training, "Candidate", Perfect)
    data = _set(ex)
    out = _cv(Candidate("lr", {"C": 1.0}, industries=["x"]), data, None, priors={"x": 0.05})
    noisy = {tuple(data.y[[i for i, e in enumerate(ex) if e.fold != k]]) for k in range(5)}
    assert {tuple(y) for y in fitted} == noisy  # fitted on the noisy labels
    assert out["folds"] == [1.0] * 5  # scored against the true labels
    assert all(f < 0.8 for f in out["noisy_folds"])  # the noisy labels would hide it


def test_a_perfect_ranker_against_noisy_labels_lands_near_the_noise_cap():
    from roi_engine.ml.model import prior_weights
    from roi_engine.ml.training import noise_cap

    rng = np.random.default_rng(1)
    t = np.arange(20000) % 2
    y = np.where(rng.random(len(t)) < 0.04, 1 - t, t)  # 4% symmetric noise
    s = t + rng.random(len(t)) * 0.5  # every truly wrong reply ranked first
    for prior in (0.012, 0.045):
        cap = noise_cap(prior, 0.04)
        noisy = pr_auc(y, s, prior_weights(y, prior))
        assert cap - 0.05 < noisy <= cap + 0.01
        assert pr_auc(t, s, prior_weights(t, prior)) == 1.0
    assert noise_cap(0.012, 0.04) == pytest.approx(0.226, abs=1e-3)


def test_thresholds_without_automatic_wrong_calls_still_choose_lo_by_cost():
    from roi_engine.ml.model import NO_AUTOMATIC_WRONG

    rng = np.random.default_rng(2)
    y = (rng.random(4000) < 0.5).astype(int)
    p = np.clip(y * 0.6 + rng.random(4000) * 0.4, 0, 1)
    cost = costs_of(np.full(4000, 10.0), np.full(4000, -5.0), 1.0)
    on = choose_thresholds(p, y, cost, 0.8, 0.05)
    off = choose_thresholds(p, y, cost, 0.8, 0.05, automatic_wrong=False)
    assert on.automatic_wrong and not off.automatic_wrong
    assert off.hi == NO_AUTOMATIC_WRONG and off.precision_wrong is None
    for lo in np.quantile(p, np.linspace(0, 1, 41)):  # no lo does better without calls
        band = p >= lo
        w = np.where(y == 1, 0.05 / y.mean(), 0.95 / (1 - y.mean()))
        total = (w[(~band) & (y == 1)] * cost.missed_wrong[0]).sum() + cost.band * w[band].sum()
        assert off.expected_cost <= total / w.sum() + 1e-9


def test_reliability_bins_and_bootstrap_interval():
    y = np.array([0, 0, 1, 1] * 50)
    p = np.array([0.1, 0.2, 0.8, 0.9] * 50)
    bins = reliability(y, p)
    assert sum(b["n"] for b in bins) == 200
    assert all(abs(b["predicted"] - b["observed"]) < 0.25 for b in bins)
    groups = [f"t{i % 20}" for i in range(200)]
    lo, hi = bootstrap(
        lambda i: float(per_class(y[i], (p[i] >= 0.5).astype(int))["wrong"]["f1"]), groups, n=200
    )
    assert lo <= 1.0 <= hi + 1e-9


# ---------------------------------------------------------------- training end to end


def test_training_chooses_on_train_calibrates_and_touches_test_once(made_up, monkeypatch):
    cfg, ex = made_up
    seen_in_cv: set[str] = set()
    real_cv = training._cv

    def spy_cv(cand, data, enc, fraction=1.0, priors=None, policies=None):
        seen_in_cv.update(e.split for e in data.examples)
        return real_cv(cand, data, enc, fraction, priors, policies)

    tested: list[int] = []
    real_test = training.evaluate_test

    def spy_test(model, examples, *a, **k):
        tested.append(len(examples))
        assert {e.split for e in examples} == {"test"}
        return real_test(model, examples, *a, **k)

    monkeypatch.setattr(training, "_cv", spy_cv)
    monkeypatch.setattr(training, "evaluate_test", spy_test)
    one_of_each = [
        Candidate("rules_only", industries=["parcels"]),
        Candidate("lr", {"C": 0.1}, industries=["parcels"], features="A"),
        Candidate("lr", {"C": 0.1}, industries=["parcels"], features="B"),
        Candidate(
            "gbm", {"max_leaf_nodes": 7, "max_iter": 60}, industries=["parcels"], features="C"
        ),
    ]
    trained = training.train(
        {"parcels": ex},
        {"parcels": cfg},
        encode,
        embedding="hashed",
        bootstrap_n=50,
        log=lambda *_: None,
        pool=one_of_each,
        curve=(0.5, 1.0),
    )

    assert seen_in_cv == {"train"}  # model choice saw the training split only
    assert tested == [sum(e.split == "test" for e in ex)]  # the test split, once
    r = trained.report
    assert {c["kind"] for c in r["candidates"]} == {"rules_only", "lr", "gbm"}
    rows = {c["candidate"]: c for c in r["candidates"]}
    assert all(c["folds"] == 5 for c in rows.values())  # one draw here: 1 x 5 folds
    # every draw x fold x industry score is kept, and the nested check per industry
    assert all(len(c["scores"]) == 1 and len(c["scores"][0]) == 5 for c in rows.values())
    assert all(set(c["scores"][0][0]) == {"parcels"} for c in rows.values())
    assert all(set(c["precision_check"]) == {"parcels"} for c in rows.values())
    assert all(c["noisy_mean"] is not None for c in rows.values())  # kept for the record
    chosen = rows[r["chosen"]]
    assert chosen["kind"] != "rules_only"  # the reference is never chosen
    assert chosen["diff_from_best"] <= chosen["diff_se"]  # within one SE of the best
    assert [p["fraction"] for p in r["learning_curve"]] == [0.5, 1.0]
    cal = r["calibration"]["parcels"]
    assert cal["calibration"] == "noisy_platt" and cal["lo"] <= cal["hi"]
    # cross-fitted: out-of-fold scores on the training templates join the calibration split
    n_train, n_cal = (sum(e.split == s for e in ex) for s in ("train", "calibration"))
    assert cal["pool"] == {"train": n_train, "calibration": n_cal}
    assert cal["twin_a_b"] is not None  # the twin is calibrated on the same pool
    # the version names the learner and hashes what was fitted
    assert trained.model.version.startswith(chosen["kind"])
    assert trained.model.version == training.model_version(
        next(c for c in one_of_each if c.name == r["chosen"]), trained.model
    )
    lo_p, hi_p = cal["p_clean_range"]
    assert lo_p > 0 and hi_p < 1  # the noise is fitted, not clipped: never saturated
    assert cal["label_noise"] == 0.04 and 0 < cal["lean"] < 1
    test = r["test"]["parcels"]
    assert test["roc_auc"] > 0.8  # the reply answers the question or it does not
    assert set(test["intervals"]) >= {
        "roc_auc",
        "pr_auc",
        "brier",
        "precision_wrong",
        "misattributed_per_1000",
    }
    assert test["confusion"]["wrong"]["wrong"] > 0

    # the trained model scores at run time through the engine's Classifier
    model = trained.model
    clf = ModelClassifier(model, encode, ModelStamp(model.version, "h"))
    q = ex[0]
    pred = clf.predict(q.reply, {"industry": "parcels", "asked": [q.request]})
    assert pred is not None and pred.model.version == model.version
    rows = make_rows([("parcels", q.request, q.reply, q.behaviour)])
    assert len(rows) == 1 and isinstance(model.model, Candidate)


def test_selection_ignores_the_check_which_switches_calls_off_per_industry(made_up, monkeypatch):
    from roi_engine.ml.model import NO_AUTOMATIC_WRONG
    from roi_engine.ml.training import one_se_choice

    cfg, ex = made_up

    def failing(raw, folds, examples, noisy, policies):
        bad = {"called": 10.0, "right": 1.0, "wrong": 10.0, "calls": 10.0, "right_calls": 9.0}
        return {n: dict(bad) for n in policies}

    monkeypatch.setattr(training, "_nested_calls", failing)
    pool = [
        Candidate("rules_only", industries=["parcels"]),
        Candidate("lr", {"C": 0.1}, industries=["parcels"], features="A"),
        Candidate("lr", {"C": 0.1}, industries=["parcels"], features="B"),
    ]
    trained = training.train(
        {"parcels": ex},
        {"parcels": cfg},
        encode,
        embedding="hashed",
        bootstrap_n=20,
        log=lambda *_: None,
        pool=pool,
        curve=(1.0,),
    )
    r = trained.report
    rows = {c["candidate"]: c for c in r["candidates"]}
    # every candidate fails the check, and the rule still chooses, from the scores alone
    assert not any(c["precision_check"]["parcels"]["passes"] for c in rows.values())
    by_scores, _, _ = one_se_choice({n: c["fold_scores"] for n, c in rows.items()}, pool)
    assert r["chosen"] == by_scores.name
    # the chosen model's failing industry makes no automatic wrong calls
    cal = r["calibration"]["parcels"]
    assert cal["automatic_wrong_switch"] == "off" and not cal["automatic_wrong"]
    assert cal["hi"] == NO_AUTOMATIC_WRONG and cal["nested"]["precision"] == 0.1
    assert trained.model.industries["parcels"].thresholds.hi == NO_AUTOMATIC_WRONG


def test_editing_one_test_template_changes_only_the_examples_that_use_it(made_up):
    _, ex = made_up
    test = [e for e in ex if e.split == "test"]
    where = splits_of("parcels", "offtopic", len(OFF))
    i = where.index("test")
    edited = [t if n != i else f"{t} with a new ending" for n, t in enumerate(OFF)]
    rc = config_from_yaml(YAML.replace(pool(OFF), pool(edited)), "parcels")
    again = [e for e in generate("parcels", rc.config, compile_config(rc)) if e.split == "test"]
    changed = [a for a, b in zip(test, again, strict=True) if a.reply != b.reply]
    assert changed and all(e.reply_template == f"offtopic#{i}" for e in changed)
    assert len(changed) < len(test) // 4


def test_em_recovers_the_wrong_share_from_scored_replies():
    from roi_engine.ml.model import estimate_prior

    rng = np.random.default_rng(4)
    # a calibrated classifier at a balanced prior: scores drawn so that P(wrong | s) = s
    # when wrong and success are equally common; then draw a population at 3% wrong
    n = 20000
    wrong = rng.uniform(size=n) < 0.03
    s = np.where(wrong, rng.beta(5, 2, n), rng.beta(2, 5, n))
    # the posterior at a balanced prior: f1 / (f1 + f0), with f1 ~ s^4 (1 - s) and
    # f0 ~ s (1 - s)^4, is s^3 / (s^3 + (1 - s)^3)
    posterior = s**3 / (s**3 + (1 - s) ** 3)
    est = estimate_prior(posterior)
    assert est == pytest.approx(0.03, abs=0.006)
    assert estimate_prior(np.array([])) is None


def test_exact_intervals_hold_at_zero_and_carry_through_to_precision():
    from roi_engine.ml.evaluation import clopper_pearson, precision_at_share, wilson

    lo, hi = clopper_pearson(0, 300)
    assert lo == 0.0 and hi == pytest.approx(0.0122, abs=0.0005)  # about 3.7 / 300
    assert clopper_pearson(300, 300)[1] == 1.0
    # 180 of 300 wrong replies called wrong, no success called wrong, at a 1.2% share:
    # the false-positive rate could still be 1.2%, so precision is far from certain
    p_lo, p_hi = precision_at_share(180, 300, 0, 300, 0.012)
    assert p_hi == 1.0 and 0.2 < p_lo < 0.5
    w = wilson(88, 100)
    assert w is not None and w[0] < 0.88 < w[1]


def test_the_em_interval_covers_the_true_share():
    from roi_engine.ml.model import estimate_prior, prior_interval

    rng = np.random.default_rng(5)
    n = 5000
    wrong = rng.uniform(size=n) < 0.05
    s = np.where(wrong, rng.beta(5, 2, n), rng.beta(2, 5, n))
    posterior = s**3 / (s**3 + (1 - s) ** 3)
    est = estimate_prior(posterior)
    lo, hi = prior_interval(posterior, est)
    assert lo <= 0.05 <= hi and hi - lo < 0.03


def test_the_guard_reads_the_text_at_the_balanced_prior():
    from roi_engine.ml.evaluation import decisions
    from roi_engine.ml.model import Thresholds

    t = Thresholds(lo=0.01, hi=0.3, expected_cost=0, precision_wrong=1, band_share=0, lean=0.4)
    p = np.array([0.6, 0.6, 0.005, 0.005])  # p' at the share: two above hi, two below lo
    twin = np.array([0.55, 0.45, 0.45, 0.55])  # the text alone, at the balanced prior
    # wrong needs the text at 0.5 or more; success needs it below; otherwise the band
    assert decisions(p, twin, t).tolist() == [1, -1, 0, -1]


def test_a_blocked_call_records_the_guard_in_each_direction():
    """The receipt says why a reply was passed on: which line the score crossed only
    because of behaviour, and how the text alone reads it, at the balanced prior and in
    traffic."""
    from roi_engine.ml.model import ModelClassifier, Thresholds
    from roi_engine.models import Guard

    clf = ModelClassifier.__new__(ModelClassifier)
    clf.stamp = None
    # below the success line, but the text alone reads wrong at the balanced prior; at
    # the traffic's share the text leans success (0.77)
    t = Thresholds(lo=0.0723, hi=1.5, expected_cost=0, precision_wrong=None, band_share=0, lean=0.4)
    low = clf._prediction(0.0700, 0.55, t, 0.23)
    assert low.decided is False and low.outcome.value == "success"
    assert low.guard == Guard(
        crossed="success",
        line=0.0723,
        text_p=0.55,
        text_prime=0.23,
        leans="success",
        text_side=0.77,
    )
    # at the wrong line, but the text alone reads success
    t2 = Thresholds(lo=0.05, hi=0.7, expected_cost=0, precision_wrong=1, band_share=0, lean=0.4)
    high = clf._prediction(0.80, 0.30, t2, 0.05)
    assert high.decided is False and high.outcome.value == "success"
    assert high.guard == Guard(
        crossed="wrong", line=0.7, text_p=0.3, text_prime=0.05, leans="success", text_side=0.95
    )
    # not blocked: no guard
    assert clf._prediction(0.02, 0.2, t2, 0.01).guard is None
    assert clf._prediction(0.40, 0.6, t2, 0.3).guard is None
