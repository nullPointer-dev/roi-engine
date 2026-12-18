# The wrong-answer ML: method and results

This is how the engine decides whether a reply was a success or wrong, and how well
it does. Every figure below comes from the reports in `models/`, written by the
scripts named in each section, and this page is rendered from them by
`scripts/ml_report.py`.

Model version **lrA-f882c3e9**, file hash `39205722e650c316`. Every result the classifier scores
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
  4 text industries that is 7,200 training, 2,400 calibration and
  2,400 test examples.
- **Success:** a question with its own answer, from index-aligned pools, with every
  specific of the question honoured (the day, the doctor, the channel). The judge's
  disagreements were read before its labels were trusted, and the templates it caught
  out were fixed (DECISIONS.md, step 2b).
- **Wrong**, half and half: an off-topic reply or a generic pointer elsewhere, or a reply
  written for another transaction type, with its own order number or name.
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

All are named in each config's `classification.ml.features`. Four sets were compared:

- **A:** the cosine similarity of the MiniLM embeddings of the request (the first turn)
  and the reply, four behaviour columns (0 to 1) and the industry, one-hot.
- **B:** A plus |u - v| and u * v, the matching features of InferSent (Conneau et al.
  2017), which let a model see which directions of meaning the two texts share.
- **C:** B plus the raw embeddings u and v.
- **D:** B plus the relevance score of a cross-encoder (`Xenova/ms-marco-MiniLM-L-6-v2`
  on ONNX Runtime), which reads the request and the reply together.

MiniLM runs on ONNX Runtime (fastembed). On 1,000 demo texts, its vectors match
the PyTorch ones with a lowest cosine of 1.000000, and the similarity of 5,000
pairs differs by at most 3.2e-07 (`scripts/check_embedding_parity.py`).

## Choosing the model

Every candidate (L2 logistic regression at three strengths and two regularised
gradient-boosting settings, on each feature set, with behaviour rules as a reference)
was scored on the **training split only**, by PR-AUC with wrong as the positive class
at each industry's expected wrong share (every example weighted as the test weights
it), over 15 folds: the training split drawn 3 times, each cut by the 5 template
folds. The folds are the same for every candidate, so differences are paired.

The **one-standard-error rule** (Hastie, Tibshirani and Friedman, *The Elements of
Statistical Learning*, section 7.10) takes the simplest candidate whose paired
difference from the best is within one standard error of that difference. Simplest
means feature set A before B, D and C; logistic regression before boosting; stronger
regularisation, fewer leaves and fewer iterations first. A cross-encoder must also beat
the best candidate without one by more than one standard error, because it costs memory
and time at scoring; here the cross-encoder's best (lr[D](C=0.01)) beats the best without it (lr[A](C=1.0)) by -0.0318, within one standard error (0.0139).

The best by mean is `lr[A](C=1.0)`, and the rule chose **l2 logistic regression on feature set A (C=1.0)**.

| Learner | Features | Setting | PR-AUC, mean ± SE | Behind the best ± SE | Training PR-AUC (gap) | Seconds |
|---|---|---|---|---|---|---|
| L2 logistic regression **(chosen)** | A | C=1.0 | 0.4636 ± 0.0196 | 0.0000 ± 0.0000 | 0.444 (-0.019) | 2 |
| L2 logistic regression | A | C=0.1 | 0.4625 ± 0.0197 | 0.0012 ± 0.0004 | 0.444 (-0.019) | 2 |
| L2 logistic regression | C | C=0.01 | 0.4623 ± 0.0230 | 0.0013 ± 0.0196 | 0.890 (+0.427) | 23 |
| L2 logistic regression | A | C=0.01 | 0.4562 ± 0.0193 | 0.0075 ± 0.0019 | 0.439 (-0.017) | 46 |
| Gradient boosting | C | l2_regularization=1.0, learning_rate=0.1, max_iter=100, max_leaf_nodes=7, min_samples_leaf=50 | 0.4507 ± 0.0241 | 0.0130 ± 0.0214 | 0.940 (+0.490) | 41 |
| Gradient boosting | C | l2_regularization=1.0, learning_rate=0.05, max_iter=200, max_leaf_nodes=15, min_samples_leaf=50 | 0.4449 ± 0.0261 | 0.0188 ± 0.0219 | 0.985 (+0.540) | 123 |
| Gradient boosting | A | l2_regularization=1.0, learning_rate=0.1, max_iter=100, max_leaf_nodes=7, min_samples_leaf=50 | 0.4328 ± 0.0219 | 0.0308 ± 0.0173 | 0.652 (+0.219) | 3 |
| L2 logistic regression | B | C=0.01 | 0.4323 ± 0.0230 | 0.0314 ± 0.0141 | 0.802 (+0.370) | 11 |
| L2 logistic regression | D | C=0.01 | 0.4319 ± 0.0229 | 0.0318 ± 0.0139 | 0.808 (+0.376) | 98 |
| Gradient boosting | A | l2_regularization=1.0, learning_rate=0.05, max_iter=200, max_leaf_nodes=15, min_samples_leaf=50 | 0.4310 ± 0.0238 | 0.0327 ± 0.0212 | 0.752 (+0.321) | 4 |
| Gradient boosting | B | l2_regularization=1.0, learning_rate=0.1, max_iter=100, max_leaf_nodes=7, min_samples_leaf=50 | 0.4188 ± 0.0239 | 0.0448 ± 0.0183 | 0.930 (+0.511) | 20 |
| Gradient boosting | D | l2_regularization=1.0, learning_rate=0.1, max_iter=100, max_leaf_nodes=7, min_samples_leaf=50 | 0.4116 ± 0.0273 | 0.0521 ± 0.0196 | 0.938 (+0.526) | 21 |
| Gradient boosting | D | l2_regularization=1.0, learning_rate=0.05, max_iter=200, max_leaf_nodes=15, min_samples_leaf=50 | 0.4075 ± 0.0243 | 0.0561 ± 0.0191 | 0.984 (+0.576) | 61 |
| Gradient boosting | B | l2_regularization=1.0, learning_rate=0.05, max_iter=200, max_leaf_nodes=15, min_samples_leaf=50 | 0.4051 ± 0.0213 | 0.0586 ± 0.0168 | 0.983 (+0.578) | 54 |
| L2 logistic regression | C | C=0.1 | 0.3788 ± 0.0201 | 0.0848 ± 0.0194 | 0.964 (+0.585) | 36 |
| L2 logistic regression | B | C=0.1 | 0.3609 ± 0.0271 | 0.1027 ± 0.0188 | 0.897 (+0.536) | 19 |
| L2 logistic regression | D | C=0.1 | 0.3597 ± 0.0269 | 0.1039 ± 0.0188 | 0.903 (+0.543) | 21 |
| L2 logistic regression | B | C=1.0 | 0.3028 ± 0.0247 | 0.1608 ± 0.0173 | 0.923 (+0.620) | 30 |
| L2 logistic regression | D | C=1.0 | 0.2951 ± 0.0247 | 0.1685 ± 0.0182 | 0.929 (+0.634) | 35 |
| L2 logistic regression | C | C=1.0 | 0.2798 ± 0.0131 | 0.1838 ± 0.0176 | 0.991 (+0.711) | 70 |
| Rules on behaviour flags | behaviour | none | 0.1841 ± 0.0058 | 0.2795 ± 0.0163 | 0.178 (-0.006) | 1 |

The gap column is the training PR-AUC minus the validation PR-AUC: a large gap means
a candidate fits the templates it has seen better than new ones.

**Learning curve** (the chosen model, the first draw's folds, a growing share of
training templates):

| Training templates used | Training PR-AUC | Validation PR-AUC | Gap |
|---|---|---|---|
| 10% | 0.516 | 0.457 | 0.059 |
| 25% | 0.398 | 0.451 | -0.053 |
| 50% | 0.433 | 0.456 | -0.023 |
| 75% | 0.440 | 0.459 | -0.019 |
| 100% | 0.440 | 0.459 | -0.019 |

## Calibration, the prior and thresholds

**Calibration, with the label noise inside it.** The classifier learns from a balanced
corpus with 4% of labels flipped, so a plain calibrator would learn the noisy label's
probability, which can never pass 1 - 0.04, and undoing the noise afterwards maps a
whole range of scores onto exactly 0 or 1. Instead, per industry on the calibration
split, the calibrator models the noisy label directly: P(noisy label wrong | s) =
rho + (1 - 2 rho) sigmoid(a s + b), with s the score's logit and a and b fitted by
maximum likelihood (forward loss correction: Natarajan et al. 2013; Patrini et al.
2017), with a light penalty on the slope. Its output, p_clean = sigmoid(a s + b), is the
clean probability, and it approaches 0 and 1 without reaching them.

**Shift to the expected wrong share** pi (`classification.ml.expected_wrong_share`, a
business assumption set from each simulation's mix): p' = pi p_clean / (pi p_clean +
(1 - pi)(1 - p_clean)) (Saerens, Latinne and Decaestecker 2002).

p' is what the receipt, Review and the thresholds use. The text-only twin gets the same
corrections.

**Thresholds** minimise expected cost on the calibration split's out-of-fold p', against
its true labels (which play the part of an audited gold sample), with every example
reweighted to pi (wrong ones by pi / 0.5, successes by (1 - pi) / 0.5). Calling a good
reply wrong costs the swing between its value and the wrong penalty; missing a wrong
one costs that plus the penalty; the band costs `band_cost`: the judge's price per item
plus the share it passes on to a person times `review_cost`. That share is set at 0.25
until the judge evaluation measures it (DECISIONS.md, step 4b). Precision on automatic
wrong calls must reach `min_precision` at pi too; if no threshold does, nothing is
called wrong automatically. The search runs over the scores' quantiles, because at a
low pi the useful thresholds crowd near 0. In the band the classifier **leans wrong**
when p' times the cost of a miss is at least (1 - p') times the cost of a false call.

| Industry | Expected wrong share | Slope a, intercept b | Out-of-fold Brier, noisy labels | p_clean range | Success below | Wrong from | Leans wrong from | Band on calibration | Band cost (review cost) |
|---|---|---|---|---|---|---|---|---|---|
| chatbot | 4.5% | 2.32, 0.89 | 0.057 | 0.0000 to 1.0000 | 0.025 | 0.187 | 0.41 | 5.5% | ₹6.25 (₹25) |
| ecommerce | 7.3% | 1.87, -0.65 | 0.073 | 0.0000 to 1.0000 | 0.028 | 0.568 | 0.34 | 10.0% | $0.10 ($0.40) |
| hospital_admin | 1.2% | 2.00, 0.00 | 0.044 | 0.0000 to 1.0000 | 0.038 | 0.125 | 0.50 | 0.4% | ₹7.50 (₹30) |
| voice_agent | 2.3% | 1.71, 1.16 | 0.078 | 0.0000 to 1.0000 | 0.014 | 0.927 | 0.37 | 9.0% | ₹6.25 (₹25) |

**Behaviour never decides alone.** A text-only twin of the model (no behaviour columns)
must point the same way for an automatic call: at 0.5 or more for a wrong call, below
0.5 for a success. It is read at the balanced prior, because the question is which way
the text points, not how likely a wrong reply is in traffic. Otherwise the transaction
goes to the band.

## Results on held-out templates, at the expected share

Scored once, at the end, on the test split, against each example's true label, with
every figure weighted to the industry's expected wrong share. ROC-AUC does not depend
on that share; precision, PR-AUC and money do. The 95% intervals come from a cluster
bootstrap that resamples reply templates (1,000 resamples). With 22 to 26 test
reply templates per industry the intervals are wide, and they say so.

| Industry | Examples (reply templates) | ROC-AUC | PR-AUC at the expected share | Precision of automatic wrong calls (exact interval) | Recall of wrong, automatic | Decided automatically |
|---|---|---|---|---|---|---|
| chatbot | 600 (26) | 0.995 (0.986 to 1.000) | 0.958 (0.910 to 0.994) | 0.92 (0.67 to 1.00) | 0.84 (0.75 to 0.90) | 97% (94% to 99%) |
| ecommerce | 600 (23) | 0.993 (0.979 to 1.000) | 0.974 (0.929 to 0.999) | 1.00 (0.84 to 1.00) | 0.84 (0.69 to 0.95) | 92% (79% to 99%) |
| hospital_admin | 600 (23) | 0.997 (0.992 to 1.000) | 0.944 (0.892 to 0.986) | 1.00 (0.46 to 1.00) | 0.89 (0.81 to 0.94) | 93% (79% to 99%) |
| voice_agent | 600 (22) | 0.982 (0.966 to 0.996) | 0.892 (0.821 to 0.954) | 1.00 (0.33 to 1.00) | 0.30 (0.17 to 0.43) | 83% (69% to 94%) |

| Industry | Successes called wrong | Wrong replies called success | Calls the text-only guard sent to the band |
|---|---|---|---|
| chatbot | 1 of 300 | 60 of 300 | 13 |
| ecommerce | 0 of 300 | 34 of 300 | 14 |
| hospital_admin | 0 of 300 | 82 of 300 | 27 |
| voice_agent | 0 of 300 | 77 of 300 | 1 |

The precision interval is exact (Clopper-Pearson intervals for the true- and
false-positive rates, carried to precision at the expected share), because a
percentile bootstrap cannot move off 1.00 when no success is called wrong: with 300
test successes and none called wrong, the false-positive rate could still be about 1%,
which at a share of 1 to 7% wrong is a real loss of precision.

**Money misattributed.** Each automatic mistake books a success's value as a penalty, or
the reverse.

| Industry | Misattributed by automatic mistakes, per 1,000 replies at the expected share | 95% interval |
|---|---|---|
| chatbot | ₹578 | ₹70 to ₹1,640 |
| ecommerce | $8 | $0 to $28 |
| hospital_admin | ₹44 | ₹8 to ₹109 |
| voice_agent | ₹189 | ₹36 to ₹412 |

**Reliability** for chatbot, at the expected share: p' against the share
actually wrong.

| Predicted band | Mean predicted | Observed share wrong | Examples |
|---|---|---|---|
| 0.0 to 0.1 | 0.00 | 0.00 | 319 |
| 0.1 to 0.2 | 0.13 | 0.44 | 18 |
| 0.2 to 0.3 | 0.26 | 1.00 | 9 |
| 0.3 to 0.4 | 0.36 | 1.00 | 12 |
| 0.4 to 0.5 | 0.45 | 1.00 | 10 |
| 0.5 to 0.6 | 0.54 | 0.19 | 6 |
| 0.6 to 0.7 | 0.65 | 1.00 | 11 |
| 0.7 to 0.8 | 0.75 | 1.00 | 19 |
| 0.8 to 0.9 | 0.86 | 1.00 | 22 |
| 0.9 to 1.0 | 0.98 | 1.00 | 174 |

## Monitoring the wrong share

The expected wrong share is an assumption, so each month the engine estimates it from
the replies it scored, by EM (Saerens, Latinne and Decaestecker 2002; with a calibrated
classifier, as Alexandari, Kundaje and Shrikumar 2020 recommend): re-weight every
reply's p_clean to the current estimate, take the mean, and repeat until it settles.
Each estimate has a 95% interval from the Fisher information of the mixture likelihood.
Review shows the estimate and its interval next to the assumption, and warns only when
the assumption lies more than 2 points outside the interval. On simulated traffic,
against the share the simulator wrote:

| Industry | Month | Replies the classifier read | Assumed | Estimated by EM (95%) | True share |
|---|---|---|---|---|---|
| chatbot | 2026-09 | 13,398 | 4.5% | 7.7% (7.2% to 8.2%) | 4.4% |
| chatbot | 2026-10 | 29,988 | 4.5% | 7.9% (7.6% to 8.3%) | 4.6% |
| chatbot | 2026-11 | 28,590 | 4.5% | 7.9% (7.6% to 8.3%) | 4.6% |
| chatbot | 2026-12 | 14,527 | 4.5% | 7.5% (7.0% to 7.9%) | 4.3% |
| ecommerce | 2026-09 | 358 | 7.3% | 7.3% (4.4% to 10.3%) | 8.1% |
| ecommerce | 2026-10 | 906 | 7.3% | 6.7% (4.9% to 8.6%) | 7.5% |
| ecommerce | 2026-11 | 817 | 7.3% | 5.7% (3.9% to 7.4%) | 7.1% |
| ecommerce | 2026-12 | 367 | 7.3% | 5.5% (2.9% to 8.1%) | 6.5% |
| hospital_admin | 2026-09 | 1,472 | 1.2% | 1.0% (0.4% to 1.6%) | 1.0% |
| hospital_admin | 2026-10 | 3,256 | 1.2% | 1.3% (0.9% to 1.7%) | 1.4% |
| hospital_admin | 2026-11 | 2,981 | 1.2% | 1.0% (0.6% to 1.4%) | 1.1% |
| hospital_admin | 2026-12 | 1,574 | 1.2% | 1.2% (0.6% to 1.8%) | 1.2% |
| voice_agent | 2026-09 | 1,128 | 2.3% | 2.4% (1.1% to 3.8%) | 1.9% |
| voice_agent | 2026-10 | 2,443 | 2.3% | 3.9% (2.8% to 4.9%) | 2.5% |
| voice_agent | 2026-11 | 2,339 | 2.3% | 4.0% (2.9% to 5.1%) | 2.3% |
| voice_agent | 2026-12 | 1,178 | 2.3% | 3.7% (2.3% to 5.2%) | 2.4% |

## The LLM judge

The judge (`roi_api/services/judge.py`) works as follows:
- **Asking:** only `scripts/judge_day.py` calls a model, once a day on the free tier.
  A request carries up to 10 items from one journey, so one policy, and names the
  config's free models as fallbacks (the first model in each config first), at temperature 0, with
  reasoning at low effort and a strict JSON schema for
  `{verdicts: [{id, label, confidence, reason}]}`. Every id must come back once;
  a malformed batch is asked once more.
- **Budget:** before every request the day's free-model count is read from OpenRouter,
  and asking stops at `JUDGE_DAILY_REQUESTS` used or 3 left. Requests are 20 seconds
  apart.
- **Cache:** answers are kept by a hash of the prompt version, policy, request and
  reply, with the model that gave each one; only answers from a model the config still
  lists count. The committed cache is all the API, the seed and the image ever read:
  they never call a model.
- **Not cached:** the rest of the band goes to review.

On its sample of the frozen test split (`models/judge_sample.json`: 120 items per
industry, stratified by journey and true label):

_The judge has not answered any of its evaluation sample yet (`make judge-day`, then `make evaluate-judge`). Until then the band goes to review._

## The whole chain on simulated traffic

`scripts/evaluate.py` generates the demo traffic at scale 1.0 and scores it with
rules, loop detection and the classifier, against the outcome each recipe was written
to produce. The held-out transactions are those whose reply came from a test template,
plus a stable quarter of those with no reply text. Its precision on wrong replies is
checked against the test split's interval at the expected share: inside it, the
correction from the corpus to traffic holds. Wrong calls are split by how they were made:
automatically by the classifier (the part the check is about), as a leaning in the band
that waits for the judge or a person, or by a rule. Traffic is already at its own share of
wrong replies, so its precision needs no weights; its interval is Wilson's.

| Industry | Held-out transactions | Automatic wrong calls: right of calls | Precision (Wilson 95%) | Recall | Band leanings: right of calls | Rule-made: right of calls | Test split's exact interval | Inside |
|---|---|---|---|---|---|---|---|---|
| chatbot | 29,678 | 686 of 715 | 0.96 (0.94 to 0.97) | 0.57 | 9 of 22 | 437 of 437 | 0.67 to 1.00 | yes |
| ecommerce | 422 | 22 of 22 | 1.00 (0.85 to 1.00) | 0.81 | 0 of 0 | 0 of 0 | 0.84 to 1.00 | yes |
| hospital_admin | 1,820 | 21 of 22 | 0.95 (0.78 to 0.99) | 0.84 | 0 of 0 | 0 of 0 | 0.46 to 1.00 | yes |
| voice_agent | 1,407 | 10 of 10 | 1.00 (0.72 to 1.00) | 0.31 | 16 of 21 | 0 of 0 | 0.33 to 1.00 | yes |

## Retraining from people's labels

Every review label is stored with the reply it judged. `scripts/train.py
--with-reviews` reads them from the database and adds each to the training split as
its own group, so cross-validation never splits one person's label across folds. The
model version changes with the training data, and results scored afterwards record
the new version and hash.

## Limits

- The corpus is synthetic: it is as varied as the templates, and the test split has
  22 to 26 reply templates per industry. Real labelled conversations would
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

Training took 2979 seconds on a laptop.
