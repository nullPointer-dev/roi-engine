# The wrong-answer ML: method and results

This is how the engine decides whether a reply was a success or wrong, and how well
it does. Every figure below comes from the reports in `models/`, written by the
scripts named in each section, and this page is rendered from them by
`scripts/ml_report.py`.

Model version **lrA-f882c3e9**, file hash `641e9ecccf0b73eb`. Every result the classifier scores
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
was scored on the **training split only**, by PR-AUC with wrong as the positive class,
over 15 folds: the training split drawn 3 times, each cut by the 5 template folds.
The folds are the same for every candidate, so differences are paired.

The **one-standard-error rule** (Hastie, Tibshirani and Friedman, *The Elements of
Statistical Learning*, section 7.10) takes the simplest candidate whose paired
difference from the best is within one standard error of that difference. Simplest
means feature set A before B, D and C; logistic regression before boosting; stronger
regularisation, fewer leaves and fewer iterations first. A cross-encoder must also beat
the best candidate without one by more than one standard error, because it costs memory
and time at scoring; here the cross-encoder's best (lr[D](C=0.01)) beats the best without it (lr[A](C=0.01)) by -0.0087, within one standard error (0.0029).

The best by mean is `lr[A](C=0.01)`, and the rule chose **l2 logistic regression on feature set A (C=0.01)**.

| Learner | Features | Setting | PR-AUC, mean ± SE | Behind the best ± SE | Training PR-AUC (gap) | Seconds |
|---|---|---|---|---|---|---|
| L2 logistic regression **(chosen)** | A | C=0.01 | 0.9383 ± 0.0033 | 0.0000 ± 0.0000 | 0.939 (+0.001) | 40 |
| L2 logistic regression | A | C=0.1 | 0.9382 ± 0.0035 | 0.0001 ± 0.0004 | 0.939 (+0.001) | 2 |
| L2 logistic regression | A | C=1.0 | 0.9382 ± 0.0036 | 0.0002 ± 0.0004 | 0.939 (+0.001) | 2 |
| L2 logistic regression | C | C=0.01 | 0.9334 ± 0.0045 | 0.0049 ± 0.0036 | 0.989 (+0.056) | 21 |
| Gradient boosting | C | l2_regularization=1.0, learning_rate=0.1, max_iter=100, max_leaf_nodes=7, min_samples_leaf=50 | 0.9333 ± 0.0056 | 0.0050 ± 0.0037 | 0.994 (+0.061) | 39 |
| Gradient boosting | A | l2_regularization=1.0, learning_rate=0.1, max_iter=100, max_leaf_nodes=7, min_samples_leaf=50 | 0.9331 ± 0.0050 | 0.0052 ± 0.0030 | 0.965 (+0.032) | 3 |
| Gradient boosting | C | l2_regularization=1.0, learning_rate=0.05, max_iter=200, max_leaf_nodes=15, min_samples_leaf=50 | 0.9328 ± 0.0061 | 0.0055 ± 0.0044 | 0.999 (+0.066) | 120 |
| Gradient boosting | A | l2_regularization=1.0, learning_rate=0.05, max_iter=200, max_leaf_nodes=15, min_samples_leaf=50 | 0.9327 ± 0.0053 | 0.0056 ± 0.0035 | 0.974 (+0.041) | 4 |
| L2 logistic regression | D | C=0.01 | 0.9296 ± 0.0049 | 0.0087 ± 0.0029 | 0.983 (+0.053) | 122 |
| L2 logistic regression | B | C=0.01 | 0.9295 ± 0.0049 | 0.0089 ± 0.0029 | 0.982 (+0.053) | 14 |
| Gradient boosting | B | l2_regularization=1.0, learning_rate=0.1, max_iter=100, max_leaf_nodes=7, min_samples_leaf=50 | 0.9284 ± 0.0060 | 0.0100 ± 0.0041 | 0.993 (+0.065) | 20 |
| Gradient boosting | D | l2_regularization=1.0, learning_rate=0.05, max_iter=200, max_leaf_nodes=15, min_samples_leaf=50 | 0.9276 ± 0.0063 | 0.0107 ± 0.0046 | 0.999 (+0.071) | 55 |
| Gradient boosting | B | l2_regularization=1.0, learning_rate=0.05, max_iter=200, max_leaf_nodes=15, min_samples_leaf=50 | 0.9266 ± 0.0060 | 0.0118 ± 0.0042 | 0.999 (+0.072) | 59 |
| Gradient boosting | D | l2_regularization=1.0, learning_rate=0.1, max_iter=100, max_leaf_nodes=7, min_samples_leaf=50 | 0.9265 ± 0.0068 | 0.0118 ± 0.0047 | 0.994 (+0.068) | 20 |
| L2 logistic regression | D | C=0.1 | 0.8960 ± 0.0076 | 0.0423 ± 0.0054 | 0.991 (+0.095) | 23 |
| L2 logistic regression | B | C=0.1 | 0.8954 ± 0.0076 | 0.0430 ± 0.0054 | 0.990 (+0.095) | 22 |
| L2 logistic regression | C | C=0.1 | 0.8952 ± 0.0057 | 0.0432 ± 0.0051 | 0.996 (+0.101) | 37 |
| L2 logistic regression | B | C=1.0 | 0.8571 ± 0.0086 | 0.0812 ± 0.0065 | 0.992 (+0.135) | 35 |
| L2 logistic regression | D | C=1.0 | 0.8561 ± 0.0091 | 0.0822 ± 0.0068 | 0.993 (+0.137) | 35 |
| L2 logistic regression | C | C=1.0 | 0.8455 ± 0.0052 | 0.0928 ± 0.0056 | 0.999 (+0.154) | 68 |
| Rules on behaviour flags | behaviour | none | 0.7661 ± 0.0028 | 0.1722 ± 0.0035 | 0.766 (-0.000) | 1 |

- **The matching features memorise.** Sets B, C and D fit their training folds far
  better than they validate (the gap column); set A, with the cosine alone, barely
  differs, and validates best.
- **Weaker regularisation hurts** every rich feature set; set A is insensitive to it.

**Learning curve** (the chosen model, the first draw's folds, a growing share of
training templates):

| Training templates used | Training PR-AUC | Validation PR-AUC | Gap |
|---|---|---|---|
| 10% | 0.929 | 0.935 | -0.006 |
| 25% | 0.943 | 0.936 | 0.006 |
| 50% | 0.937 | 0.937 | 0.000 |
| 75% | 0.938 | 0.938 | 0.000 |
| 100% | 0.939 | 0.938 | 0.000 |

## Calibration, the prior and thresholds

**Calibration**, per industry on the calibration split: Platt scaling unless isotonic
regression's out-of-fold Brier score is lower by more than one standard error (folds
grouped by reply template, the error clustered by template). Platt has two parameters,
isotonic a step for every distinct score, so isotonic must earn its place.

**From the corpus to traffic.** The classifier learns from a balanced corpus with 4% of
labels flipped, so its calibrated probability p is not the chance a reply in traffic is
wrong. Two corrections, in order:
1. **Undo the label noise.** With a share rho of labels flipped, p = rho + (1 - 2 rho)
   p_clean, so p_clean = (p - rho) / (1 - 2 rho), clipped to [0, 1]. Without this even
   the clearest wrong reply reads 0.96.
2. **Shift to the expected wrong share** pi (`classification.ml.expected_wrong_share`, a
   business assumption set from each simulation's mix): p' = pi p_clean / (pi p_clean +
   (1 - pi)(1 - p_clean)) (Saerens, Latinne and Decaestecker 2002).

p' is what the receipt, Review and the thresholds use. The text-only twin gets the same
corrections.

**Thresholds** minimise expected cost on the calibration split's out-of-fold p', against
its true labels (which play the part of an audited gold sample), with every example
reweighted to pi (wrong ones by pi / 0.5, successes by (1 - pi) / 0.5). Calling a good
reply wrong costs the swing between its value and the wrong penalty; missing a wrong
one costs that plus the penalty; the band costs `review_cost`. Precision on automatic
wrong calls must reach `min_precision` at pi too; if no threshold does, nothing is
called wrong automatically. The search runs over the scores' quantiles, because at a
low pi the useful thresholds crowd near 0. In the band the classifier **leans wrong**
when p' times the cost of a miss is at least (1 - p') times the cost of a false call.

| Industry | Expected wrong share | Calibration | Isotonic minus Platt Brier (SE) | Success below | Wrong from | Leans wrong from | Band on calibration | Review cost |
|---|---|---|---|---|---|---|---|---|
| chatbot | 4.5% | isotonic | -0.0043 (0.0023) | 0.633 | 0.633 | 0.41 | 0.0% | ₹25 |
| ecommerce | 7.3% | platt | +0.0009 (0.0049) | 0.052 | 0.327 | 0.34 | 8.2% | $0.40 |
| hospital_admin | 1.2% | platt | -0.0012 (0.0040) | 0.028 | 0.077 | 0.50 | 0.5% | ₹30 |
| voice_agent | 2.3% | platt | -0.0048 (0.0062) | 0.019 | 0.463 | 0.37 | 8.3% | ₹25 |

**Behaviour never decides alone.** A text-only twin of the model (no behaviour columns)
must lean the same way for an automatic call. Otherwise the transaction goes to the band.

## Results on held-out templates, at the expected share

Scored once, at the end, on the test split, against each example's true label, with
every figure weighted to the industry's expected wrong share. ROC-AUC does not depend
on that share; precision, PR-AUC and money do. The 95% intervals come from a cluster
bootstrap that resamples reply templates (1,000 resamples). With 22 to 26 test
reply templates per industry the intervals are wide, and they say so.

| Industry | Examples (reply templates) | ROC-AUC | PR-AUC at the expected share | Precision of automatic wrong calls | Recall of wrong, automatic | Decided automatically |
|---|---|---|---|---|---|---|
| chatbot | 600 (26) | 0.993 (0.983 to 0.999) | 0.943 (0.884 to 0.987) | 1.00 (1.00 to 1.00) | 0.33 (0.22 to 0.46) | 97% (95% to 98%) |
| ecommerce | 600 (23) | 0.993 (0.979 to 1.000) | 0.974 (0.929 to 0.998) | 1.00 (1.00 to 1.00) | 0.71 (0.54 to 0.85) | 96% (91% to 99%) |
| hospital_admin | 600 (23) | 0.996 (0.989 to 0.999) | 0.925 (0.845 to 0.983) | 1.00 (1.00 to 1.00) | 0.18 (0.07 to 0.33) | 98% (97% to 99%) |
| voice_agent | 600 (22) | 0.982 (0.965 to 0.995) | 0.883 (0.809 to 0.950) | 1.00 (1.00 to 1.00) | 0.18 (0.08 to 0.28) | 86% (75% to 94%) |

| Industry | Successes called wrong | Wrong replies called success | Calls the text-only guard sent to the band |
|---|---|---|---|
| chatbot | 1 of 300 | 33 of 300 | 168 |
| ecommerce | 0 of 300 | 55 of 300 | 33 |
| hospital_admin | 0 of 300 | 120 of 300 | 191 |
| voice_agent | 0 of 300 | 122 of 300 | 117 |

A precision of 1.00 with an interval of 1.00 to 1.00 means no success in the test
split was called wrong automatically: the thresholds at a low expected share only call
replies wrong that are wrong beyond doubt. The cost of that caution is recall: at these
shares, sending a doubtful reply to review usually costs more than the expected loss of
missing it, so many wrong replies are called success.

**Money misattributed.** Each automatic mistake books a success's value as a penalty, or
the reverse.

| Industry | Misattributed by automatic mistakes, per 1,000 replies at the expected share | 95% interval |
|---|---|---|
| chatbot | ₹467 | ₹234 to ₹896 |
| ecommerce | $11 | $0 to $33 |
| hospital_admin | ₹111 | ₹25 to ₹274 |
| voice_agent | ₹189 | ₹36 to ₹412 |

**Reliability** for chatbot, at the expected share: p' against the share
actually wrong.

| Predicted band | Mean predicted | Observed share wrong | Examples |
|---|---|---|---|
| 0.0 to 0.1 | 0.00 | 0.00 | 330 |
| 0.2 to 0.3 | 0.24 | 1.00 | 2 |
| 0.8 to 0.9 | 0.81 | 0.74 | 62 |
| 0.9 to 1.0 | 1.00 | 1.00 | 206 |

## Monitoring the wrong share

The expected wrong share is an assumption, so each month the engine estimates it from
the replies it scored, by EM (Saerens, Latinne and Decaestecker 2002; with a calibrated
classifier, as Alexandari, Kundaje and Shrikumar 2020 recommend): re-weight every
reply's p_clean to the current estimate, take the mean, and repeat until it settles.
Review shows the estimate next to the assumption and says so when they are more than 2
points apart. On simulated traffic, against the share the simulator wrote:

| Industry | Month | Replies the classifier read | Assumed | Estimated by EM | True share |
|---|---|---|---|---|---|
| chatbot | 2026-09 | 13,398 | 4.5% | 8.8% | 4.4% |
| chatbot | 2026-10 | 29,988 | 4.5% | 9.0% | 4.6% |
| chatbot | 2026-11 | 28,590 | 4.5% | 9.0% | 4.6% |
| chatbot | 2026-12 | 14,527 | 4.5% | 8.6% | 4.3% |
| ecommerce | 2026-09 | 358 | 7.3% | 6.6% | 8.1% |
| ecommerce | 2026-10 | 906 | 7.3% | 5.9% | 7.5% |
| ecommerce | 2026-11 | 817 | 7.3% | 4.9% | 7.1% |
| ecommerce | 2026-12 | 367 | 7.3% | 4.6% | 6.5% |
| hospital_admin | 2026-09 | 1,472 | 1.2% | 0.9% | 1.0% |
| hospital_admin | 2026-10 | 3,256 | 1.2% | 1.1% | 1.4% |
| hospital_admin | 2026-11 | 2,981 | 1.2% | 0.8% | 1.1% |
| hospital_admin | 2026-12 | 1,574 | 1.2% | 1.1% | 1.2% |
| voice_agent | 2026-09 | 1,128 | 2.3% | 1.4% | 1.9% |
| voice_agent | 2026-10 | 2,443 | 2.3% | 2.9% | 2.5% |
| voice_agent | 2026-11 | 2,339 | 2.3% | 2.8% | 2.3% |
| voice_agent | 2026-12 | 1,178 | 2.3% | 2.7% | 2.4% |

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
correction from the corpus to traffic holds.

| Industry | Held-out simulated transactions | Accuracy | Wrong: precision / recall (support) | Test split's precision interval | Inside |
|---|---|---|---|---|---|
| chatbot | 29,678 | 0.992 | 0.88 / 0.97 (1206) | 1.00 to 1.00 | no |
| ecommerce | 422 | 0.986 | 1.00 / 0.78 (27) | 1.00 to 1.00 | yes |
| hospital_admin | 1,820 | 0.997 | 1.00 / 0.76 (25) | 1.00 to 1.00 | yes |
| voice_agent | 1,407 | 0.990 | 0.88 / 0.66 (32) | 1.00 to 1.00 | no |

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
- The review cost is one figure per industry. With the judge in front of the queue, a
  person sees only the disagreements, so the true cost of the band is lower and the
  thresholds are conservative.

## Reproduce

```
uv run python scripts/train.py              # corpus, model choice, calibration, thresholds, test
uv run python scripts/evaluate.py           # the whole chain on simulated traffic, scale 1
make judge-day                              # once a day: free-tier verdicts into the cache
uv run python scripts/evaluate_judge.py     # the judge on its sample, from the cache (no key)
uv run python scripts/ml_report.py          # this page
```

Training took 773 seconds on a laptop.
