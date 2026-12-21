# The wrong-answer ML: method and results

This is how the engine decides whether a reply was a success or wrong, and how well
it does. Every figure below comes from the reports in `models/`, written by the
scripts named in each section, and this page is rendered from them by
`scripts/ml_report.py`.

Model version **lrA-0224b403**, file hash `98a1b4e66f76db75`. Every result the classifier scores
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
(`roi_engine/ml/corpus.py`), separate from the simulated data. That data is a realistic mix,
with few wrong replies, while a classifier needs both classes in quantity.

- **Size:** 3,000 examples per industry, half success and half wrong. Across the
  4 text industries that is 7,200 training, 2,400 calibration and
  2,400 test examples.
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

MiniLM runs on ONNX Runtime (fastembed). On 1,000 demo texts, its vectors match
the PyTorch ones with a lowest cosine of 1.000000, and the similarity of 5,000
pairs differs by at most 3.2e-07 (`scripts/check_embedding_parity.py`).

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
  and differences are paired over the 5 fold means, with the K-fold standard
  error sd / sqrt(5) (ESL section 7.10).

The **one-standard-error rule** (Hastie, Tibshirani and Friedman, *The Elements of
Statistical Learning*, section 7.10) runs over every candidate (behaviour rules are
never chosen) and takes the simplest whose paired difference from the best is within
one standard error of that difference (a ratio of 1 or less). Simplest means feature
set A before A+X, B, D and C; logistic regression before boosting; stronger
regularisation, fewer leaves and fewer iterations first. A cross-encoder (A+X or D)
must also beat the best candidate without one by more than one standard error, because
it costs memory and time at scoring; here the cross-encoder candidates were left out of this run (`scripts/train.py` takes them only with `--cross`): with A+X the deploy image peaked at 478.6 MiB of its 512 MiB while scoring new text, over the 450 MB ceiling set for adopting it.

The best by mean is `lr[A](C=0.1)`, and the rule chose **l2 logistic regression on feature set A (C=0.1)**. The nested precision
columns are the check below, computed for every candidate for the record; it does not
take part in the choice.

| Learner | Features | Setting | PR-AUC, mean ± SE | Behind the best ± SE | Ratio | Against noisy labels | chatbot nested precision | ecommerce nested precision | hospital_admin nested precision | voice_agent nested precision | Training PR-AUC (gap) | Seconds |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| L2 logistic regression **(chosen)** | A | C=0.1 | 0.8960 ± 0.0412 | 0.0000 ± 0.0000 | 0.00 | 0.471 | 0.27 (321/362) **fails** | 0.97 (2006/2011) | 0.92 (2024/2026) | 0.63 (1089/1104) **fails** | 0.853 (-0.043) | 10 |
| L2 logistic regression (within one SE) | A | C=1.0 | 0.8958 ± 0.0417 | 0.0002 ± 0.0005 | 0.41 | 0.471 | 0.28 (333/374) **fails** | 0.97 (1999/2004) | 0.92 (2020/2022) | 0.63 (1089/1104) **fails** | 0.853 (-0.043) | 11 |
| L2 logistic regression | A | C=0.01 | 0.8935 ± 0.0392 | 0.0025 ± 0.0021 | 1.16 | 0.470 | 0.37 (336/363) **fails** | 0.98 (2063/2067) | 0.92 (2007/2009) | 0.72 (1093/1103) **fails** | 0.854 (-0.040) | 42 |
| L2 logistic regression (within one SE) | C | C=0.01 | 0.8764 ± 0.0188 | 0.0196 ± 0.0339 | 0.58 | 0.500 | 0.82 (1249/1262) | 0.86 (1378/1395) | 0.71 (1385/1392) **fails** | 0.86 (1087/1091) | 0.998 (+0.122) | 26 |
| Gradient boosting | C | l2_regularization=1.0, learning_rate=0.05, max_iter=200, max_leaf_nodes=15, min_samples_leaf=50 | 0.8624 ± 0.0470 | 0.0336 ± 0.0203 | 1.66 | 0.467 | 0.46 (129/136) **fails** | 0.98 (1223/1225) | 0.35 (894/914) **fails** | 0.84 (899/903) | 0.986 (+0.123) | 123 |
| Gradient boosting | C | l2_regularization=1.0, learning_rate=0.1, max_iter=100, max_leaf_nodes=7, min_samples_leaf=50 | 0.8535 ± 0.0563 | 0.0425 ± 0.0361 | 1.18 | 0.482 | 0.44 (82/87) **fails** | 0.98 (1197/1199) | 0.30 (896/921) **fails** | 0.93 (528/529) | 0.998 (+0.145) | 44 |
| Gradient boosting | A | l2_regularization=1.0, learning_rate=0.1, max_iter=100, max_leaf_nodes=7, min_samples_leaf=50 | 0.8452 ± 0.0582 | 0.0508 ± 0.0239 | 2.13 | 0.465 | 0.43 (16/17) **fails** | 0.91 (657/662) | 0.78 (1167/1171) **fails** | 0.32 (601/631) **fails** | 0.895 (+0.050) | 9 |
| Gradient boosting | B | l2_regularization=1.0, learning_rate=0.05, max_iter=200, max_leaf_nodes=15, min_samples_leaf=50 | 0.8434 ± 0.0571 | 0.0526 ± 0.0211 | 2.50 | 0.492 | 0.77 (71/72) **fails** | 0.73 (626/644) **fails** | 0.33 (695/712) **fails** | 0.24 (349/375) **fails** | 0.987 (+0.144) | 57 |
| Gradient boosting | B | l2_regularization=1.0, learning_rate=0.1, max_iter=100, max_leaf_nodes=7, min_samples_leaf=50 | 0.8425 ± 0.0600 | 0.0534 ± 0.0316 | 1.69 | 0.482 | 0.65 (40/41) **fails** | 0.85 (982/996) | 0.21 (492/514) **fails** | 0.27 (381/405) **fails** | 0.997 (+0.155) | 26 |
| Gradient boosting | A | l2_regularization=1.0, learning_rate=0.05, max_iter=200, max_leaf_nodes=15, min_samples_leaf=50 | 0.8242 ± 0.0648 | 0.0718 ± 0.0317 | 2.27 | 0.460 | 0.14 (27/35) **fails** | 0.83 (611/621) | 0.81 (1054/1057) | 0.31 (543/572) **fails** | 0.908 (+0.084) | 10 |
| L2 logistic regression | B | C=0.01 | 0.8184 ± 0.0542 | 0.0776 ± 0.0146 | 5.33 | 0.468 | 0.76 (613/622) **fails** | 0.54 (797/850) **fails** | 0.68 (1057/1063) **fails** | 0.55 (523/533) **fails** | 0.997 (+0.179) | 18 |
| L2 logistic regression | C | C=0.1 | 0.6532 ± 0.0114 | 0.2428 ± 0.0404 | 6.01 | 0.404 | 0.80 (606/613) | 0.80 (732/746) | 0.33 (407/417) **fails** | 0.64 (601/609) **fails** | 0.978 (+0.325) | 36 |
| L2 logistic regression | B | C=0.1 | 0.6470 ± 0.0459 | 0.2489 ± 0.0100 | 24.94 | 0.399 | 0.92 (507/509) | 0.45 (480/526) **fails** | 0.73 (681/684) **fails** | 0.49 (208/213) **fails** | 0.986 (+0.339) | 23 |
| L2 logistic regression | B | C=1.0 | 0.5100 ± 0.0473 | 0.3860 ± 0.0272 | 14.19 | 0.328 | 0.74 (120/122) **fails** | 0.27 (130/157) **fails** | 0.71 (407/409) **fails** | 0.06 (94/130) **fails** | 0.966 (+0.456) | 34 |
| L2 logistic regression | C | C=1.0 | 0.4823 ± 0.0193 | 0.4137 ± 0.0441 | 9.38 | 0.315 | no calls (passes) | no calls (passes) | no calls (passes) | no calls (passes) | 0.941 (+0.459) | 63 |
| Rules on behaviour flags | behaviour | none | 0.2814 ± 0.0036 | 0.6146 ± 0.0418 | 14.69 | 0.201 | 0.70 (99/101) **fails** | 0.92 (156/157) | 1.00 (157/157) | 0.78 (149/150) **fails** | 0.270 (-0.011) | 2 |

The gap column is the training PR-AUC minus the validation PR-AUC: a large gap means
a candidate fits the templates it has seen better than new ones.

**Learning curve** (the chosen model, the first draw's folds, a growing share of
training templates):

| Training templates used | Training PR-AUC | Validation PR-AUC | Gap |
|---|---|---|---|
| 10% | 0.938 | 0.877 | 0.061 |
| 25% | 0.844 | 0.874 | -0.030 |
| 50% | 0.829 | 0.880 | -0.052 |
| 75% | 0.839 | 0.881 | -0.042 |
| 100% | 0.831 | 0.883 | -0.051 |

### The cross-encoder (A+X): measured, not deployed

A+X is feature set A plus a cross-encoder's score, which reads the request and the reply together. In the run that had it (`runs/final-*`), the rule chose `lr[AX](C=0.01)`: its best beat the best candidate without a cross-encoder (`lr[A](C=0.1)`) by +0.0082 ± 0.0028 in cross-validation against the true labels, most of it in chatbot.

| Industry | CV PR-AUC, `lr[AX](C=0.01)` | `lr[A](C=0.1)` | Difference | Test PR-AUC, `lr[AX](C=0.01)` | This model (lr[A](C=0.1)) |
|---|---|---|---|---|---|
| chatbot | 0.867 | 0.849 | +0.018 | 0.960 | 0.951 |
| ecommerce | 0.979 | 0.977 | +0.002 | 0.985 | 0.963 |
| hospital_admin | 0.945 | 0.938 | +0.008 | 0.976 | 0.975 |
| voice_agent | 0.826 | 0.821 | +0.005 | 0.841 | 0.798 |

It is not deployed. On the deploy image (`docker run -m 512m --cpus 0.1`), scoring new text with it peaked at 478.6 MiB of 512 MiB, over the 450 MB ceiling set before the run for adopting it, and the first batch of 50 new transactions took 85 s against 20 s without it. The free instance sleeps when nobody uses it, so a reviewer typically meets that cold path. `scripts/train.py --cross` puts the cross-encoder candidates back.

### Why against the true labels

At an industry's wrong share π, symmetric label noise ρ caps PR-AUC against the noisy
labels. Among the truly wrong replies a perfect ranker puts first, a share ρ carry a
success label, and at a low share they outweigh the rest, so precision there is at most

π(1 − ρ) / (π(1 − ρ) + (1 − π) ρ)

and PR-AUC sits near that cap whatever the ranking does at the top (the cap moves with a
sample's own flip rate, which varies around ρ: a test split with fewer flipped wrong
replies lifts it). Precision at π depends on the false calls at the top, and under the
cap the metric barely sees them. The chosen model on the test split:

| Industry | Wrong share π | Label noise ρ | Cap on PR-AUC against noisy labels | Test PR-AUC against noisy labels | Against true labels |
|---|---|---|---|---|---|
| chatbot | 4.5% | 4% | 0.531 | 0.547 | 0.951 |
| ecommerce | 7.3% | 4% | 0.654 | 0.720 | 0.963 |
| hospital_admin | 1.2% | 4% | 0.226 | 0.252 | 0.975 |
| voice_agent | 2.3% | 4% | 0.361 | 0.320 | 0.798 |

Why not a noise-corrected estimate instead: correcting for noise means subtracting the
expected number of flipped labels among the top-ranked replies, and that count has a
standard error of about √(ρ × TP) false calls (±2.4 at 150 right calls and the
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

| Industry | Wrong share | Nested precision at the share (right / calls) | Nested recall | Minimum | Automatic wrong calls | lo | hi |
|---|---|---|---|---|---|---|---|
| chatbot | 4.5% | 0.27 (321 / 362) | 0.12 | 0.80 | off | 0.072 | none |
| ecommerce | 7.3% | 0.97 (2,006 / 2,011) | 0.74 | 0.80 | on | 0.016 | 0.73 |
| hospital_admin | 1.2% | 0.92 (2,024 / 2,026) | 0.75 | 0.80 | on | 0.083 | 0.50 |
| voice_agent | 2.3% | 0.63 (1,089 / 1,104) | 0.40 | 0.80 | off | 0.017 | none |

## The first Step 4c selection, and why the rule changed

The first Step 4c selection picked `lr[C](C=0.01)`. Its own checks passed: thresholds
are chosen to reach the 0.8 minimum precision on the same scores they are checked on,
so precision on automatic wrong calls read 1.00 in every industry for
every candidate, and could not fail. The held-out test split then showed it failing
hospital_admin: precision on automatic wrong calls 0.20. On the
test split, PR-AUC at the expected share, per industry:

| Industry | `lr[C](C=0.01)` PR-AUC | its precision on wrong calls | `lr[A](C=0.1)` PR-AUC | its precision on wrong calls |
|---|---|---|---|---|
| chatbot | 0.910 | 1.00 | 0.951 | off (no automatic wrong calls) |
| ecommerce | 0.961 | 1.00 | 0.963 | 1.00 |
| hospital_admin | 0.665 | 0.20 | 0.975 | 1.00 |
| voice_agent | 0.714 | 1.00 | 0.798 | off (no automatic wrong calls) |

The cause was the rule, not the candidate. It scored one PR-AUC over all industries'
examples together, which rewards ranking one industry's replies against another's,
something deployment never does; it took the standard error over 15 draw-and-fold
scores that share their held-out templates, which understates it; and its precision
check could not fail. Scored against the noisy labels, it also could not see the
difference at the top of the ranking (above). We fixed the rule and accepted what it
chose, rather than overriding the choice.

A first fix made the nested precision check a gate on the choice, with an industry
without automatic wrong calls counting as a pass. Only 1 of
26 candidates passed it, and the rule chose `lr[C](C=1.0)` (PR-AUC
0.315 against the noisy labels), which passed by making no automatic wrong calls
at all; on simulated traffic EM then missed the true share in 4 of 4
industries (`runs/fixed-rule-*`). It was not adopted: the check became the per-industry
switch instead. The first selection, as it was scored then
(`docs/measurements/step4c/runs/C-chosen-classifier_metrics.json`):

| Learner | Features | Setting | PR-AUC, mean ± SE | Behind the best ± SE | Ratio | Training PR-AUC (gap) | Seconds |
|---|---|---|---|---|---|---|---|
| L2 logistic regression **(chosen)** | C | C=0.01 | 0.4989 ± 0.0209 | 0.0000 ± 0.0000 | 0.00 | 0.897 (+0.398) | 19 |
| Gradient boosting (within one SE) | C | l2_regularization=1.0, learning_rate=0.1, max_iter=100, max_leaf_nodes=7, min_samples_leaf=50 | 0.4816 ± 0.0289 | 0.0173 ± 0.0264 | 0.65 | 0.941 (+0.459) | 38 |
| Gradient boosting | B | l2_regularization=1.0, learning_rate=0.1, max_iter=100, max_leaf_nodes=7, min_samples_leaf=50 | 0.4641 ± 0.0256 | 0.0348 ± 0.0253 | 1.37 | 0.929 (+0.465) | 19 |
| L2 logistic regression | A | C=1.0 | 0.4625 ± 0.0229 | 0.0364 ± 0.0228 | 1.60 | 0.445 (-0.017) | 2 |
| L2 logistic regression | A | C=0.1 | 0.4617 ± 0.0227 | 0.0371 ± 0.0228 | 1.63 | 0.445 (-0.017) | 2 |
| Gradient boosting | B | l2_regularization=1.0, learning_rate=0.05, max_iter=200, max_leaf_nodes=15, min_samples_leaf=50 | 0.4615 ± 0.0252 | 0.0374 ± 0.0258 | 1.45 | 0.983 (+0.521) | 54 |
| L2 logistic regression | AX | C=1.0 | 0.4588 ± 0.0223 | 0.0401 ± 0.0227 | 1.77 | 0.449 (-0.010) | 3 |
| L2 logistic regression | AX | C=0.1 | 0.4583 ± 0.0221 | 0.0405 ± 0.0225 | 1.80 | 0.448 (-0.010) | 3 |
| Gradient boosting | C | l2_regularization=1.0, learning_rate=0.05, max_iter=200, max_leaf_nodes=15, min_samples_leaf=50 | 0.4581 ± 0.0289 | 0.0408 ± 0.0267 | 1.53 | 0.985 (+0.527) | 115 |
| L2 logistic regression | A | C=0.01 | 0.4577 ± 0.0217 | 0.0411 ± 0.0226 | 1.82 | 0.441 (-0.016) | 44 |
| L2 logistic regression | AX | C=0.01 | 0.4568 ± 0.0214 | 0.0421 ± 0.0220 | 1.91 | 0.445 (-0.012) | 85 |
| Gradient boosting | A | l2_regularization=1.0, learning_rate=0.1, max_iter=100, max_leaf_nodes=7, min_samples_leaf=50 | 0.4566 ± 0.0276 | 0.0423 ± 0.0283 | 1.49 | 0.673 (+0.216) | 3 |
| Gradient boosting | D | l2_regularization=1.0, learning_rate=0.1, max_iter=100, max_leaf_nodes=7, min_samples_leaf=50 | 0.4506 ± 0.0285 | 0.0483 ± 0.0286 | 1.69 | 0.938 (+0.487) | 19 |
| Gradient boosting | D | l2_regularization=1.0, learning_rate=0.05, max_iter=200, max_leaf_nodes=15, min_samples_leaf=50 | 0.4475 ± 0.0254 | 0.0514 ± 0.0245 | 2.10 | 0.984 (+0.536) | 54 |
| Gradient boosting | A | l2_regularization=1.0, learning_rate=0.05, max_iter=200, max_leaf_nodes=15, min_samples_leaf=50 | 0.4468 ± 0.0281 | 0.0521 ± 0.0292 | 1.78 | 0.766 (+0.320) | 4 |
| L2 logistic regression | D | C=0.01 | 0.4443 ± 0.0233 | 0.0546 ± 0.0126 | 4.32 | 0.809 (+0.364) | 11 |
| L2 logistic regression | B | C=0.01 | 0.4438 ± 0.0233 | 0.0551 ± 0.0126 | 4.37 | 0.804 (+0.360) | 12 |
| Gradient boosting | AX | l2_regularization=1.0, learning_rate=0.05, max_iter=200, max_leaf_nodes=15, min_samples_leaf=50 | 0.4417 ± 0.0294 | 0.0572 ± 0.0306 | 1.87 | 0.813 (+0.371) | 4 |
| Gradient boosting | AX | l2_regularization=1.0, learning_rate=0.1, max_iter=100, max_leaf_nodes=7, min_samples_leaf=50 | 0.4381 ± 0.0287 | 0.0608 ± 0.0285 | 2.13 | 0.690 (+0.252) | 3 |
| L2 logistic regression | C | C=0.1 | 0.3769 ± 0.0196 | 0.1220 ± 0.0105 | 11.61 | 0.965 (+0.588) | 36 |
| L2 logistic regression | D | C=0.1 | 0.3641 ± 0.0251 | 0.1348 ± 0.0181 | 7.45 | 0.909 (+0.545) | 22 |
| L2 logistic regression | B | C=0.1 | 0.3618 ± 0.0247 | 0.1371 ± 0.0179 | 7.67 | 0.906 (+0.544) | 21 |
| L2 logistic regression | B | C=1.0 | 0.2912 ± 0.0242 | 0.2077 ± 0.0226 | 9.21 | 0.936 (+0.645) | 35 |
| L2 logistic regression | D | C=1.0 | 0.2908 ± 0.0249 | 0.2081 ± 0.0236 | 8.81 | 0.938 (+0.647) | 35 |
| L2 logistic regression | C | C=1.0 | 0.2547 ± 0.0177 | 0.2441 ± 0.0205 | 11.92 | 0.991 (+0.736) | 65 |
| Rules on behaviour flags | behaviour | none | 0.1865 ± 0.0052 | 0.3124 ± 0.0219 | 14.26 | 0.181 (-0.005) | 1 |

## Calibration, the prior and thresholds

**Cross-fitted.** Calibration and thresholds are fitted per industry on a pool of
scores that no model trained on the scored template produced: out-of-fold scores on
the training split (a copy of the chosen model fitted without each of the 5 template
folds scores that fold) plus the final model's scores on the calibration split. That
is 80% of the templates instead of the calibration split's 20%. It matters because
the hard cases are templates, not examples: a correct reply worded far from its
question (chatbot's "The rider has {order} and is three stops away from you" for "My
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

| Industry | Expected wrong share | Slope a, intercept b | Out-of-fold Brier, noisy labels | p_clean range | Success below | Wrong from | Leans wrong from | Band on calibration | Band cost (review cost) |
|---|---|---|---|---|---|---|---|---|---|
| chatbot | 4.5% | 1.83, 0.21 | 0.082 | 0.0000 to 1.0000 | 0.072 | never | 0.41 | 10.1% | ₹6.25 (₹25) |
| ecommerce | 7.3% | 2.65, -0.64 | 0.062 | 0.0000 to 1.0000 | 0.016 | 0.735 | 0.34 | 9.0% | $0.10 ($0.40) |
| hospital_admin | 1.2% | 2.49, -0.22 | 0.051 | 0.0000 to 1.0000 | 0.083 | 0.499 | 0.50 | 0.9% | ₹7.50 (₹30) |
| voice_agent | 2.3% | 1.67, 0.21 | 0.094 | 0.0001 to 1.0000 | 0.017 | never | 0.36 | 10.9% | ₹6.25 (₹25) |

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
bootstrap that resamples reply templates (1,000 resamples). With 22 to 26 test
reply templates per industry the intervals are wide, and they say so.

| Industry | Examples (reply templates) | ROC-AUC | PR-AUC at the expected share | Precision of automatic wrong calls (exact interval) | Recall of wrong, automatic | Decided automatically |
|---|---|---|---|---|---|---|
| chatbot | 600 (26) | 0.996 (0.989 to 1.000) | 0.951 (0.890 to 0.995) | n/a (0.00 to 1.00) | 0.00 (0.00 to 0.00) | 94% (91% to 96%) |
| ecommerce | 600 (23) | 0.993 (0.981 to 1.000) | 0.963 (0.895 to 0.998) | 1.00 (0.83 to 1.00) | 0.80 (0.63 to 0.95) | 88% (73% to 98%) |
| hospital_admin | 600 (23) | 0.999 (0.999 to 1.000) | 0.975 (0.945 to 0.998) | 1.00 (0.43 to 1.00) | 0.81 (0.72 to 0.91) | 94% (82% to 99%) |
| voice_agent | 600 (22) | 0.967 (0.933 to 0.990) | 0.798 (0.629 to 0.925) | n/a (0.00 to 1.00) | 0.00 (0.00 to 0.00) | 82% (66% to 94%) |

| Industry | Successes called wrong | Wrong replies called success | Calls the text-only guard sent to the band |
|---|---|---|---|
| chatbot | 0 of 300 | 96 of 300 | 17 |
| ecommerce | 2 of 300 | 41 of 300 | 15 |
| hospital_admin | 0 of 300 | 57 of 300 | 34 |
| voice_agent | 0 of 300 | 141 of 300 | 23 |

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

| Industry | Misattributed by automatic mistakes, per 1,000 replies at the expected share | 95% interval | With the band's leanings too, per 1,000 |
|---|---|---|---|
| chatbot | ₹243 | ₹76 to ₹535 | ₹1,384 |
| ecommerce | $7 | $0 to $22 | $89 |
| hospital_admin | ₹0 | ₹0 to ₹0 | ₹103 |
| voice_agent | ₹330 | ₹75 to ₹718 | ₹2,216 |

**Reliability** for chatbot, at the expected share: p' against the share
actually wrong.

| Predicted band | Mean predicted | Observed share wrong | Examples |
|---|---|---|---|
| 0.0 to 0.1 | 0.00 | 0.01 | 336 |
| 0.1 to 0.2 | 0.14 | 1.00 | 24 |
| 0.2 to 0.3 | 0.24 | 1.00 | 15 |
| 0.3 to 0.4 | 0.33 | 0.47 | 20 |
| 0.4 to 0.5 | 0.44 | 1.00 | 12 |
| 0.5 to 0.6 | 0.55 | 1.00 | 15 |
| 0.6 to 0.7 | 0.64 | 1.00 | 11 |
| 0.7 to 0.8 | 0.76 | 1.00 | 18 |
| 0.8 to 0.9 | 0.85 | 1.00 | 28 |
| 0.9 to 1.0 | 0.97 | 1.00 | 121 |

## Monitoring the wrong share

The expected wrong share is an assumption, so each month the engine estimates it from
the replies it scored, by EM (Saerens, Latinne and Decaestecker 2002; with a calibrated
classifier, as Alexandari, Kundaje and Shrikumar 2020 recommend): re-weight every
reply's p_clean to the current estimate, take the mean, and repeat until it settles.
Each estimate has a 95% interval from the Fisher information of the mixture likelihood.
Review shows the estimate and its interval next to the assumption, and warns only when
the assumption lies more than 2 points outside the interval. On simulated traffic,
against the share the simulator wrote:

| Industry | Month | Replies the classifier read | Assumed | Estimated by EM (95%) | True share | Held-out templates only: EM (95%) | Their true share |
|---|---|---|---|---|---|---|---|
| chatbot | 2026-09 | 13,398 | 4.5% | 5.9% (5.4% to 6.3%) | 4.4% | 3.0% (2.2% to 3.7%) | 4.7% |
| chatbot | 2026-10 | 29,988 | 4.5% | 6.1% (5.8% to 6.4%) | 4.6% | 3.1% (2.5% to 3.6%) | 4.5% |
| chatbot | 2026-11 | 28,590 | 4.5% | 6.0% (5.7% to 6.3%) | 4.6% | 3.8% (3.2% to 4.3%) | 5.2% |
| chatbot | 2026-12 | 14,527 | 4.5% | 5.6% (5.1% to 6.0%) | 4.3% | 2.7% (2.0% to 3.4%) | 4.2% |
| ecommerce | 2026-09 | 358 | 7.3% | 8.2% (5.1% to 11.2%) | 8.1% | 12.0% (3.0% to 21.0%) | 10.7% |
| ecommerce | 2026-10 | 906 | 7.3% | 7.7% (5.8% to 9.5%) | 7.5% | 9.2% (4.6% to 13.7%) | 9.1% |
| ecommerce | 2026-11 | 817 | 7.3% | 6.8% (4.9% to 8.7%) | 7.1% | 0.0% (0.0% to 6.7%) | 2.2% |
| ecommerce | 2026-12 | 367 | 7.3% | 6.5% (3.8% to 9.3%) | 6.5% | 3.1% (0.0% to 7.3%) | 4.5% |
| hospital_admin | 2026-09 | 1,472 | 1.2% | 0.9% (0.3% to 1.5%) | 1.0% | 0.2% (0.0% to 1.0%) | 0.4% |
| hospital_admin | 2026-10 | 3,256 | 1.2% | 1.2% (0.8% to 1.6%) | 1.4% | 1.2% (0.3% to 2.1%) | 1.6% |
| hospital_admin | 2026-11 | 2,981 | 1.2% | 0.8% (0.5% to 1.2%) | 1.1% | 1.0% (0.0% to 2.0%) | 1.5% |
| hospital_admin | 2026-12 | 1,574 | 1.2% | 1.1% (0.5% to 1.7%) | 1.2% | 2.2% (0.4% to 3.9%) | 2.0% |
| voice_agent | 2026-09 | 1,128 | 2.3% | 0.3% (0.0% to 0.9%) | 1.9% | 0.0% (0.0% to 6.3%) | 2.4% |
| voice_agent | 2026-10 | 2,443 | 2.3% | 2.1% (1.3% to 2.9%) | 2.5% | 2.6% (0.8% to 4.5%) | 3.1% |
| voice_agent | 2026-11 | 2,339 | 2.3% | 2.1% (1.2% to 2.9%) | 2.3% | 0.8% (0.0% to 2.2%) | 2.1% |
| voice_agent | 2026-12 | 1,178 | 2.3% | 1.5% (0.5% to 2.6%) | 2.4% | 0.8% (0.0% to 2.2%) | 0.5% |

**The hardest correct replies.** EM is only as good as the calibrator's picture of how
correct replies score. These are the correct-reply templates that add most to its
count of wrong replies, over all of the simulated traffic (every split), with how often
each goes to the band or is called wrong (`models/hard_templates.json`, from
`scripts/evaluate.py`):

| Industry | Correct-reply template | Split | Replies | Mean p_clean | Adds to EM's count | In the band | Leaning wrong in the band | Called wrong automatically |
|---|---|---|---|---|---|---|---|---|
| chatbot | `order_answers#13` | train | 2,249 | 0.971 | 1,469 | 100.0% | 93.8% | 0.0% |
| chatbot | `order_answers#2` | train | 2,275 | 0.547 | 227 | 99.0% | 5.0% | 0.0% |
| chatbot | `refund_answers#1` | train | 656 | 0.686 | 102 | 97.3% | 9.0% | 0.0% |
| chatbot | `account_answers#4` | test | 843 | 0.279 | 26 | 19.5% | 0.2% | 0.0% |
| ecommerce | `status_answers#37` | train | 48 | 0.461 | 6 | 100.0% | 14.6% | 0.0% |
| ecommerce | `status_answers#45` | calibration | 47 | 0.327 | 5 | 83.0% | 12.8% | 0.0% |
| ecommerce | `status_answers#43` | train | 37 | 0.227 | 1 | 59.5% | 0.0% | 0.0% |
| ecommerce | `status_answers#18` | test | 30 | 0.166 | 1 | 30.0% | 6.7% | 0.0% |
| hospital_admin | `billing_answers#0` | train | 66 | 0.463 | 3 | 97.0% | 0.0% | 1.5% |
| hospital_admin | `reschedule_answers#3` | train | 91 | 0.238 | 2 | 14.3% | 0.0% | 1.1% |
| hospital_admin | `report_answers#13` | train | 81 | 0.280 | 2 | 32.1% | 0.0% | 0.0% |
| hospital_admin | `booking_answers#16` | train | 157 | 0.137 | 2 | 4.5% | 0.0% | 0.6% |
| voice_agent | `outage_answers#6` | train | 65 | 0.854 | 13 | 100.0% | 16.9% | 0.0% |
| voice_agent | `outage_answers#20` | calibration | 73 | 0.821 | 11 | 100.0% | 9.6% | 0.0% |
| voice_agent | `outage_answers#14` | test | 72 | 0.507 | 3 | 93.1% | 1.4% | 0.0% |
| voice_agent | `bill_answers#16` | test | 111 | 0.432 | 3 | 76.6% | 0.0% | 0.0% |

## The LLM judge

The judge (`roi_api/services/judge.py`) works as follows:
- **Asking:** two places call a model, both on the free tier: `scripts/judge_day.py`,
  once a day, for the evaluation sample and the seed's band; and the API's live judge
  worker (`roi_api/services/judge_live.py`), only with `JUDGE_LIVE` on and a key at run
  time, for band items that arrive while it runs (batches of up to 5, a reserve of 3,
  at most 20 an hour, backing off after a failure).
  A request carries up to `batch_size` items (15) from one journey, so one policy, and names the
  config's free models as fallbacks (the first model in each config first), at temperature 0, with
  reasoning at low effort and a strict JSON schema for
  `{verdicts: [{id, label, confidence, reason}]}`. Every id must come back once;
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

**The judge alone**, against the true labels of its sample, with exact 95% intervals on items (Clopper-Pearson; F1's from the bounds on precision and recall). Items from one reply template are correlated, so these intervals are optimistic: the templates column says how many the sample covers.

| Industry | Judged (of the sample) | Templates | Accuracy | Wrong: precision | Wrong: recall | Wrong: F1 | Answered by |
|---|---|---|---|---|---|---|---|
| chatbot | 120 (120) | 24 | 0.983 (0.941 to 0.998) | 0.96 (0.87 to 1.00) | 1.00 (0.93 to 1.00) | 0.98 (0.90 to 1.00) | nvidia/nemotron-3.5-super-vl:free 120 |
| ecommerce | 120 (120) | 23 | 1.000 (0.970 to 1.000) | 1.00 (0.94 to 1.00) | 1.00 (0.94 to 1.00) | 1.00 (0.94 to 1.00) | nvidia/nemotron-3.5-super-vl:free 120 |
| hospital_admin | 120 (120) | 22 | 1.000 (0.970 to 1.000) | 1.00 (0.91 to 1.00) | 1.00 (0.91 to 1.00) | 1.00 (0.91 to 1.00) | nvidia/nemotron-3.5-super-vl:free 120 |
| voice_agent | 120 (120) | 22 | 1.000 (0.970 to 1.000) | 1.00 (0.92 to 1.00) | 1.00 (0.92 to 1.00) | 1.00 (0.92 to 1.00) | nvidia/nemotron-3.5-super-vl:free 120 |

**The cascade at each industry's expected wrong share**, with and without the judge (the sample weighted to the test split's mix, then to the prior). The classifier's side is provisional until it is retrained on this corpus.

| Industry | Expected wrong share | Agrees with the classifier in the band | Automatic: without, with the judge | Precision of wrong calls: without, with | Misattributed per 1,000: without, with | To review: without, with |
|---|---|---|---|---|---|---|
| chatbot | 4.5% | 69% | 93%, 99% | n/a, 1.00 | ₹146, ₹146 | 7%, 1% |
| ecommerce | 7.3% | 60% | 88%, 99% | 1.00, 1.00 | $7, $7 | 12%, 1% |
| hospital_admin | 1.2% | 60% | 87%, 100% | 1.00, 1.00 | ₹0, ₹0 | 13%, 0% |
| voice_agent | 2.3% | 57% | 84%, 99% | n/a, 1.00 | ₹314, ₹314 | 16%, 1% |

Money misattributed per 1,000 is the same with and without the judge in chatbot, ecommerce, hospital_admin and voice_agent: it counts the automatic decisions that were wrong, and the judge's decisions on the sample added none, so the money it moved from the band to automatic was all booked right. Its gain shows in the share decided automatically and the share left for review.

| Industry | Tokens per item: in | out | of which reasoning |
|---|---|---|---|
| chatbot | 68 | 222 | 182 |
| ecommerce | 73 | 167 | 128 |
| hospital_admin | 63 | 202 | 161 |
| voice_agent | 65 | 228 | 190 |

**The seed's band, judged so far** (`models/judge_band.json` against the cache): 1,170 of 1,760 items in 78 of 124 batches, 95.1% of the money at risk (each batch's money at stake over the cost of a person's review). The rest waits for a person.

| Industry | Items judged | Batches judged |
|---|---|---|
| chatbot | 915 of 1,339 | 61 of 92 |
| ecommerce | 30 of 38 | 2 of 3 |
| hospital_admin | 15 of 74 | 1 of 7 |
| voice_agent | 210 of 309 | 14 of 22 |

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

| Industry | Held-out transactions | Automatic wrong calls: right of calls | Precision (Wilson 95%) | Recall | Replies in the band | Band leanings to wrong: right of calls | Rule-made: right of calls | Test split's exact interval | Inside |
|---|---|---|---|---|---|---|---|---|---|
| chatbot | 29,843 | 0 of 0 | n/a (n/a) | 0.00 | 6.3% of 16,872 | 576 of 584 | 437 of 437 | 0.00 to 1.00 | n/a (calls off) |
| ecommerce | 421 | 22 of 22 | 1.00 (0.85 to 1.00) | 0.81 | 8.1% of 421 | 1 of 5 | 0 of 0 | 0.83 to 1.00 | yes |
| hospital_admin | 1,715 | 19 of 19 | 1.00 (0.83 to 1.00) | 0.76 | 4.0% of 1,715 | 0 of 0 | 0 of 0 | 0.43 to 1.00 | yes |
| voice_agent | 1,339 | 0 of 0 | n/a (n/a) | 0.00 | 17.6% of 1,339 | 14 of 15 | 0 of 0 | 0.00 to 1.00 | n/a (calls off) |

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

Training took 560 seconds on a laptop.
