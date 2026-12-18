# The wrong-answer ML: method and results

This is how the engine decides whether a reply was a success or wrong, and how well
it does. Every figure below comes from the reports in `models/`, written by the
scripts named in each section, and this page is rendered from them by
`scripts/ml_report.py`.

Model version **gbm-a902db21**, file hash `534eca0be0859d2e`. Every result the classifier scores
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
  (`classification.ml.corpus`). Across the 4 text industries that is
  7,135 training, 2,380 calibration and 2,485 test examples.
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

MiniLM runs on ONNX Runtime (fastembed). On 1,000 demo texts, its vectors match
the PyTorch ones with a lowest cosine of 1.000000, and the similarity of 5,000
pairs differs by at most 3.2e-07 (`scripts/check_embedding_parity.py`).

## Choosing the model

Every candidate was scored by 5-fold cross-validation on the **training split only**,
grouped by reply template, by PR-AUC with wrong as the positive class. The best by
that score is the model: **gradient boosting**, at 0.926.

| Model | Best setting | Grouped-CV PR-AUC | Spread across folds |
|---|---|---|---|
| Rules on behaviour flags | none | 0.762 | ±0.034 |
| TF-IDF, logistic regression | C=0.3 | 0.545 | ±0.041 |
| Shared L2 logistic regression | C=0.01 | 0.916 | ±0.014 |
| Gradient boosting | l2_regularization=1.0, learning_rate=0.1, max_leaf_nodes=15, min_samples_leaf=50 | 0.926 | ±0.016 |

- **TF-IDF** sees the words of the request and the reply, but not whether one answers
  the other; the embeddings and their cosine do.
- **Rules on behaviour alone** reach a fair score, which is why behaviour is not
  allowed to decide on its own (below).
- **The shared logistic regression** and gradient boosting are close; the agreed rule
  picks the higher score, and docs and DECISIONS.md show both.

**Learning curve** (the chosen model, the same grouped folds, a growing share of
training templates):

| Training templates used | Training PR-AUC | Validation PR-AUC | Gap |
|---|---|---|---|
| 10% | 1.000 | 0.889 | 0.111 |
| 25% | 1.000 | 0.885 | 0.114 |
| 50% | 1.000 | 0.899 | 0.101 |
| 75% | 0.999 | 0.917 | 0.083 |
| 100% | 0.999 | 0.926 | 0.072 |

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

| Industry | Calibration | Out-of-fold Brier (isotonic, Platt) | Success below | Wrong from | Band on calibration | Review cost |
|---|---|---|---|---|---|---|
| chatbot | isotonic | 0.082, 0.084 | 0.15 | 0.73 | 19% | ₹25 |
| ecommerce | platt | 0.076, 0.074 | 0.05 | 0.91 | 55% | $0.40 |
| hospital_admin | isotonic | 0.051, 0.052 | 0.62 | 0.62 | 0% | ₹30 |
| voice_agent | platt | 0.078, 0.075 | 0.10 | 0.87 | 24% | ₹25 |

**Behaviour never decides alone.** A text-only twin of the model, with no behaviour
columns, must lean the same way for an automatic call. Otherwise the transaction goes
to the band, so behaviour can move a call into the band but never make one.

## Results on held-out templates

Scored once, at the end, on the test split. The 95% intervals come from a cluster
bootstrap that resamples reply templates (1,000 resamples), because templates, not
single replies, are what differs between splits. With 7 to 19 test reply templates
per industry the intervals are wide, and they say so.

| Industry | Examples (reply templates) | PR-AUC | Brier | Precision of automatic wrong calls | Recall of wrong, automatic | Decided automatically |
|---|---|---|---|---|---|---|
| chatbot | 628 (19) | 0.93 (0.88 to 0.96) | 0.08 (0.06 to 0.11) | 0.96 (0.93 to 0.98) | 0.83 (0.72 to 0.93) | 78% (67% to 87%) |
| ecommerce | 642 (7) | 0.97 (0.89 to 0.99) | 0.04 (0.02 to 0.05) | 0.97 (0.94 to 1.00) | 0.96 (0.84 to 0.99) | 52% (23% to 84%) |
| hospital_admin | 596 (11) | 0.94 (0.86 to 0.97) | 0.07 (0.04 to 0.10) | 0.95 (0.91 to 0.97) | 0.89 (0.76 to 0.97) | 96% (93% to 99%) |
| voice_agent | 619 (9) | 0.91 (0.90 to 0.93) | 0.07 (0.06 to 0.08) | 0.94 (0.91 to 0.96) | 0.83 (0.65 to 0.95) | 86% (75% to 96%) |

At a 0.5 cut-off, precision (P), recall (R) and F1 by class, and the confusion matrix:

| Industry | Success P / R / F1 | Wrong P / R / F1 | Confusion: success called wrong | Confusion: wrong called success |
|---|---|---|---|---|
| chatbot | 0.87 / 0.95 / 0.91 | 0.94 / 0.86 / 0.90 | 17 of 310 | 43 of 318 |
| ecommerce | 0.96 / 0.97 / 0.97 | 0.97 / 0.96 / 0.97 | 9 of 307 | 12 of 335 |
| hospital_admin | 0.89 / 0.94 / 0.91 | 0.94 / 0.89 / 0.92 | 17 of 284 | 33 of 312 |
| voice_agent | 0.92 / 0.92 / 0.92 | 0.92 / 0.93 / 0.92 | 25 of 298 | 24 of 321 |

**Money misattributed.** Each automatic mistake books a success's value as a penalty,
or the reverse. The test corpus is half wrong replies, so these figures are far above
what the demo's mix would show; they compare industries and models, not dashboards.

| Industry | Misattributed by automatic mistakes, per 1,000 test transactions | 95% interval | Text-only guard held back |
|---|---|---|---|
| chatbot | ₹4,643 | ₹2,947 to ₹6,897 | 0 calls |
| ecommerce | $77 | $8 to $179 | 0 calls |
| hospital_admin | ₹12,995 | ₹6,017 to ₹21,094 | 22 calls |
| voice_agent | ₹13,110 | ₹9,268 to ₹16,978 | 0 calls |

**Reliability** for ecommerce: the calibrated probability against the share
actually wrong.

| Predicted band | Mean predicted | Observed share wrong | Examples |
|---|---|---|---|
| 0.0 to 0.1 | 0.08 | 0.02 | 138 |
| 0.1 to 0.2 | 0.14 | 0.04 | 143 |
| 0.2 to 0.3 | 0.24 | 0.05 | 20 |
| 0.3 to 0.4 | 0.35 | 0.29 | 7 |
| 0.4 to 0.5 | 0.43 | 0.00 | 2 |
| 0.8 to 0.9 | 0.86 | 1.00 | 2 |
| 0.9 to 1.0 | 0.97 | 0.97 | 330 |

## The LLM judge

The judge (`roi_api/services/judge.py`) works as follows:
- **Asking:** only `scripts/judge_day.py` calls a model, once a day on the free tier.
  A request carries up to 10 items from one journey, so one policy, and names the
  config's free models as fallbacks (the model in each config first), at temperature 0, with
  reasoning at low effort and a strict JSON schema for
  `{verdicts: [{id, label, confidence, reason}]}`. Every id must come back once;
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

**The judge alone**, against the true labels of its sample, with 95% cluster-bootstrap intervals over reply templates:

| Industry | Judged (of the sample) | Accuracy | Wrong: precision | Wrong: recall | Wrong: F1 | Answered by |
|---|---|---|---|---|---|---|
| chatbot | 120 (120) | 0.983 (0.946 to 1.000) | 1.00 (1.00 to 1.00) | 0.97 (0.89 to 1.00) | 0.98 (0.94 to 1.00) | liquid/lfm-3-1.7b:free 10, nvidia/nemotron-3.5-super-vl:free 60, z-ai/glm-5.3:free 50 |
| ecommerce | 120 (120) | 0.992 (0.973 to 1.000) | 1.00 (1.00 to 1.00) | 0.98 (0.94 to 1.00) | 0.99 (0.97 to 1.00) | liquid/lfm-3-1.7b:free 60, nvidia/nemotron-3.5-super-vl:free 60 |
| hospital_admin | 120 (120) | 0.908 (0.767 to 0.992) | 0.86 (0.66 to 0.99) | 0.98 (0.94 to 1.00) | 0.91 (0.79 to 0.99) | liquid/lfm-3-1.7b:free 60, nvidia/nemotron-3.5-super-vl:free 20, z-ai/glm-5.3:free 40 |
| voice_agent | 100 (120) | 0.890 (0.789 to 0.974) | 0.85 (0.66 to 1.00) | 0.94 (0.83 to 1.00) | 0.89 (0.77 to 0.97) | liquid/lfm-3-1.7b:free 50, nvidia/nemotron-3.5-super-vl:free 40, z-ai/glm-5.3:free 10 |

**The cascade at each industry's expected wrong share**, with and without the judge (the sample weighted to the test split's mix, then to the prior). The classifier's side is provisional until it is retrained on this corpus.

| Industry | Expected wrong share | Agrees with the classifier in the band | Automatic: without, with the judge | Precision of wrong calls: without, with | Misattributed per 1,000: without, with | To review: without, with |
|---|---|---|---|---|---|---|
| chatbot | 4.5% | 78% | 76%, 97% | 1.00, 1.00 | ₹0, ₹167 | 24%, 3% |
| ecommerce | 7.3% | 84% | 12%, 92% | 1.00, 1.00 | $0, $0 | 88%, 8% |
| hospital_admin | 1.2% | 100% | 98%, 100% | 0.36, 0.36 | ₹1,927, ₹1,927 | 2%, 0% |
| voice_agent | 2.3% | 76% | 67%, 86% | 1.00, 1.00 | ₹102, ₹102 | 33%, 14% |

| Industry | Tokens per item: in | out | of which reasoning |
|---|---|---|---|
| chatbot | 70 | 194 | 159 |
| ecommerce | 77 | 219 | 182 |
| hospital_admin | 68 | 218 | 182 |
| voice_agent | 70 | 253 | 217 |

## The whole chain on demo data

`scripts/evaluate.py` scores the demo data with rules, loop detection and the
classifier, against the outcome each recipe was written to produce. The held-out
transactions are those whose reply came from a test template, plus a stable quarter
of those with no reply text.

| Industry | Held-out demo transactions | Accuracy | Macro F1 | Wrong: P / R | Decided by rules, classifier |
|---|---|---|---|---|---|
| chatbot | 7,344 | 0.988 | 0.974 | 0.81 / 0.97 | 43%, 57% |
| ecommerce | 91 | 0.978 | 0.923 | 0.75 / 1.00 | 0%, 100% |
| hospital_admin | 426 | 0.995 | 0.927 | 0.75 / 1.00 | 0%, 100% |
| voice_agent | 342 | 0.965 | 0.741 | 0.33 / 1.00 | 0%, 100% |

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
  7 to 19 reply templates per industry. Real labelled conversations would replace it,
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

Training took 332 seconds on a laptop.
