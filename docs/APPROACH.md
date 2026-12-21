# Approach

## The framing

The statement asks what each transaction returns. That needs three things that are usually missing, measured per transaction:
- **how it ended:** success, wrong, looped, errored or no answer;
- **what it cost:** infra and labour, including cost that only exists as a team's monthly bill;
- **what that outcome is worth:** a value, or a penalty.

Net return is value less cost to serve. ROI is net return over cost to serve, always as a percentage. Both are summed by journey, channel, team and period (aggregate ROI is Σ net ÷ Σ cost, never a mean of ratios). Because the same must hold for a chatbot, a voice agent, claims, hospital admin or supply chain, nothing industry-specific may live in code.

## The design

- **Versioned configuration, not code.** Each industry is YAML (`configs/<industry>/vN.yaml`): its transaction types, rules, cost drivers and pools, values and penalties, and how its demo data is simulated.
  - Versions are effective-dated and hashed. Shared libraries are pinned (`_shared/llm_pricing@v7`), so a price change never moves every industry silently.
  - Publishing, preview against stored data, diff and rollback are product features.
  - An industry added as one YAML file runs end to end, and a guard test keeps industry words out of the engine, the API and the dashboard.
- **Per-transaction cost and value.**
  - Measured drivers (tokens, minutes, compute) are priced directly.
  - Team and system bills are allocated by activity-based costing: a capacity rate for payroll, with unused capacity kept as its own idle line, or a driver's share for usage-billed pools.
  - Every bill is reconciled (attributed plus idle equals actual), and every figure drills down to its transactions.
- **A cascade for the outcome:** rules, then a calibrated classifier, then a free LLM judge, then a person.
  - Rules decide what they can, in order.
  - Where a reply needs reading, a logistic-regression classifier gives p', its chance of wrong at the traffic's own share of wrong replies. Its thresholds come from each industry's values and penalties.
  - Behaviour (rephrasing, repeats) can never decide alone. A guard sends the reply on when only behaviour pulled the score across a line.
  - The uncertain band goes to an LLM judge on free models. When the judge and the classifier disagree, a person decides, and every label re-scores the transaction and joins the training set.

## How it was evaluated

The classifier (`models/classifier_metrics.json`, model lrA-0224b403) is evaluated on reply templates it never saw: 600 held-out examples per industry from 22 to 26 templates, with 95% intervals over templates.

| Industry | Decided without the judge or a person | Automatic wrong calls |
|---|---|---|
| chatbot | 94.5% (91.2% to 96.5%) | off: 27% of its wrong calls were right on held-out templates, below the 80% it needs |
| ecommerce | 88.4% (72.6% to 97.8%) | on: precision 1.00 (exact 0.83 to 1.00) |
| hospital_admin | 93.5% (81.5% to 99.3%) | on: precision 1.00 (exact 0.43 to 1.00) |
| voice_agent | 81.9% (66.0% to 93.6%) | off: 63% right, below 80% |

The judge (`models/judge_metrics.json`) is evaluated on 120 sampled items per industry from the frozen test split. All of its answers came from nvidia/nemotron-3.5-super-vl:free. Intervals are exact (Clopper-Pearson) on items; items from one template are correlated, so they are optimistic.

| Industry | Judge's accuracy | Templates in the sample |
|---|---|---|
| chatbot | 0.983 (0.941 to 0.998) | 24 |
| ecommerce | 1.000 (0.970 to 1.000) | 23 |
| hospital_admin | 1.000 (0.970 to 1.000) | 22 |
| voice_agent | 1.000 (0.970 to 1.000) | 22 |

With the judge on the band, the share decided without a person rises to 98.8% (chatbot), 99.0% (ecommerce), 99.9% (hospital_admin) and 98.8% (voice_agent), at the traffic's expected wrong share. The rest goes to review. The full protocol and every figure are in `docs/ml.md`.

## The free-tier constraints

The judge uses only free OpenRouter models, which allow 50 requests a day (failed ones count) and 20 a minute. So:
- **Batch runs:** the band is judged in daily batch runs of 15 items a request, most money at risk first, into a committed cache that the seed, the image and the tests read without a key.
- **Live judging:** while the stack runs with a key, new band items are asked live in batches of up to 5, stopping with 3 requests left and at 20 an hour, and backing off after a failure.
- **Never a new day's leftovers:** a pending item expires after 30 minutes and when the day changes, so the next day's allowance goes to the batch runs.
- **Where the key lives:** only in `.env`, read at run time by the local stack. It is never in an image, a log, a response, the browser or CI.

Three batch runs (20 and 21 December) have judged 1,170 of the seed's 1,760 band items (78 of 124 batches, 95.1% of the money at risk, most at stake first, `docs/ml.md`). The rest waits for a person.

## Limitations and next steps

- **The data is simulated.** Each config's `simulation:` block sets volumes, outcome mixes and deliberate incidents. Values and penalties are assumptions; the next step is to estimate them from data (churn after loops, A/B tests).
- **The judge's disagreements.** In chatbot, 297 of the 394 transactions where the judge disagreed with the classifier are the judge's success calls (the API, after the 21 Dec runs). On the sample, every success it called was right (67 of 67, 0.946 to 1.000), but the sample holds only about 16 in-band disagreements, and some of the 297 look doubtful (in cha-7-0028141 the customer asked for delivery by the weekend, the reply gave Tuesday, and the judge read it as a success). The rule stays: a person decides. Trusting the judge's success calls is the first thing to test with more labels: it would cut chatbot's disagreements waiting for a person from 394 to 97.
- **The classifier's wrong calls** are off in chatbot and voice_agent: their nested precision check fails on templates the model never saw, so those replies wait for the judge or a person.
- **The uncleared band** waits for a person, and so does the September and October chatbot band, scored by versions with no judge.
- **At scale:** OpenTelemetry GenAI or LLM-gateway ingestion, Kafka, ClickHouse for analytics, multi-tenant auth and RBAC, and an approval workflow for publishing configs.
