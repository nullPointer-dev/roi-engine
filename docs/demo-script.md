# Demo script: 5 minutes on `make demo`

The local stack (Postgres, the API, the dashboard) with the demo data, the judge's committed answers and live judging on a free OpenRouter key. Steps that spend judge requests are marked **[requests]**; everything else spends none.

## Before each take

1. `make demo-reset`. It restores the freshly seeded snapshot in seconds, and verdicts bought live are kept.
2. `make demo-check`. All of these must hold:
   - `page caches: warm`;
   - `DNS inside the API: ok`;
   - `snapshot: current`;
   - `judge requests left today:` a number, not "unknown";
   - `waiting to ask: 0`.
3. Open http://localhost:8080. Pick **Support chatbot** and **November 2026** in the top bar. Live is off.
4. Keep a second tab on `examples/new_industry.yaml`, to copy from at 3:05.

**Budget.** Plan on about 15 usable requests for the day. A first take spends about 3:
- Ask now: 1;
- about 45 s of chatbot Live mode, plus its 15 s linger: about 18 transactions at 0.3 a second, of which about 7.8% land in the band, so 1 or 2 requests;
- the new industry's Live mode: none, since it has no judge.

A retake after `make demo-reset` spends 1 or 2, because the Ask-now verdict is kept and its receipt already shows it. So the day's requests allow about 6 takes. Live judging stops with 3 requests left (the reserve) and at 20 an hour, and demo-check says how many are left. Turn Live off as soon as step 7 is done: a simulator stops 15 s after its last viewer leaves, and until then it keeps making transactions to judge.

## The take

**0:00 to 0:25: the problem.** Say: "Companies track cost per team or system, never per transaction, and they don't price outcomes. This engine scores every transaction on how it ended (success, wrong, looped, errored or no answer), what it cost in infra and labour, and what that outcome is worth. That gives a net return and an ROI per transaction. Everything industry-specific is versioned YAML."

**0:25 to 1:05: Overview.**
- The November statement: value created, less infra, labour and penalties, down to net return, with ROI leading the stat row (ROI is always net return over cost to serve).
- Point at the badge, "Bills reconciled: … of cost".
- "Fix these first": the refund loops, with their saving.
- The daily net return, with the 22 November anomaly marked.
- The week in a paragraph, from the API's figures, with every number checked. A free model wrote it; when its figures change (as chatbot's did after the last judge run), the template rewrites it until the model is asked again.

**1:05 to 1:40: Flows and Compare: where the money goes.**
- Flows: the Sankey from channel to journey to outcome. Refunds send cost straight into loops.
- Compare: the journey-by-channel pivot. Refunds lose money on every channel. Below it, "A loop costs … times an error", and AI then a person beats AI alone on refunds.
- Click a pivot cell: it opens Transactions with the same filters.

**1:40 to 2:30: Transactions: the money strip, a receipt in place, then Ask the judge now. [requests: 1]**
- On Transactions, the money strip shows where November's money was made (above the line) and lost (below it). Click the coral loop band at −₹100: the ledger lists just those transactions, with a "Net −₹100 to −₹90" chip. Clear the chip.
- Search `cha-7-0028750` in the Transaction ID box: its receipt opens in place under its row, and the strip's needle marks it. Read it left to right:
  - where the money went: the value, each cost taken off, down to net return;
  - how it was decided: the rule handed the reply to the classifier, the classifier's chance of wrong on its scale, then the judge's verdict, judged in the 20 Dec batch by Nemotron;
  - what was said.
- Then search one of these waiting transactions (November, v12, no guard case, never judged):
  - `cha-7-0018051` (refunds): "How long does a refund to my card usually take?" answered with "um please check our help centre";
  - `cha-7-0020501` (orders): "Is #A2650 going to arrive today!" answered with "We are unable to help with that over chat";
  - `cha-7-0025060` (product): "Does the air fryer work on 110 volts?" answered with an order's shipping date.

  In its receipt, the Judge step says "Waiting". Click **Ask the judge now**: in 5 to 30 s the step shows the verdict and "Judged live on … by …".
- **If it doesn't land** (the free model is slow, or asking is paused): say so, and search `cha-7-0028750` again. It shows the same steps with its batch provenance, and nothing on camera depends on the network.
- On a retake after `make demo-reset`, the same transaction already shows "Judged live on …", with no new request.

**2:30 to 3:05: Config: change a penalty, publish v13, no code.**
- On Config, the page is the chatbot's whole file in one picture: how a transaction ends (six rules in order), what each ending is worth, and what serving it costs, with November's sum under it.
- Click **Looped −₹90** under "Failures, any type". The dark draft bar opens: drag its slider to **−₹120**. "With this" drops from ₹1.68L to ₹1.24L, and the note says 1,492 transactions are re-priced and what was spent does not change.
- Click **Check every transaction**: a full re-score runs, and the button turns into "Checked: it matches".
- Click **Publish as v13**. The callout says what was published and how many transactions were re-scored; v13 joins the timeline as live, and **Roll back to v12** is one click away.

**3:05 to 3:50: a new industry from YAML, streaming in Live mode.**
- On Config, click **New industry from YAML** and paste `examples/new_industry.yaml` (field service, rules only, no judge).
- Validate, then publish. Pick **Field service** in the top bar; it appears with no restart.
- Turn **Live** on. Its transactions arrive and are scored with no code change. Turn Live off.

**3:50 to 4:30: live judging, then Review's funnel and one label. [requests: about 1 to 2 a minute]**
- Pick **Support chatbot**, turn **Live** on, and stay on Overview for about 45 s. The live strip shows new transactions. When one lands in the classifier's uncertain band, it turns from "waiting" to "decided by the judge" when the verdict arrives.
- Turn **Live** off.
- Open **Review**. The funnel says who settled each November outcome: rules first, then the classifier where it is sure, then the LLM judge, then a person. The You stage shows what waits and how much net return rides on it.
- Click **The judge disagreed**. The first card is `cha-7-0028141`: a kettle question answered with another order's delay. The classifier leans wrong, but the judge says it answered. Each answer button shows what it is worth.
- Click **No, it's wrong**. The callout says how much November's net return moved, and the next card slides in. (**Undo** puts it back.)
- Under it, one ribbon per outcome shows how often the machine is right; **Show the full evaluation** opens the classifier's held-out figures and the confusion matrix.

**4:30 to 5:00: Costs, reconciled to bills.**
- Reconciliation by cost pool: actual bills against attributed cost, with idle capacity on its own line, never spread over transactions.
- Net return and ROI by owner team: the support teams carry most of the cost at negative ROI on the work they touch; the AI and platform teams are strongly positive.
- Close: "Every figure here traces back to transactions, and every number is reproducible from the repo."

## After the take

`make demo-reset` for the next take: v13, the new industry and the live transactions are gone, and the live verdicts stay. Cut the README's GIF from the recording with `make gif VIDEO=recording.mp4 START=mm:ss SECONDS=12`.
