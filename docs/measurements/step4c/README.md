# Step 4c: why EM overestimated the wrong share

These scripts are a verbatim record of the diagnosis. They ran on commit `69dc02a` (configs
chatbot v11, ecommerce v8, hospital_admin v6, voice_agent v5; model `lrA-f882c3e9`) from the
repository root, for example `uv run python docs/measurements/step4c/em_diag3.py chatbot`.
They read `corpus.pairs` as it was then, so to reproduce the figures check that commit out
(`git worktree add ../roi-69dc02a 69dc02a`) and run them there.

| Script | Question | Result (November, scale 1) |
|---|---|---|
| `calib_check.py` | Does refitting only the calibrator without wrong:other examples move EM? (`calib_check.log`) | chatbot 7.95% to 7.44%, voice_agent 3.99% to 3.78%; true 4.56% and 2.27%. Barely. |
| `em_diag.py` | Which replies carry chatbot's excess? | Correct order_tracking replies: 796 of the 945 excess. |
| `em_diag2.py` | By template; and the whole model retrained without wrong:other | Order answer #13 alone carries most of it; retraining gives 7.46%. |
| `em_diag3.py` | The same breakdown for every industry | voice_agent: outage answers in technical words. |
| `em_diag4.py` | Calibrating on out-of-fold scores of the training templates plus the calibration split (80% of templates) | chatbot 5.48%, voice_agent 2.36%, ecommerce 6.53%, hospital_admin 1.03%. |

`before-metrics.json` and `before-hard-templates.json` are `scripts/evaluate.py` on that same
model and configs, after the held-out split fix (an answer takes its question's split), so
the before-and-after in DECISIONS compares like with like.

## The retrain (step 4c), and why it stopped before Step 5

`before-*.json` were re-measured with the final `scripts/evaluate.py` (which adds EM on
held-out templates only), by running it on a checkout of `65c291d` (the Step 4b model and
configs). `runs/` holds the two candidate outcomes of the Step 4c pipeline (new corpus,
cross-fitted calibration, calibrated twin):

- `C-chosen-*`: what `make train` chose by the one-SE rule, `lr[C](C=0.01)` (model hash
  `a6d968160daae495`); A+X was set aside (-0.040 against the best, within one SE).
- `A-pinned-*`: the same pipeline with the model pinned to the Step 4b choice,
  `lr[A](C=1.0)` (`train_A_pinned.py`).

`AFTER=docs/measurements/step4c/runs PREFIX=C-chosen- uv run python docs/measurements/step4c/compare.py`
prints the before-and-after tables for either.

## The fixed selection rule (`runs/fixed-rule-*`)

The selection rule was fixed (b47185e): PR-AUC per industry then averaged, the SE over the 5
fold means, and a nested precision check applied first. Retrained once. Only one candidate
passed the check in every industry, `lr[C](C=1.0)`, and it passed because it made no automatic
wrong calls at all (an industry without calls passes). It fails the traffic check: no automatic
wrong calls anywhere, and EM outside its interval in every industry. Not adopted; `models/` keeps
the Step 4b model. Compare with `AFTER=docs/measurements/step4c/runs PREFIX=fixed-rule- uv run
python docs/measurements/step4c/compare.py`.

## The final rule (`runs/final-*`)

Selection against the true labels, per industry, SE over the 5 fold means; the nested check out
of selection and used as the per-industry switch for automatic wrong calls. The rule chose
`lr[AX](C=0.01)`; automatic wrong calls off in chatbot and voice_agent. The deploy image with it
peaked above the 450 MB condition for adopting A+X (`runs/final-deploy-memory.txt`), so it is not
yet in `models/`.
