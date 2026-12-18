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
