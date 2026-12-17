@SPEC.md
@design/DESIGN_HANDOFF.md

# How to work
- SPEC.md is the source of truth. If it is unclear or contradicts itself, ask me. Don't guess.
- One phase of SPEC §19 at a time. Stop at the end of each phase and wait for my OK.
- A phase is done only when `make lint` and `make test` pass (backend and frontend) and `docker compose up` starts cleanly.
- After each module, add 3–4 lines to DECISIONS.md: what it does, why, and the trade-off.
- Don't add features beyond SPEC.md without asking.
- Work in small steps, one module or endpoint group at a time. After each step, run its tests and make one commit with a clear message (for example `feat(engine): add condition DSL`), with the code and its tests in the same commit. Never push; I push. Never commit .env or API keys.

# Never
- Never weaken, skip or delete a test to make it pass. Fix the code or tell me.
- Never copy numbers, names or labels from design/*.dc.html into code. They are sample data. The UI gets everything from the API.
- Never put an industry name or domain word (claim, cart, patient, shipment) in engine, API or frontend code. The guard test checks this.
- Never use eval() or exec(), and never read a signal by a hardcoded name.
- Never call a currency amount ROI. ROI is net return ÷ cost to serve, shown as a %.

# Commands (create these in phase 1)
make run, make seed, make test, make lint, make bench