# Design handoff: ROI Engine dashboard (Hallmark redesign)

Chosen theme: Coral

Source canvas (Claude Design): https://claude.ai/artifact/MPPETXxGSSahnJeSoiTEoH
It has four pages: **Coral**, **Dusk**, **Wayfind** (the redesigns) and **Before** (the first design, for comparison only).

The three themes share one layout per screen. Only the material changes: palette, faces, surfaces, radius and controls. Build the layout once, then apply the chosen theme's tokens.

## Files

| File | What it is |
|---|---|
| `app.css` | Shared component rules (top bar, panels, statement, tables, charts, controls, states). Every value is a token. |
| `coral.css`, `dusk.css`, `wayfind.css` | One per theme. Each starts with the Hallmark stamp and critique, then tokens, base rules and the theme's material. Use only the chosen one. |
| `<Theme>-Overview.dc.html` | Statement down to net return with ROI in the stat row, fixes ranked by saving, daily net return, how transactions ended |
| `<Theme>-Flows.dc.html` | Sankey from channel to journey to outcome, and the biggest leaks |
| `<Theme>-Compare.dc.html` | Pivot table with Rows and Columns pickers (any two of journey, channel, owner team, week, transaction type, handled by, modality; journey by channel shown), outcome economics with a baseline picker, handling modes |
| `Coral-Transactions-v2.dc.html`, `ledger.css` | The current Transactions design: a money strip over a full-width ledger whose receipts open in place under their rows (replaces `<Theme>-Transactions.dc.html`; reference images in `transactions-v2/`). |
| `Coral-Config-v2.dc.html`, `pages-v2.css` | The current Config design: one picture of an industry's config (how it ends, what each ending is worth, what serving it costs), the month's sum, a dark draft bar opened by clicking a price, and a version timeline with the YAML diff on request (replaces `<Theme>-Config.dc.html`; reference images in `config-v2/`). `pages-v2.css` also holds the Review redesign's rules. |
| `Coral-Review-v2.dc.html` | The current Review design: a funnel of who settled each outcome, an inbox that shows one transaction at a time with two big answers and the money each moves, and accuracy as one ribbon per outcome, with the full evaluation behind a button (replaces `<Theme>-Review.dc.html`; styles in `pages-v2.css`; reference images in `review-v2/`). |
| `<Theme>-Transactions.dc.html` | Filters for journey, channel, owner team and outcome, a table with an ROI column, and the receipt (net return and ROI) for the chosen row (interactive on the canvas) |
| `<Theme>-Costs.dc.html` | Reconciliation by cost pool, net return and ROI by owner team, provenance, data quality |
| `<Theme>-Config.dc.html` | What the live version defines (transaction types, outcome categories, cost drivers, values and penalties), versions, YAML diff, impact preview with a penalty slider (interactive), and the New industry from YAML button |
| `<Theme>-Review.dc.html` | Who decided outcomes, per-class metrics, confusion matrix, review queue |
| `<Theme>-States.dc.html` | Loading, empty and error states |
| `<Theme>-System.dc.html` | Token and control specimen for the theme |

## Routes

`/` Overview, `/flows`, `/compare`, `/transactions`, `/costs`, `/config`, `/review`. The shell is a top bar with these seven tabs, the industry select, the period select and a Live toggle. There is no sidebar.

## How to read the files

- The `.dc.html` files are plain HTML with class names from `app.css`. Read them for layout, copy, chart forms and which component goes where.
- Ignore the canvas runtime: `support.js`, `<x-dc>`, `<helmet>`, `{{…}}`, `<sc-for>`, `<sc-if>` and the `DCLogic` script. The two scripts on Transactions and Config show the interaction only (row selection and the slider maths).
- Tokens: copy the `:root` blocks from the chosen theme file into the build's global stylesheet. Map them into Tailwind as CSS variables (for example `paper: "var(--color-paper)"`), so the app never holds a literal colour.
- Charts: read the series colours from the `--viz-*` tokens at runtime (`getComputedStyle`) and pass them to ECharts. The rules:
  - `--viz-hi` is the one series that argues: penalties, loops and losses.
  - `--viz-main`, `--viz-ok` and the `--viz-r*` ramp stay quiet.
- The signature object is the **statement**: value created, less infra, labour and penalties, down to net return. The transaction receipt reuses it for one transaction. Keep it the most prominent thing on Overview and Transactions.
- **Naming:** ROI is always a percentage (net return ÷ cost to serve). Net return is always a currency amount. Never put a currency amount next to the word ROI.
- The selects on Compare (Rows, Columns, Compared with) and the filters on Transactions are real controls in the build: their options come from `GET /dimensions` and `GET /configs`, never from a hardcoded list. Every aggregate figure links to Transactions with matching filters (the team names on Costs show this).

## Fonts

- **Coral:** General Sans (Fontshare) for everything, Geist Mono for figures. The canvas shows Albert Sans because it can only load Google Fonts.
- **Dusk:** Wix Madefor Display for heads, Wix Madefor Text for body and figures.
- **Wayfind:** Chivo Mono throughout. Mono is that theme's material, waived on the record in `wayfind.css`.

## Hallmark rules to keep in the build

- Tokens only; no literal colours or fonts.
- No eyebrows and no tracked capitals.
- No middle-dot strings and no em or en dashes in copy.
- No card inside a card and no KPI wall.
- Tables before cards.
- One primary button per screen.
- `:focus-visible` on every control, plus a reduced-motion fallback.

Keep the theme file's stamp as the first lines of the main stylesheet. Hallmark's linter (`sloplint`) reads it if you run it on the built pages.

## Demo numbers

The figures are sample data and internally consistent across every screen: chatbot, config v3, November 2026.

- ₹18.91L value − ₹1.98L infra − ₹4.44L labour − ₹5.71L penalties = ₹6.78L net return.
- ROI = ₹6.78L net return ÷ ₹6.42L cost to serve = 106%. Per transaction, ROI = net ÷ cost (for example −₹158.48 ÷ ₹38.48 = −412%).
- By owner team, with each transaction's value shared by cost: Support L1 −30%, Support L2 −15%, AI platform +379%, Platform +429%. The teams add up to ₹6.42L cost, ₹13.20L value net of penalties and ₹6.78L net return.
- Labour runs at a capacity rate: Support L1 is ₹8.40 a minute (₹3.10L payroll over about 36,900 paid minutes), so 3.2 minutes costs ₹26.88 and unused minutes stay idle (₹0.49L).
- Reconciliation: ₹7.31L actual = ₹6.42L attributed + ₹0.89L idle.

Use them as targets for the story when tuning the demo data generator (`SEED_SCALE=1` matches these volumes), so the built dashboard tells the same story: refund-status loops, voice cost per success, the 22 November errored spike, and AI then a person being the best way to handle refunds.
