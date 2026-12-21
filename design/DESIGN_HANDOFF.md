# Design handoff: ROI Engine dashboard

Chosen theme: Coral

These files are the design the dashboard was built from. They were exported from a design canvas and follow the Hallmark design rules below. The build copies the stylesheets into `frontend/src/styles/`.

## Files

| File | What it is |
|---|---|
| `app.css` | Shared component rules (top bar, panels, statement, tables, charts, controls, states). Every value is a token. |
| `coral.css` | The theme. It starts with the Hallmark stamp and critique, then tokens, base rules and the theme's material. |
| `Coral-Overview.dc.html` | Statement down to net return with ROI in the stat row, fixes ranked by saving, daily net return, how transactions ended |
| `Coral-Flows.dc.html` | Sankey from channel to journey to outcome, and the biggest leaks |
| `Coral-Compare.dc.html` | Pivot table with Rows and Columns pickers (any two of journey, channel, owner team, week, transaction type, handled by, modality; journey by channel shown), outcome economics with a baseline picker, handling modes |
| `Coral-Transactions-v2.dc.html`, `ledger.css` | A money strip over a full-width ledger whose receipts open in place under their rows |
| `Coral-Costs.dc.html` | Reconciliation by cost pool, net return and ROI by owner team, provenance, data quality |
| `Coral-Config-v2.dc.html`, `pages-v2.css` | One picture of an industry's config (how it ends, what each ending is worth, what serving it costs), the month's sum, a dark draft bar opened by clicking a price, and a version timeline with the YAML diff on request. `pages-v2.css` also holds Review's rules. |
| `Coral-Review-v2.dc.html` | A funnel of who settled each outcome, an inbox that shows one transaction at a time with two big answers and the money each moves, and accuracy as one ribbon per outcome, with the full evaluation behind a button |
| `Coral-States.dc.html` | Loading, empty and error states |
| `Coral-System.dc.html` | Token and control specimen for the theme |

## Routes

`/` Overview, `/flows`, `/compare`, `/transactions`, `/costs`, `/config`, `/review`. The shell is a top bar with these seven tabs, the industry select, the period select and a Live toggle. There is no sidebar.

## How to read the files

- The `.dc.html` files are plain HTML with class names from the stylesheets. Read them for layout, copy, chart forms and which component goes where.
- Ignore the canvas runtime: `support.js` (not included), `<x-dc>`, `<helmet>`, `{{…}}`, `<sc-for>`, `<sc-if>` and the `DCLogic` scripts. Where a script does more than fill in sample data, it shows the interaction only (row selection, the price slider's maths).
- Tokens: the `:root` blocks of `coral.css` go into the build's global stylesheet and are mapped into Tailwind as CSS variables (for example `paper: "var(--color-paper)"`), so the app never holds a literal colour.
- Charts: read the series colours from the `--viz-*` tokens at runtime (`getComputedStyle`) and pass them to ECharts. The rules:
  - `--viz-hi` is the one series that argues: penalties, loops and losses.
  - `--viz-main`, `--viz-ok` and the `--viz-r*` ramp stay quiet.
- The signature object is the **statement**: value created, less infra, labour and penalties, down to net return. The transaction receipt reuses it for one transaction. Keep it the most prominent thing on Overview and Transactions.
- **Naming:** ROI is always a percentage (net return ÷ cost to serve). Net return is always a currency amount. Never put a currency amount next to the word ROI.
- The selects on Compare (Rows, Columns, Compared with) and the filters on Transactions are real controls in the build: their options come from `GET /dimensions` and `GET /configs`, never from a hardcoded list. Every aggregate figure links to Transactions with matching filters (the team names on Costs show this).
- The figures in the `.dc.html` files are sample data, not the app's.

## Fonts

General Sans (Fontshare) for everything, Geist Mono for figures. The canvas shows Albert Sans because it can only load Google Fonts.

## Hallmark rules to keep in the build

- Tokens only; no literal colours or fonts.
- No eyebrows and no tracked capitals.
- No middle-dot strings and no em or en dashes in copy.
- No card inside a card and no KPI wall.
- Tables before cards.
- One primary button per screen.
- `:focus-visible` on every control, plus a reduced-motion fallback.

Keep the theme file's stamp as the first lines of the main stylesheet. Hallmark's linter (`sloplint`) reads it if you run it on the built pages.
