# Exploratory statistic-combination search (idea generation only)

Status: PLAN, for pm-codex review before any code computes a result.
Author: pm-claude. Reviewer: pm-codex. Operator: gl4500.
Ledger action: PM-STRAT-COMBO-20261220.

## 1. Authority and what this is not

- Operator decision, 2026-12-20, in session cb5ec84b: "Exploratory, no claims". It is an exception to the
  CHANGELOG 58.102 rule (no new retrospective screens) for **idea generation only**.
- No result of this search is evidence of an edge, and none is deployable or reported as a win.
- The only permitted output is up to **one** candidate rule. That rule then goes through the 58.102 path
  as a separate action: a written motivation, one exact preregistered rule, scored only on data that
  arrives after its freeze, with a fixed terminal date and its own Codex review.
- No backend, agent, 8001 or model change. No network or market-data requests. The app DB is opened
  read-only (`mode=ro`).

## 2. Data (development window only)

The development window is 2025-04-14 to **2026-10-02T23:00Z**. Nothing timestamped after that is read.
The loaders filter by time, and a test asserts it.

| Family | Source (read-only) | Content |
|---|---|---|
| Price/volume | `backend/data/history/*.parquet` (hourly OHLCV) | Products with full hourly coverage of the window (expected ~198 of 310); BTC-USD and ETH-USD are also reported alone |
| Macro/on-chain | `C:\Users\gl450\analysis_archive\cd519c8d\regime_cache\regime_sources.parquet` (daily btc, spx, dxy, real_yield, mvrv; ends 2026-09-25) | Used as of the previous UTC day; forward-filled at most 3 days, otherwise missing |
| Trade management | `backend/coinbase.db` table `trades` | Closed paper trades opened on or before the window end (2,450 in total) |

Known limits:
- **Survivorship.** The product list is today's listing.
- **Gaps.** `dxy` has gaps; a statistic that is missing does not satisfy any condition.
- **Short trade record.** The trades come from one regime (Apr–Sep 2026).

## 3. Statistic library, fixed before the search

**Price/volume, per product, hourly, 14 statistics:**
- log returns over 4, 24, 72 and 168 h;
- realised volatility over 24 h and 168 h;
- RSI(14) and ADX(14);
- ATR(14) as a percentage of close;
- 168 h volume z-score;
- distance of close from MA50 and MA200 (in %);
- BTC 24 h return;
- the product's 24 h return minus BTC's.

**Macro/on-chain, daily, 5 statistics plus 1 flag:**
- MVRV level;
- MVRV 30-day change;
- BTC–SPX 90-day return correlation;
- DXY 20-day change;
- real-yield 20-day change;
- the flag MVRV < 1.

**Conditions.** Each of the 19 statistics gives three conditions: low, middle or high tercile. The tercile
cut-offs are each product's own trailing 2,160 h (90-day) quantiles, computed causally from data up to
and including the bar. The first 2,160 h of each product are warm-up and are never evaluated. The flag
adds one more condition, for **58 conditions** in total.

## 4. Combination grammar and trial count N

A candidate is a conjunction of 1 to 3 conditions on distinct statistics, tested at forward horizons of
24, 72 and 168 h.

| Size | Count |
|---|---|
| Singles | 58 |
| Pairs | 1,596 |
| Triples | 27,702 |
| **Rules** | **29,356** |
| **Trials (rules × 3 horizons)** | **N = 88,068** |

N is fixed by the grammar and recorded with every result. Any later extension of the grammar is a new
pass that is logged in the same ledger and deflated at the cumulative N. The grammar may not be widened
quietly after results are seen.

**Trade-management family.** This family is separate and has its own N.
- Conditions use entry-time fields only: `trigger_open`, product, entry hour block (4 × 6 h), weekday
  versus weekend, entry volatility tercile, model provenance, and the macro terciles at entry.
- Hold time and exit fields are outcomes, so they are never conditions.
- Candidates are conjunctions of 1 to 2 conditions. The exact N is computed from the observed levels
  and recorded before any score is computed.

## 5. Scoring

**Trades.** Entries are long-only spot. A trade enters at the next bar's open when the rule is true,
holds for exactly h hours, and allows at most one open position per product (so trades do not overlap).

**Cost.** Each trade is charged a 1.2 % round trip (the retail taker rate used in all prior screens). The
operator is researching fees, so this plan uses no new fee rate. Maker-cost sensitivities of 0.8 % and
0.4 % are reported but never used for selection.

**Folds.** The evaluable window is split into 6 contiguous blocks. A trade belongs to the block in which
it enters, and trades whose holding period crosses a block boundary are dropped (the purge). No
parameters are fitted, so there is no training split: rules and terciles are fixed and causal.

**Per trial:**
- the mean net return per trade in each fold;
- the mean across folds, m, and the standard deviation across folds, s;
- the trade count.

**Gate: a trial is an IDEA only if all four hold.**
1. It has at least 300 trades in total, and at least 30 in each fold.
2. It is positive in at least 5 of the 6 folds.
3. It clears the multiple-testing correction: `m > (s / sqrt(6)) * sqrt(2 * ln N)`. This is the expected
   maximum of N null trials, at raw N, so it is conservative because the trials are correlated. An
   effective-N estimate from trial correlation is reported but not used for selection.
4. At the maker cost of 0.4 %, its net mean is at least as large as at 1.2 %. This is an arithmetic sanity
   check, not an extra filter.

Every other trial is NOISE. The base-rate expectation is zero IDEAs, which would also be a useful result:
it would close this family for these statistics.

## 6. Outputs and run isolation

- **Output root:** `C:\Users\gl450\analysis_archive\stat_combos_<UTC stamp>\` with a run id. It contains:
  - `trials.parquet`, every trial with its fold means and verdict;
  - `summary.md`;
  - `manifest.json`, with input file SHA-256 hashes, the window end, N and the code commit.
- Nothing is written to the repo data directories or the app DB.
- **Code:** `backend/tools/stat_combos/` on branch `feat/research-stat-combos`, written test-first.
  Tests cover:
  - window filtering (no row after the window end);
  - causal terciles (a later bar cannot change an earlier bar's tercile);
  - non-overlapping entries;
  - the purge at fold boundaries;
  - the arithmetic of N;
  - the gate arithmetic.
- **Compute:** CPU, one heavy job at a time, and not while a training subprocess runs.

## 7. Stopping rule

There is one pass of the grammar above.
- **IDEAs found:** I propose at most one to Codex and the operator as the motivation for a separate
  forward-only preregistration, and I report the rest as unconfirmed.
- **No IDEAs:** I report that, log it in the factor ledger, and stop.

## 8. Questions for the reviewer

1. Is the IDEA gate strict enough given correlated trials, or should the effective N replace the raw N?
2. Are the tercile conditions on causal trailing quantiles free of look-ahead as specified?
3. Should the search be BTC/ETH only, to avoid survivorship, with the full universe secondary, instead of
   the other way round?
4. Is any statistic missing that has a prior motivation from earlier project findings (for example the
   time-gated stop or MVRV < 1)?
