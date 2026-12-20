# Family M second pass: net outcome derived from gross `pnl` (amendment A1)

Amends `2026-12-20-stat-combination-exploration.md` (approved rev 3, f1d36a8; code approved at
280a7b4). Ledger: PM-STRAT-COMBO-PR138-20261220. Operator authorisation to pursue this pass:
"continue w/1 and 2" in session cb5ec84b on 2026-12-20, where 2 was "a second paper-trade pass using
`pnl` plus the recorded fee", subject to this amendment and a Codex review of it and of the code.
Fee basis (rev 2, Codex A1-C2): the recorded fee does not exist for these trades (`fee_usd` is NULL
before 2026-11-01), so the operator was asked which per-side fee decides the labels, with the options
0.6 %/side (the cost family P used, as a hypothetical scenario), 0.9 %/side (the app's recorded taker
rate) or hold until their fee research is done. Operator answer, same session, 2026-12-20:
"0.6%/side (Recommended)". The earlier "continue w/o the new fee for now" (2026-11-29) concerned the
Binance.US collector (PR #136) and is not the basis here.

## 1. Why a second pass

Pass 1 (archive `C:\Users\gl450\analysis_archive\stat_combos_20261220T170301Z`) could not score
family M: `trades.pnl_net` is NULL for all 2,182 eligible trades. The column was added later and is
populated only for trades opened from 2026-11-01, after T_END. Pass 1 therefore read no family-M
outcome value and selected nothing on one (Codex verified, mailbox f2c4da0a). Every closed trade has
the gross paper result `pnl`, and `usd_open` and `usd_close`.

## 2. What stays exactly as in rev 3

- Family P is **not** rerun. Its pass-1 result (0 candidates) stands.
- Family M Q1, eligibility rules other than §3.2, folds (k = 4 over [M_START, T_END)), support floors
  (100 total, 15 per fold), grammar (1-2 conditions on distinct dimensions), entry features, macro lag,
  labels, ordering and the scoring code are unchanged.
- The hurdle stays per family, t* = sqrt(2 ln N_M), an uncalibrated heuristic. N_M is recomputed by
  the frozen code from the pass-2 cohort (§3.2), so it may differ from pass 1's 2,267. Reason for a
  per-family N: pass 1 observed no family-M outcome value, so no family-M trial has been selected on
  data. Disclosed alternative, not adopted: one hurdle over both families' trials (about 4.78).
- The proposal policy is unchanged: at most one candidate in the whole search. Family P produced none,
  so a family-M CANDIDATE, if any, is the proposal. It motivates only a separate forward-only
  preregistration; it is not evidence and authorises no deployment.

## 3. What changes

### 3.1 Snapshot: reuse pass 1's, do not take a new one

The pass-1 snapshot `trades_snapshot.db` is copied from the archive into the new run directory. The
run refuses to continue unless the copy's SHA-256 equals pass 1's `manifest.snapshot.file_sha256`
and Q1 over the copy reproduces pass 1's `q1_digest`. The archive is opened read-only and never
written. The live `backend/coinbase.db` is not opened.

### 3.2 Cohort: exclude fallback entry metadata (Codex A1-C1)

`database.close_trade` inserts a closed row when it finds no open row (for example after a restart).
That row's entry is fabricated: `opened_at` is the close time, `usd_open = usd_close`,
`entry_price = exit_price` and `trigger_open = 'UNKNOWN'`. Its entry features would describe a time
the trade was not entered, and its outcome would be normalised by a made-up entry amount.

Such rows are excluded from the family-M cohort with reason `fallback_entry_metadata`, decided from
Q1 columns only (no outcome column): `trigger_open = 'UNKNOWN'` **and** `opened_at = closed_at`
(identical text). The exclusion is applied with the other eligibility rules, before the cohort,
product pooling, level counts and N_M are computed, so they are recomputed from the reduced cohort.
The manifest records the count excluded, and separately the count of rows meeting only one of the two
conditions (they stay in, reported as a diagnostic). Excluded rows are never scored, not even as a
diagnostic.

### 3.3 Design identity before any outcome

History and macro files are re-read and hashed from the parsed bytes, as in pass 1; the run records
both pass 1's digests and its own, since history files keep growing after T_END. Before Q2g the run:

1. verifies the snapshot (§3.1);
2. recomputes pass 1's eligible set from Q1 (without the §3.2 exclusion) and refuses unless its size
   equals pass 1's `snapshot.eligible` and the pass-2 cohort is that set minus exactly the §3.2 rows;
3. writes a canonical digest of the pass-2 design: SHA-256 over the rows (id, fold, every feature
   code) of the cohort in id order, plus `dims`, `codes` and N_M, into the manifest.

Pass 1 recorded no row-level feature digest, so row-level feature identity with pass 1 cannot be
proven, only cohort membership, Q1 digest and snapshot bytes; this limit is stated in the outputs.

### 3.4 Outcome

Frozen query Q2g replaces Q2 for this pass, for eligible ids only, via the same temporary table:

```sql
SELECT t.id, t.usd_open, t.usd_close, t.pnl FROM trades t JOIN eligible e ON e.id = t.id ORDER BY t.id
```

Outcome per trade: `(pnl - c * (usd_open + usd_close)) / usd_open` with c = 0.006 per side (1.2 %
round trip). This is the app's own `round_trip_fee` formula (`backend/services/fees.py`) at the
plan's frozen cost, the same cost family P used, chosen by the operator (see the header). It is a
hypothetical cost scenario, not the account's actual fee. The app's recorded taker rate since
November (`PAPER_TAKER_FEE_RATE` = 0.009) is reported as a sensitivity only.

Valid only if `usd_open`, `usd_close` and `pnl` are finite numbers, `usd_open > 0` and
`usd_close >= 0`. Otherwise the row is excluded with reason `null_outcome`, `nonfinite_outcome`,
`nonpositive_denominator` or `negative_close`, never scored as 0, and N_M is unchanged.

Sensitivities, reported and never used for labels: c = 0.009, 0.004 and 0.002 per side. Each is a
recomputation from the same three columns, not a constant shift, because the fee depends on
`usd_close`.

### 3.5 Limits stated in every output

- `pnl` is the paper book's gross result at last-trade fills; the derived net ignores slippage and
  spread, so it overstates what live fills would earn.
- The labelling cost (0.6 %/side) is a hypothetical scenario chosen by the operator, not the
  account's actual fee.
- Fallback rows (§3.2) are excluded; the cohort is therefore not pass 1's, and their count is
  reported. Row-level feature identity with pass 1 is not provable (§3.3).
- Family M measures selection among trades the system already took, not a treatment effect.

## 4. Outputs and stopping

A new run directory under `C:\Users\gl450\analysis_archive`, with a manifest naming this amendment,
pass 1's run id and snapshot SHA, written and logged before Q2g runs. Same outputs as pass 1 for
family M only. One pass. After it, stop and report label counts and at most one proposal to the
operator and Codex. No rerun, no other outcome field, no other cost for labels.

## 5. Code (test first, coding standard)

- `snapshot.py`: `Q2G` (above); `gross_outcome_return(usd_open: object, usd_close: object, pnl: object,
  cost_per_side: float) -> tuple[Optional[float], Optional[str]]`; `load_gross_outcomes(copy: Path,
  ids: Sequence[int], cost_per_side: float) -> Outcomes`.
- `run.py`: `execute_family_m_pass2(cfg: Pass2Config) -> Path` and a CLI `--family-m-pass2-from
  <pass-1 run dir>`. Order: run dir outside the repo -> copy and verify snapshot -> grids and macro ->
  metadata -> pass-1 eligible set check -> §3.2 exclusion -> features -> N_M -> design digest ->
  manifest -> log MANIFEST_WRITTEN -> Q2g -> score M -> outputs -> DONE.
- `snapshot.py` also: `is_fallback_entry(trigger_open: object, opened_at: object, closed_at: object)
  -> bool`.
- Tests (synthetic only, no network, no real DB): outcome arithmetic and each exclusion reason;
  a fallback row (UNKNOWN and opened_at = closed_at) is excluded before N_M and never scored, while a
  row meeting only one condition stays; N_M is recomputed from the reduced cohort; snapshot SHA
  mismatch refuses before any outcome; Q1 digest mismatch refuses; eligible-set mismatch refuses
  before Q2g; design digest in the manifest before Q2g and changes when a feature code changes;
  manifest written before Q2g; archive bytes unchanged after a run; sensitivities recomputed per
  trade.
