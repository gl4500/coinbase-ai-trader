# Family M second pass: net outcome derived from gross `pnl` (amendment A1)

Amends `2026-12-20-stat-combination-exploration.md` (approved rev 3, f1d36a8; code approved at
280a7b4). Ledger: PM-STRAT-COMBO-PR138-20261220. Operator authorisation to pursue this pass:
"continue w/1 and 2" in session cb5ec84b on 2026-12-20, where 2 was "a second paper-trade pass using
`pnl` plus the recorded fee", subject to this amendment and a Codex review of it and of the code.

## 1. Why a second pass

Pass 1 (archive `C:\Users\gl450\analysis_archive\stat_combos_20261220T170301Z`) could not score
family M: `trades.pnl_net` is NULL for all 2,182 eligible trades. The column was added later and is
populated only for trades opened from 2026-11-01, after T_END. Pass 1 therefore read no family-M
outcome value and selected nothing on one (Codex verified, mailbox f2c4da0a). Every closed trade has
the gross paper result `pnl`, and `usd_open` and `usd_close`.

## 2. What stays exactly as in rev 3

- Family P is **not** rerun. Its pass-1 result (0 candidates) stands.
- Family M cohort, eligibility, Q1, folds (k = 4 over [M_START, T_END)), support floors (100 total,
  15 per fold), grammar (1-2 conditions on distinct dimensions), entry features, macro lag, labels,
  ordering and the scoring code are unchanged.
- N_M = 2,267 and the hurdle t* = sqrt(2 ln 2,267) = 3.93 are unchanged. Reason: pass 1 observed no
  family-M outcome value, so no family-M trial has been selected on data. Disclosed alternative, not
  adopted: one hurdle over both families' 90,335 trials (t* = 4.78).
- The proposal policy is unchanged: at most one candidate in the whole search. Family P produced none,
  so a family-M CANDIDATE, if any, is the proposal. It motivates only a separate forward-only
  preregistration; it is not evidence and authorises no deployment.

## 3. What changes

### 3.1 Snapshot: reuse pass 1's, do not take a new one

The pass-1 snapshot `trades_snapshot.db` is copied from the archive into the new run directory. The
run refuses to continue unless the copy's SHA-256 equals pass 1's `manifest.snapshot.file_sha256`
and Q1 over the copy reproduces pass 1's `q1_digest`. The archive is opened read-only and never
written. The live `backend/coinbase.db` is not opened.

### 3.2 Inputs must reproduce pass 1's family-M design

History and macro files are re-read and hashed (from the parsed bytes, as in pass 1). Because the
history files keep growing after T_END, their digests may differ from pass 1's; the run records both.
It refuses to continue unless the recomputed family-M dimension levels (`family_m.dims`), level codes
(`family_m.codes`) and N_M (`family_m.n`) equal pass 1's manifest exactly. No outcome is read before this check.

### 3.3 Outcome

Frozen query Q2g replaces Q2 for this pass, for eligible ids only, via the same temporary table:

```sql
SELECT t.id, t.usd_open, t.usd_close, t.pnl FROM trades t JOIN eligible e ON e.id = t.id ORDER BY t.id
```

Outcome per trade: `(pnl - c * (usd_open + usd_close)) / usd_open` with c = 0.006 per side (1.2 %
round trip). This is the app's own `round_trip_fee` formula (`backend/services/fees.py`) at the
plan's frozen cost, the same cost family P used. The app's recorded rate since November
(`PAPER_TAKER_FEE_RATE` = 0.009) is not used for labels, following the operator's instruction to
continue without a new fee.

Valid only if `usd_open`, `usd_close` and `pnl` are finite numbers, `usd_open > 0` and
`usd_close >= 0`. Otherwise the row is excluded with reason `null_outcome`, `nonfinite_outcome`,
`nonpositive_denominator` or `negative_close`, never scored as 0, and N_M is unchanged.

Sensitivities, reported and never used for labels: c = 0.009, 0.004 and 0.002 per side. Each is a
recomputation from the same three columns, not a constant shift, because the fee depends on
`usd_close`.

### 3.4 Limits stated in every output

- `pnl` is the paper book's gross result at last-trade fills; the derived net ignores slippage and
  spread, so it overstates what live fills would earn.
- Rows that the app inserted at close because no open row was found have `opened_at` equal to the
  close time, `usd_open = usd_close` and `trigger_open = 'UNKNOWN'`. They were in pass 1's cohort and
  stay in it (the cohort and N_M are frozen); their entry features describe the close time. Their
  count is reported.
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
  metadata -> features -> verify m_dims, m_codes, N_M against pass 1 -> manifest -> log
  MANIFEST_WRITTEN -> Q2g -> score M -> outputs -> DONE.
- Tests (synthetic only, no network, no real DB): outcome arithmetic and each exclusion reason;
  snapshot SHA mismatch refuses before any outcome; Q1 digest mismatch refuses; N_M or level mismatch
  refuses before Q2g; manifest written before Q2g; archive bytes unchanged after a run; sensitivities
  recomputed per trade.
