# Exploratory statistic-combination search (one-pass heuristic idea generator)

Status: PLAN rev 3, for pm-codex review before any code is written or any result computed.
Author: pm-claude. Reviewer: pm-codex. Operator: gl4500.
Ledger action: PM-STRAT-COMBO-20261220.
Rev 2 answers Codex review C1–C5 of 83b5b23 (mailbox 098749e5); rev 3 answers C6–C7 of e553e64
(mailbox 20d7529d).

## 1. Authority and what this is not

- **Authority.** Operator decision, 2026-12-20, in session cb5ec84b: "Exploratory, no claims". It is an
  exception to the CHANGELOG 58.102 rule (no new retrospective screens) for **idea generation only**.
- **The screen is a heuristic filter.** It is not a significance test, a calibrated multiple-testing
  correction, or a family-wise error control. Its labels carry no statistical claim. A run with no
  candidates does **not** show that a family has no value; it shows only that nothing cleared this
  heuristic.
- **The only permitted output** is up to **one** candidate rule, proposed to Codex and the operator as
  motivation for a separate 58.102 forward-only preregistration: one exact rule, scored only on data
  that arrives after its freeze, with a fixed terminal date and its own Codex review.
- **Excluded actions:**
  - no backend, agent, 8001 or model change;
  - no network or market-data requests;
  - the app DB is read only through a read-only connection, for one snapshot (§2.3).
- **No rescue.** Gates, cohorts, windows, the grammar and the proposal policy below are frozen with this
  plan. Any change after a result has been seen is a new, logged pass at the cumulative N; it can never
  replace this pass.

## 2. Clocks, windows and snapshots (C1)

### 2.1 Clock

- **Hourly bar.** Bar `b` has a `start` time and covers `[start, start + 1h)`. It is *available* at
  `start + 1h`.
- **Decision.** The decision at bar `b` is made at `start_b + 1h`. It uses only bars whose
  `start <= start_b`.
- **Entry.** Entry is at the open of bar `b+1`, at time `start_b + 1h`.
- **Exit.** Exit is at the open of the bar starting at `start_b + 1h + h`.
- **Dense grid (C7).** Each product's bars are put on a complete hourly UTC grid, from its first to its
  last available bar.
  - Every slot is one elapsed hour. A missing bar is a slot whose values are all NaN, never a dropped
    row, so every array offset is a count of elapsed hours.
  - `to_dense_grid` refuses a `start` that is not on the hour, a duplicate start, or a non-increasing
    series.
- **Execution on the grid.**
  - For a decision at slot `b`, entry is the open at slot `b+1` and exit is the open at slot `b+1+h`.
  - The trade is *scorable* only if both opens are present and finite. Bars missing inside the hold do
    not matter, because only the two endpoint opens are used.
- **Position admission.** Admission does not depend on data or folds.
  - An attempted entry at decision slot `b` occupies the product's single position over slots
    `[b+1, b+1+h)`. This holds whether the trade turns out scorable, unscorable or purged (§4.1).
  - The next attempt can be admitted at the first decision slot `b' >= b + h`.
  - The counts of attempted, unscorable and purged trades are reported per trial.
- **No condition at a missing bar.** A decision slot whose own bar is missing satisfies no condition, so
  it cannot start an attempt.

### 2.2 Cutoff

The cutoff is `T_END = 2026-10-03T00:00Z`, an availability time.

- **Price family:** every bar used for a statistic, an entry or an exit must satisfy `start + 1h <= T_END`.
  The last usable bar starts at 2026-10-02T23:00Z, and a trade's exit open must be at or before
  2026-10-02T23:00Z. A trade whose exit would fall later is dropped; its later price is never read. The
  loader filters by `start + 1h <= T_END` before any computation.
- **Trade-management family:** eligibility is decided on parsed instants, never by comparing text
  (§2.3, C6). A trade is eligible only if all of these hold:
  - `M_START <= opened_at < T_END`, where `M_START = 2026-04-12T00:00:00+00:00`;
  - `closed_at <= T_END`;
  - `closed_at >= opened_at`.

  The outcome columns of an ineligible trade are never fetched.
- **Macro:** only daily values whose lagged availability date (§3.3) is before `T_END`.

### 2.3 Trade snapshot

The trades come from `backend/coinbase.db`.
1. Copy it with the SQLite online backup API from a `mode=ro` URI connection into the run's output root.
   The backup copies a transaction-consistent state, so any committed WAL content is included.
2. Run `PRAGMA integrity_check` on the copy.
3. **Timestamp query.** Against the copy, run frozen query Q1, which reads no outcome column:
   ```sql
   SELECT id, product_id, trigger_open, model_provenance, opened_at, closed_at
   FROM trades WHERE closed_at IS NOT NULL ORDER BY id
   ```
4. **Strict parsing (C6).** Each `opened_at` and `closed_at` value must be a `str` that
   `datetime.fromisoformat` parses to a tz-aware value with `utcoffset() == 0`. Instants are compared as
   `datetime` values at microsecond precision, never as text.
   - A row whose timestamp is not a str, does not parse, is naive or has a non-zero offset is excluded
     with reason `bad_timestamp`.
   - Accepted forms include `...+00:00`, `...Z` and fractional seconds. They are equivalent once parsed,
     and a test covers each one plus the exact boundary instants.
   - §2.2 then decides eligibility. Ineligible rows are excluded with reason `before_window`,
     `after_cutoff` or `closed_before_open`.
5. **Cohort and N_M, before any outcome.** The eligible rows define family M's cohort. From these
   rows' entry fields only, compute the product level counts and N_M, and write them to the manifest and
   the run log.
6. **Outcome query.** Load the eligible ids into a temporary table in the copy, then run frozen query Q2:
   ```sql
   SELECT t.id, t.usd_open, t.pnl_net, t.fee_rate
   FROM trades t JOIN eligible e ON e.id = t.id ORDER BY t.id
   ```
7. **Outcome validity.** The outcome is `pnl_net / usd_open`, valid only if both are finite numbers and
   `usd_open > 0`. Otherwise the row is excluded from scoring with reason `null_outcome`,
   `nonfinite_outcome` or `nonpositive_denominator`. Such a row is never scored as 0 and never counts
   toward support. It stays in the cohort, so N_M is unaffected.
8. **Manifest.** Record:
   - the SHA-256 of the Q1 and Q2 texts;
   - a logical digest of each result: SHA-256 of the canonical JSON of its rows;
   - row counts at every step;
   - a count for each exclusion reason;
   - the snapshot file's SHA-256.

### 2.4 Price and macro inputs

The manifest records the SHA-256 of each input file:
- each `backend/data/history/<product>.parquet` used;
- `C:\Users\gl450\analysis_archive\cd519c8d\regime_cache\regime_sources.parquet`.

## 3. Statistic definitions (C4)

All formulas are fixed here. "Missing" means the statistic does not satisfy any condition.

### 3.1 Price/volume (per product, hourly; bar `t` is the decision bar)

**Rule.** Every value uses grid slots up to and including `t`, and bar `t` is closed before entry. A
statistic's value is missing if any slot in its lookback is missing; rolling windows are computed over
grid slots with `min_periods` equal to the window.

**Recursive state at gaps (C7).** The Wilder statistics (RSI, ATR, ADX) are computed separately on each
contiguous run of present slots.
- At each missing slot their state is discarded.
- The next run reseeds from scratch, exactly as at the start of a series. That takes 14 changes for RSI
  and ATR, and 28 bars for ADX; values before that are missing.
- No smoothed value ever includes a change across a gap.

| Statistic | Definition |
|---|---|
| `ret_k`, k ∈ {4, 24, 72, 168} | `ln(C_t / C_{t-k})` |
| `rvol_k`, k ∈ {24, 168} | Sample std (ddof=1) of the last k one-bar log returns |
| `rsi14` | Wilder RSI: `avg_gain` and `avg_loss` are an EWM with `alpha = 1/14, adjust=False`, seeded by the simple mean of the first 14 changes. `rsi = 100 − 100 / (1 + avg_gain / avg_loss)`; it is 100 when `avg_loss = 0`, and missing when both are 0 |
| `atr14_pct` | Wilder ATR(14) on true range (same EWM), divided by `C_t` |
| `adx14` | Wilder ADX(14): +DM and −DM, Wilder-smoothed DI, DX, then ADX as a Wilder EWM of DX. Missing until 28 bars are present |
| `volz168` | `(V_t − mean(V over the last 168 bars)) / std(ddof=1, same bars)`. Missing if std = 0 |
| `dma50`, `dma200` | `C_t / SMA_n(C) − 1` |
| `btc_ret24` | BTC-USD `ret_24` at the same bar start. Missing if the BTC bar is absent |
| `rel_ret24` | The product's `ret_24` minus `btc_ret24` |

**Warm-up.** Each statistic needs its own lookback before it is defined. On top of that, each product's
first 2,160 bars are never evaluated, because the tercile cut-offs need 2,160 prior values (§3.4).

### 3.2 Trade-management entry features

| Feature | Definition |
|---|---|
| Entry hour block | From `opened_at` (UTC): 00–06, 06–12, 12–18, 18–24 |
| Weekday | Mon–Fri versus Sat–Sun |
| `trigger_open` | The recorded string |
| `model_provenance` | The recorded string; null is its own level |
| Product | As recorded |
| Entry volatility | `rvol_24` tercile of the product at the last hourly bar with `start + 1h <= opened_at`. No intrahour data is used |
| Macro terciles | As in §3.3, at `opened_at` |

### 3.3 Macro/on-chain (daily)

**Lag rule.** A daily value labelled UTC date `D` is used only for decision times at or after
`D + 2 days, 00:00Z`. This is a **lagged historical proxy: point-in-time vendor publication and vintage
availability are unverified**. The values may be revised series, and the report says so.

**Fill.** Each series is forward-filled across missing dates for at most 3 calendar days, then missing.

| Statistic | Definition |
|---|---|
| `mvrv` | The level |
| `mvrv_chg30` | `mvrv_D − mvrv_{D−30 calendar days}`, using filled values |
| `corr_btc_spx90` | Pearson correlation of daily log returns of btc and spx over the last 90 calendar days, using days where both are present. At least 60 such days, else missing |
| `dxy_chg20` | `ln(dxy_D / dxy_{20th prior observed value})` |
| `ry_chg20` | `real_yield_D − real_yield at the 20th prior observed value` (percentage points) |
| `mvrv_lt1` | Flag: `mvrv < 1` |

### 3.4 Conditions

**Tercile cut-offs.**
- For a price statistic, `q1` and `q2` are the 1/3 and 2/3 quantiles (linear interpolation) of that
  product's previous 2,160 grid slots. The window ends at the slot before `t`, needs at least 2,000
non-missing values, and
  excludes the current bar, so a value never enters its own cut-off.
- For a macro statistic, the cut-offs come from the previous 90 calendar days of lagged values, needing
  at least 60.

**Bins.** `low: x <= q1`, `mid: q1 < x <= q2`, `high: x > q2`. A tie goes to the lower bin.

**The flag.** `mvrv_lt1` is a separate condition dimension with one level. It may pair with an `mvrv`
tercile condition. Empty or redundant pairs are still counted in N.

The 19 tercile statistics give 57 conditions; with the flag, there are **58**.

## 4. Families, cohorts, windows, folds and grammar (C3, C5)

**Hurdle, in every family.** `t* = sqrt(2 ln N_family)` is a **frozen heuristic hurdle**. The score
`sqrt(k) * m / s` (k folds, s from k fold means) would at best follow a t distribution with k−1 degrees
of freedom under iid-normal assumptions, not a normal one. So the hurdle has no calibrated error rate,
and the trials are correlated. An effective-N estimate is reported as a diagnostic only and never
changes a label.

**Labels.** Each trial gets exactly one, checked in this order:
1. `INSUFFICIENT_SUPPORT`: below the family's support floor, an empty fold, or `s = 0`. This is
   structural, and it is never read as evidence against the rule.
2. `CANDIDATE`: support is met, at least k−1 of the k individual fold means are > 0, and
   `sqrt(k) * m / s > t*`, where m is the mean of the fold means.
3. `NOT_SELECTED`: otherwise.

### 4.1 Family P — price/volume and macro conditions (primary)

| Item | Frozen value |
|---|---|
| Cohort | Every product whose hourly file covers the evaluation window with at most 1 % of bars absent. Selection uses only bar presence, never prices or returns, and is recorded before scoring. The cohort is today's listing, so results are **survivor-conditioned**, which the report states. **This is the primary cohort**, because BTC/ETH alone cannot meet support at 72 h or 168 h (Codex C3). BTC-USD and ETH-USD results are reported alongside, labelled descriptive, with no gate applied |
| Evaluation window | Starts at the later of 2025-07-13T00:00Z and each product's own warm-up end (2,160 bars after its first bar); ends at the T_END rule (§2.2) |
| Folds | k = 6 contiguous equal-time blocks of the common window, 2025-07-13T00:00Z to 2026-10-03T00:00Z. A trade belongs to the block containing its entry, and is dropped if its exit falls in a later block |
| Trades | Long, one open position per product (non-overlapping), from the clock in §2.1 |
| Outcome | `ln(exit_open / entry_open) − ln(1 / (1 − 0.006)^2)`, i.e. 0.6 % per side, 1.2 % round trip (the retail taker rate of prior screens; the operator is researching fees, so no new rate is used). Sensitivities at 0.4 % and 0.2 % per side are reported, never used for labels |
| Fold statistic | The mean outcome over the fold's trades, pooled across products. m is the mean of the 6 fold means; s is their std (ddof=1) |
| Support floor | At least 300 trades in total, and at least 30 in every fold |
| Grammar | Conjunctions of 1–3 conditions on distinct dimensions, × h ∈ {24, 72, 168}: 58 + 1,596 + 27,702 = 29,356 rules → **N_P = 88,068**, t* = 4.771973 |

### 4.2 Family M — trade-management entry cohorts (secondary)

**What it measures.** This family asks whether **selecting** a subset of the trades actually taken, by
entry-time features, had a higher mean recorded net return. It is a selection or abstention question.
It is **not** an exit-policy or treatment effect, and it says nothing about trades not taken.

| Item | Frozen value |
|---|---|
| Cohort | The eligible rows of §2.3 step 5, those that pass the strict-parse and window checks. Scored rows are those that also pass step 7. Support counts only scored rows |
| Outcome | `pnl_net / usd_open`, the recorded paper net return including the recorded fees. No new holds or counterfactual exits are computed |
| Window | 2026-04-12T00:00Z to T_END, by `opened_at` |
| Folds | k = 4 contiguous equal-time blocks of that window, by `opened_at` |
| Fold statistic | As in family P: m and s (ddof=1) over the 4 fold means |
| Support floor | At least 100 trades in total, and at least 15 in every fold |
| Grammar | Conjunctions of 1–2 conditions on distinct dimensions. Dimensions: hour block (4 levels), weekday (2), `trigger_open` (observed levels), `model_provenance` (observed levels), product (only levels with at least 15 trades in total, counted from the eligible rows' `product_id` column (§2.3 step 5) before any outcome is fetched; the rest are pooled as `other`), entry-vol tercile (3), the five macro terciles (3 each), and `mvrv_lt1` (1) |
| N_M | Computed from these level counts by the frozen code, written to the manifest, and committed in the run log **before** any outcome column is aggregated. t* = sqrt(2 ln N_M) |

### 4.3 Catalogue

`N_total = N_P + N_M`, recorded. Each family is labelled at its own N. The report also counts how many
trials across the whole catalogue are CANDIDATEs.

## 5. Proposal policy (one candidate at most)

1. If family P has any CANDIDATE, propose the one with the largest score `sqrt(6) * m / s`. Ties break
   by fewer conditions, then shorter h, then lexicographic rule id.
2. Otherwise, if family M has any CANDIDATE, propose its top trial by the same ordering (with k = 4).
3. Otherwise propose nothing and report the label counts per family.

The proposal is motivation for a separate forward preregistration, not a result. All other CANDIDATEs
are listed as unconfirmed.

## 6. Code: modules, signatures, contracts (coding standard)

Package `backend/tools/stat_combos/`: pure functions, no module state, and constants derived where
possible (`N_CONDITIONS = len(CONDITIONS)` etc.). Tests live in `backend/tests/test_stat_combos_<module>.py`
and are written first.

```python
# clock.py
T_END: Final[datetime]                                   # 2026-10-03T00:00Z
def available_bars(df: pd.DataFrame, t_end: datetime) -> pd.DataFrame:
    """Rows with start + 1h <= t_end. Raises ValueError if `start` is not tz-aware UTC or not
    strictly increasing. Returns an empty frame if none qualify."""
def trade_window(entry_start: pd.Timestamp, h: int) -> tuple[pd.Timestamp, pd.Timestamp]:
    """(entry_open_time, exit_open_time) for decision bar start and hold h hours. Raises on h <= 0."""

# stats_price.py  (each returns a float Series aligned to bars, NaN = missing; one statistic per function)
def log_return(close: pd.Series, k: int) -> pd.Series
def realised_vol(close: pd.Series, k: int) -> pd.Series
def rsi_wilder(close: pd.Series, n: int = 14) -> pd.Series
def atr_pct_wilder(high: pd.Series, low: pd.Series, close: pd.Series, n: int = 14) -> pd.Series
def adx_wilder(high: pd.Series, low: pd.Series, close: pd.Series, n: int = 14) -> pd.Series
def volume_z(volume: pd.Series, n: int = 168) -> pd.Series
def dist_ma(close: pd.Series, n: int) -> pd.Series
def mask_gaps(stat: pd.Series, start: pd.Series, lookback: int) -> pd.Series
    """NaN wherever the lookback window contains a missing hourly bar."""

# stats_macro.py
def lag_to_hourly(daily: pd.Series, hourly_index: pd.DatetimeIndex, lag_days: int = 2,
                  max_fill_days: int = 3) -> pd.Series
def macro_statistics(src: pd.DataFrame) -> pd.DataFrame
    """Daily mvrv, mvrv_chg30, corr_btc_spx90, dxy_chg20, ry_chg20, mvrv_lt1 per §3.3."""

# conditions.py
def tercile_bins(stat: pd.Series, window: int, min_periods: int) -> pd.Series
    """Int8 0/1/2 (low/mid/high) from prior-window quantiles, excluding the current value;
    -1 = missing. Ties go to the lower bin."""
def enumerate_rules(dims: Mapping[str, int], max_size: int) -> list[Rule]
def trial_count(dims: Mapping[str, int], max_size: int, horizons: Sequence[int]) -> int

# trades.py
def to_dense_grid(df: pd.DataFrame) -> pd.DataFrame
    """Reindex to a complete hourly UTC grid, first to last bar; missing slots are all-NaN rows.
    Raises ValueError on an off-hour, duplicate or non-increasing `start`."""
def attempts(rule_mask: np.ndarray, h: int) -> np.ndarray
    """Decision slots of admitted attempts on a dense grid: an attempt at b blocks admission until
    b + h, whatever its later scorability. rule_mask is False at missing slots. Raises on h <= 0."""
def trade_outcomes(open_: np.ndarray, decision_slots: np.ndarray, h: int,
                   cost_per_side: float) -> np.ndarray
    """Net log outcome per attempt from opens at slots b+1 and b+1+h of a dense grid; NaN when
    either open is missing, non-finite or beyond the array (unscorable)."""
def wilder_by_run(x: pd.Series, n: int, seed: Callable[[pd.Series], float]) -> pd.Series
    """Wilder EWM computed separately on each contiguous non-NaN run, reseeded per run."""
def assign_folds(entry_times: np.ndarray, exit_times: np.ndarray, edges: np.ndarray) -> np.ndarray
    """Fold id per trade; -1 if the exit falls in a later fold (purged)."""

# scoring.py
@dataclass(frozen=True)
class TrialScore: fold_means: tuple[float, ...]; fold_counts: tuple[int, ...]; m: float; s: float; score: float; label: str
def score_trial(outcomes: np.ndarray, folds: np.ndarray, k: int, n_family: int,
                min_total: int, min_per_fold: int) -> TrialScore
    """Applies §4 labels in order. Never raises on empty input; returns INSUFFICIENT_SUPPORT."""
def hurdle(n_family: int) -> float
def propose(p_scores: Sequence[RuleScore], m_scores: Sequence[RuleScore]) -> Optional[RuleScore]

# snapshot.py
def parse_utc(text: object) -> Optional[datetime]
    """Tz-aware UTC datetime for a str with zero offset, else None (bad_timestamp)."""
def eligibility(opened: Optional[datetime], closed: Optional[datetime], m_start: datetime,
                t_end: datetime) -> str
    """'eligible' or one exclusion reason, on parsed instants only."""
def outcome_return(usd_open: object, pnl_net: object) -> tuple[Optional[float], Optional[str]]
    """(pnl_net / usd_open, None) if valid, else (None, exclusion reason)."""
def snapshot_trades(db: Path, out_dir: Path, m_start: datetime, t_end: datetime) -> TradeSnapshot
    """Online backup via mode=ro, integrity_check, frozen query, digests (§2.3).
    Raises SnapshotError on integrity failure or if out_dir lies inside the repo."""

# run.py  (orchestrator only)
def main(argv: Optional[Sequence[str]] = None) -> int
    """Loads inputs, writes manifest (inputs, N per family, code commit) BEFORE scoring, scores,
    writes trials.parquet, summary.md. Exit 0 on completion regardless of labels."""
```

**Tests written first** (in addition to those below): exact boundary instants for `opened_at` and
`closed_at`; `Z`, `+00:00` and fractional forms; a naive and a `+05:00` timestamp; a close one second
after T_END excluded; the lower bound M_START; Q2 never run for ineligible ids; each outcome-validity
reason; N_M unchanged by invalid outcomes. Dense grid: starts at 0, 1, 3, 4, 5 h give slot offsets
equal to elapsed hours; an endpoint at a missing slot is unscorable; a missing bar inside a hold does
not matter; an unscorable or purged attempt still blocks admission for h; Wilder state resets at a gap
and a value across it differs from the ungapped one.

- no row with `start + 1h > T_END` is used;
- a trade whose exit is after `T_END` is dropped;
- a trade closed after `T_END` never enters family M;
- each indicator matches a hand-computed fixture;
- a tercile is unchanged by any later value and excludes the current value;
- macro values respect the 2-day lag and the 3-day fill;
- entries never overlap;
- the fold purge;
- N_P = 88,068, and N_M is reproduced from level counts;
- label order: support → candidate → not selected, with s = 0 giving INSUFFICIENT_SUPPORT;
- the proposal's tie order;
- the snapshot refuses an output root inside the repo.

## 7. Outputs and isolation

- **Output root:** `C:\Users\gl450\analysis_archive\stat_combos_<UTC stamp>\` with a run id.
  - `manifest.json`: input hashes, the snapshot digests, T_END, N_P, N_M, N_total, the code commit, and
    the cohort list. It is written before scoring.
  - `trials.parquet`: every trial with its fold means, counts and label.
  - `summary.md`: label counts per family, the proposal if any, and the descriptive BTC/ETH table.
- Nothing is written to repo data directories or the app DB.
- **Compute:** CPU only, one heavy job at a time, and not while a training subprocess runs.

## 8. Changes from rev 1 (Codex C1–C5)

- **C1:** availability clock and cutoff; family M requires entry and close before T_END, filtered in the
  query; online-backup snapshot with a logical digest.
- **C2:** removed the "expected maximum / conservative correction" and significance language. The raw-N
  hurdle is frozen as a heuristic; t5 is acknowledged; effective N is diagnostic only;
  INSUFFICIENT_SUPPORT is separate from NOT_SELECTED.
- **C3:** family P's primary cohort is the survivor-conditioned universe, because BTC/ETH cannot support
  long horizons (BTC/ETH is descriptive only). Each family has its own window, folds and support floor.
- **C4:** every formula, the clock, the quantile rule, ties, minimum periods, the macro lag, fill and
  units are fixed; macro values are labelled point-in-time-unverified proxies; entry volatility uses
  only closed bars.
- **C5:** family M's outcome, scope (selection, not treatment), folds, support and grammar are defined,
  and N_M is committed before outcomes; the proposal and tie policy are added; typed signatures added.
- **C6 (rev 3):** eligibility on strictly parsed UTC instants; a lower bound M_START on the window;
  a timestamp-only Q1, then cohort and N_M, then outcome query Q2 for eligible ids only; outcome-validity
  exclusions with counted reasons.
- **C7 (rev 3):** dense hourly grid with missing slots kept; endpoint-only scorability; admission that
  does not depend on scorability or folds; Wilder state reset and reseeded at every gap; label 2 reworded
  to individual fold means.
