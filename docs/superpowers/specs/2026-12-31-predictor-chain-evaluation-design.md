# Predictor-chain evaluation: design

Status: operator-approved 2027-01-01; amended for peer review R1-R5 (section 13). Author pm-claude;
reviewer pm-codex. Date 2026-12-31.

## 1. Intent

Any model that claims to predict markets must prove it the same way before it is called a predictor.
The operator's framing (2026-12-31):

- The thing being proven is a **chain**: several algorithms, each with one job, in a fixed order. It
  is not a single model.
- The sequence is **decided up front from reasoning**, then **tested once**.
- Passing earns a **paper-trading trial** that runs "for a while to prove value".
- If a sequence turns out to be wrong, the combination **may need to change**.

Why: the project's history is a pile of one-off claims. These include 20-day AUCs, backtests later
found to leak future bars (invariant 22), and exploratory searches of about 92k trials. Each looked
like evidence in isolation, and none survived. One gate, applied the same way every time, stops a
convenient number from being read as proof.

## 2. Goals, non-goals, anti-goals

Goals
- One registration format for a chain: steps, order, settings, reasoning, costs and end date.
- Cheap early stops. Most chains should die at the offline stage, before costing paper time.
- Exactly one scored test per chain: a forward paper trial with its pass bar written down in advance.
- A revision path that allows changing the combination without turning "tested once" into "tested
  until it passes".
- Every outcome recorded (failed, invalid, insufficient, passed) in the model catalogue
  (PM-MODEL-CATALOG-20261231), with no silent retries.

Non-goals
- Choosing which chain to build. That is a separate research decision; this design only judges one.
- Real-money trading. A paper pass is evidence for an operator decision, not authorization.
- Searching over chains. Ranking many candidates and promoting the best is ruled out.

Anti-goals (failure even if it "works")
- A chain that passes because its settings or order were adjusted after seeing paper results.
- A paper "pass" that only reflects market fills at quoted prices, a fee lower than assumed, or
  missing data counted as flat.
- Paper trials that disturb the live 8001 paper book.

## 3. Constraints (from the project, not chosen here)

- **One paper book on 8001.** The shared `agent_state` row means a second state-writing backend
  overwrites it. Each chain's paper trial runs in its own separate harness (12.1) with its own DB,
  output root and run id (AGENTS.md "Run isolation"). Starting one needs operator approval.
- **Timing rules.** Historical reconstruction uses closed bars only (invariant 22). Outcome labels
  follow invariant 25. Validation folds train only on earlier rows (invariant 29). Profit is
  reported net beside gross (invariant 26).
- **Costs.** 1.2% round trip (0.6% per side) is the operator's working assumption, not a verified
  schedule. It is the default cost in every gate, with the assumption labelled.
- **Fills.** Paper fills are market fills. The maker shadow measures price paths, not fill rates
  (invariant 23). Any execution step claiming maker economics cannot be proven by paper alone, and
  must say so.
- **Statistical power.** A few weeks of paper trading cannot distinguish a small edge from luck.
  Trial length must be set from a power estimate, not from patience (see 6.3).

## 4. Approaches considered

- **A. Develop on history, then one forward paper test (chosen by operator).** History is used only
  to build and to check that each step does its own job. The chain is never scored for profit on
  history. The frozen chain then paper-trades once, under pre-written rules. Chosen because it is the
  only version where "tested once" is provable, and it matches the futures funding rule process.
- **B. One historical test, then paper to confirm.** Faster to a first verdict, but needs an
  untouched historical stretch, and the project's reserved history has been reused before. It also
  gives two scored looks.
- **C. Tournament of chains in shadow.** Rejected by the operator's "tested once": ranking many
  chains selects a lucky one.

## 5. Chain registration (the claim)

Written before any development data is fitted. It becomes immutable when the trial starts. Fields:

1. **Chain ID and family.** The family is the underlying idea; revisions share a family (section 7).
   Include the attempt number within the family.
2. **Steps in order.** For each step:
   - role: one of regime-filter / volatility / direction / sizing-risk / execution / other-declared;
   - inputs: exact fields and bar type;
   - output: what it passes to the next step;
   - method;
   - fitted settings or artifact hash;
   - training window and data identity.
3. **Reasoning for the order.** In plain words, why each step comes where it does and what market
   behaviour it relies on. This is the "decided from reasoning" record.
4. **Universe, horizon, decision cadence and position rules.**
5. **Costs.** The fee per side (default 0.6%, labelled unverified) and the slippage assumption.
6. **Baselines.** Cash (no trades), plus one simple named alternative fixed in advance, such as
   buy-and-hold of the same universe at the same exposure.
7. **Primary metric and pass bar** (section 6.3).
8. **Kill rules and invalidation rules** (section 6.4).
9. **Fixed calendar start and end dates** and the minimum trade count. The end date is the only
   stopping rule (6.3); the trade count never moves it.
10. **Predeclared ablations.** For each step, the chain without that step (or with a stated neutral
    replacement). These are computed alongside the trial as diagnostics only (section 6.5).
11. **Accounting and valuation contract** (required, not a builder choice; values are registration
    work):
    - units and currency, initial capital, leverage, and how notional and exposure are set;
    - fill model: which executable price is used (e.g. best ask to buy, best bid to sell) and its
      timestamp, the slippage and latency allowance, and how partial, rejected or unavailable fills
      are treated;
    - funding: sign convention, the rate used (snapshot or other), the notional it applies to, and
      when it settles;
    - valuation: open positions are marked to market at every daily mark and at the end, including
      across market closures and the price gap at reopen; terminal inventory is liquidated at the
      end date under the fill model;
    - the return denominator (e.g. equity at the start of each UTC day).
    Both baselines use the same clock, capital, cost, funding and valuation convention as the chain.

## 6. Stage gates

Every gate has two outcomes only: stop (recorded with a reason) or continue.

### 6.1 G1: offline step checks (history, development only)

Each step is checked on its own job, not on chain profit:

| Role | Must show (on development history, closed bars, earlier-only folds) |
|---|---|
| Regime filter | Its states are stable (not flipping bar to bar), and the next step's own metric differs materially between states |
| Volatility | Forecasts beat a naive baseline (e.g. trailing realized vol) on a stated loss (e.g. QLIKE) |
| Direction | Out-of-fold skill beats base rate after correcting for the number of variants tried; skill per signal exceeds round-trip cost by a stated margin |
| Sizing/risk | Realized loss limits hold at the stated level on development data (e.g. ES coverage) |
| Execution | Modelled cost is at or below the cost assumption under stated fill conditions; otherwise the claim is downgraded to "market fills" |

Also in G1:
- a data-timing audit (invariants 22/25/29);
- a leakage check on every input;
- one development simulation of the whole chain, used only to confirm it runs end to end and trades
  at the expected rate. Its profit is not recorded as evidence and does not gate anything.

### 6.2 G2: plumbing check (forward, short, not scored)

The frozen chain runs forward in its harness for a short fixed period. This checks that live
inputs arrive, signals are produced at the expected cadence and nothing crashes. Its profit is not
computed or reported. A code fix here is allowed but creates a new frozen hash, and G2 restarts.
Every G2 start is entered in the run index (section 7) with its hash, dates and reason. G2 data is
never scored.

### 6.3 G3: the paper trial (the one scored test)

- G3 starts only after the final successful G2 and the final freeze. Its start and end dates are
  written in the freeze addendum before the start date and are never backdated. No G1 or G2 data is
  scored.
- The frozen chain hash, config and registration are recorded before the first scored bar.
- **Primary metric:** net paper P&L under the accounting contract (5.11), as a daily return series
  on the registered denominator, compared with each baseline on the same convention. Gross is
  reported beside net (invariant 26), with data coverage.
- **Significance budget.** Terms: the significance level is alpha; the confidence level is 1 - alpha.
  Each family has a family significance level alpha_F (default 0.05), split into a fixed allocation
  frozen in the root claim, with the allocations summing to at most alpha_F. The default is
  alpha_F / 3 for each of the 3 attempts. Each attempt's allocation is split into two run shares,
  frozen before that attempt's first G3 start: one for the original run and one for its possible
  rerun (6.4). The default is alpha_F / 6 each. Unused shares expire; nothing is split, moved or
  recycled after an outcome is seen, and re-scoping a claim cannot reuse an allocation. The run
  index (7.0) records each share as reserved, spent or expired. The arithmetic bounds the chance of
  any false pass within one family at alpha_F, conditional on each run's test having its stated
  size (see the pass bar). It does not bound error across families; the global trial count (12.5)
  is disclosure only. An operator extension past 3 attempts must name its new allocation before any
  new data is collected, and the family's stated error bound then becomes the new total.
- **Pass bar (executable test).** With alpha_k the run's allocation, both of these must hold:
  1. the mean daily net excess return over cash is positive: a one-sided moving-block bootstrap
     lower bound at level alpha_k is above zero;
  2. the mean daily paired difference against the named baseline is positive, by the same test at
     the same alpha_k.
  Requiring both (an intersection-union test) keeps the false-pass chance at or below alpha_k
  without splitting it, if each component test has its stated size.
- **What the test does and does not guarantee.** The lower bound is a moving-block bootstrap
  percentile bound on the mean. Its level is nominal and model-conditional: it holds approximately
  under stationarity, weak serial dependence and finite variance, with enough independent blocks
  and enough observed tail behaviour. It is not a finite-sample guarantee. A strategy that earns a
  little most days and rarely loses a lot can show no loss in a short trial; resampling cannot
  reveal losses that never occurred, so the bound would wrongly pass. The design therefore requires:
  1. the construction is registered exactly: block scheme and length, resamples, seed and the
     percentile rule;
  2. degeneracy gates, applied before the pass bar: a minimum number of scored days, a minimum
     number of blocks (days / block length), and a non-degenerate series (a minimum count of
     losing days and a non-zero spread); failing a gate gives "insufficient evidence", never a pass;
  3. size and power validation before G3: on preregistered null stress models (mean excess return
     at or below zero, including serial dependence and rare large losses calibrated to development
     data and to the chain's own worst plausible loss), the registered test at the registered
     trial length must show a simulated false-pass rate at or below alpha_k within stated Monte
     Carlo error. If it does not, the chain does not enter G3 until the claim is re-scoped (longer
     trial, stricter gates or another valid test), as a new stage-1 claim in the same family;
  4. results are reported as "nominal, model-conditional" evidence with the validation report
     beside them. The registration supplies exact values; none of these requirements is optional.
- **Length:** a fixed calendar end date, set from a power estimate at registration (days needed to
  detect the smallest edge worth having at alpha_k with the registered power, given development
  volatility; the assumptions are written down). If the minimum trade count is not reached by the
  end date, the result is "insufficient evidence", not an extension. If the power estimate gives an
  impractical length, the chain does not enter G3 (12.7).
- No extensions, no early "pass", no setting changes during the trial.

### 6.4 Kill and invalidation rules

- **Kill (recorded as failed):** a drawdown beyond the registered limit, or net P&L below the
  registered floor at a registered checkpoint.
- **Invalid (recorded as invalid, not failed):** input data breaks (gaps, stale feeds, wrong bars)
  covering more than a registered share of the trial; a running code hash that differs from the
  frozen hash; an isolation breach. Missing data is never counted as flat or cash. A market closure
  reported by the venue's own session status is not missing data, but held inventory stays marked
  to market through it (5.11).
- **Mechanical adjudication.** The evaluator applies the registered invalidation rules to recorded
  facts (coverage counts, hash checks, isolation checks). Nobody decides validity after seeing
  results. An invalid run's window, data and computed result are kept and reported beside the
  rerun; they are never deleted.
- **One rerun per attempt.** An invalid run can be rerun once under the same economic claim. The
  rerun gets new dates in a new immutable freeze addendum (the old one is not edited) and may use a
  corrected implementation of the same claim (a new code hash, back through G2). It spends the
  rerun's share of the attempt's significance allocation (6.3). A second invalid run ends the
  attempt as invalid.

### 6.5 Step diagnostics during the trial

Alongside the scored chain, the trial logs:
- each step's own output (state, forecast, signal, size, modelled cost);
- the predeclared ablation variants, computed from the same inputs without separate books.

These are diagnostics only. They cannot replace the chain or rescue a failure. Their purpose is to
show which step broke, for the revision rule.

## 7. Revision rule (changing the combination)

From the operator: if a sequence is incorrect, the combination may need to change.

0. **Root claim and run index.** A family starts with an immutable, hashed root claim: the idea, the
   family significance level alpha_F and its per-attempt allocation (6.3), and the attempt budget.
   An append-only run index records every G2 and G3 start in the family: exact code and
   registration hashes, dates, reason, the attempt consumed, and each significance share reserved,
   spent or expired. Relabelling a claim or opening a new family for the same idea does not reset
   the budget. The peer reviewer of each registration
   checks that it names the right family; a claim derived from a failed or invalid one names that
   family.
1. A failed or killed chain stays recorded as failed. It is never re-scored.
2. The diagnosis uses the step diagnostics (6.5) to name which step or ordering is believed wrong,
   and why.
3. The changed chain is a **new registration** in the same family. It records:
   - the change and the reason for it, citing the diagnosis;
   - the attempt number k.
4. It goes through G1 to G3 again. Its paper trial uses only data after its own freeze; it is never
   scored on a previous trial's window.
5. Each attempt is tested at its own frozen allocation of the family significance level (6.3).
6. **Family budget: 3 attempts.** An attempt is reserved and consumed at its first G3 start,
   whatever its end: pass, fail, kill, invalid (after its one rerun) or insufficient evidence. The
   family closes when all 3 attempts are consumed, as the slow-trend family did under rule 58.102,
   unless the operator explicitly extends it with a named allocation (6.3). Not entering G3 for
   insufficient power or a failed size validation (6.3, 12.7) consumes nothing. The number is
   pm-claude's proposal for operator confirmation.
7. A corrected implementation of the same economic claim is allowed only as the rerun of an invalid
   run (6.4). A bug found after a valid failed or killed run does not reopen it; the fixed chain is a
   new attempt. Any change to a stage-1 claim field is a new attempt.
8. An invalid run is not a failure and does not start a new attempt: its rerun belongs to the same
   attempt and uses the rerun share frozen for it (6.3, 6.4). An invalid run cannot pass. If the
   rerun is also invalid, the attempt ends invalid and stays consumed. Changes to dates or code
   during G2 are immutable addenda within the same claim; a changed economic claim stays in the same
   root family.

## 8. Records

- Every registration, gate outcome, trial result and revision gets a catalogue entry. It records the
  evidence class, lifecycle, outcome, family, attempt number, superseded_by and invalidated, per the
  PM-MODEL-CATALOG schema.
- Every trial has a ledger action, with the operator as decision owner for G3 start and for any
  money decision after a pass.
- Peer review of the exact registration (pm-codex or pm-claude, whichever is not the author) is
  required before freeze.

## 9. Decided by the operator

- The unit is a chain of algorithms in a fixed order.
- The order is decided from reasoning, then tested once.
- Passing leads to paper trading for a while to prove value.
- Approach A.
- Revisions are allowed (section 7 makes them honest).
- First delivery: the framework plus the futures funding-sign rule as the first chain (12.2).

## 10. pm-claude's calls (operator may override)

- The 3-attempt family budget, consumed at each attempt's first G3 start; alpha_F = 0.05 split
  alpha_F / 3 per attempt, frozen before that start as alpha_F / 6 for the original run and
  alpha_F / 6 for a possible rerun, with unused shares expiring.
- The intersection-union pass bar with a moving-block bootstrap, with degeneracy gates and
  pre-G3 size validation, reported as nominal, model-conditional evidence.
- Ablations computed as diagnostics without extra paper books.
- The G2 plumbing check exists and is unscored.
- Cash plus one named baseline.
- An invalid run does not use an attempt and may be rerun once, from the same significance
  allocation.

## 11. Left to the builder

- The registration template file and its machine-readable form.
- Exact metric definitions:
  - QLIKE or an alternative volatility loss;
  - the ES coverage test;
  - the multiple-testing correction for G1 direction skill.
- The power-estimate procedure (its assumptions are registered per chain; 6.3).
- Harness launch and teardown steps for a trial, within existing run-isolation rules.
- The step-diagnostic log schema.

## 12. Builder-check resolutions (pm-claude's calls unless marked)

A fresh reviewer read sections 1-11 as a builder. Answers:

1. **What runs a chain forward.** A separate forward paper harness, not `main.py`. It has its own
   DB file, output root and run id, and reads inputs from the existing public data sources (the
   market recorder archive and public REST). The chain's own sizing and exit steps decide trades, and
   the backend's exit ladder (invariants 3/4/19/20) does not apply. This keeps the live backend and
   its invariants untouched and needs no 8001 or 8002 backend change. Its launch is still an
   operator-approved step. The freeze hash is: git commit SHA of the harness and chain code, plus
   artifact hashes, plus a canonical-JSON hash of the config.
2. **Scope of the first delivery (operator, 2027-01-01).** The framework plus one first
   chain taken through G3: the futures funding-sign rule on the Coinbase nano perps. It is a two-step
   chain (regime by funding sign, then long or cash) whose inputs the market recorder already collects.
   Its stage-1 claim is written only after the recorder's development period; nothing in this
   document fixes its rule, thresholds or cadence. Development observations so far (from public
   product snapshots polled every 5 minutes, one recorder run, first 18 hours). They are observations
   and working hypotheses, not verified venue rules:
   - Observed: the product's `fcm_trading_session_details` reported a closed session once (OPEN at
     the 22:00 UTC poll, CLOSE at 22:05, PRE_OPEN at 22:55, OPEN at 23:05). Closure is read from that
     field only. Absence of ticks is not closure: an ETP trade printed at 22:02 and the order book
     resumed at 22:49, during the closed and pre-open states.
   - Observed: each published `funding_time` carried a single funding value across all its polls
     (17 of 17 hours per product), and no `funding_time` of 23:00 was published. Hypothesis, not
     verified: no funding is charged for a closed hour. An unpublished hour is not zero carry; the
     accounting contract (5.11) must state how it is treated.
   - Unverified: whether the public snapshot rate equals the rate actually charged. Until it is
     verified, any result is a model-based paper result conditional on the stated funding
     assumption, not verified realized profit.
   - A closed session is "market closed", never missing data, so the no-cash-for-missing-data rule
     (6.4) stays intact. It is not cash either: held inventory stays marked to market through it,
     including the reopen gap (5.11).
3. **Two-stage registration.** Stage 1 is the **claim**: steps, order, reasoning, roles, costs,
   baselines, metric, pass-bar method and family/attempt. It is written and hashed (committed or
   recorded in the ledger with its SHA-256) before any development fitting. Stage 2 is the
   **freeze addendum**: fitted settings, artifact hashes, power estimate, trial length and dates.
   It is written after G1 and before G2. Any change to a stage-1 field after hashing makes a new
   claim. Addenda are immutable: new dates or a new code hash (after a G2 fix or for an invalid-run
   rerun) go in a new hashed addendum that cites the one it supersedes; none is edited.
4. **Records.** Use the PM-MODEL-CATALOG field names as they stand in its current draft (evidence
   class, lifecycle, outcome, family, attempt, superseded_by, invalidated). Reconcile with the final
   catalogue schema when it lands. Records stay private (`.coordination/` and the ledger), because
   the repo is public. Do not block on the catalogue.
5. **Concurrency.** One G3 trial at a time across all families by default, so parallel trials cannot
   become a de-facto tournament. A global running count of all G3 trials ever started is kept and
   shown beside every result. The operator can raise the cap.
6. **Ablations.** Decision traces only: each step's output, and where an ablated variant's decision
   would differ. There is no per-variant P&L simulator.
7. **Insufficient power.** If the power estimate shows the trial length is impractical, the chain
   does not enter G3. It is recorded as "not evaluated (insufficient power)" in the run index and
   uses no attempt and no significance, because no trial data has been scored.
   The claim can be re-scoped (e.g. a larger smallest-edge-worth-having, or a different cadence) as a
   new stage-1 claim in the same root family; re-scoping reuses no allocation (6.3). A failed size
   validation (6.3) is treated the same way.
8. **P&L source.** The evaluator computes G3 gross and net P&L from the harness's own records under
   the registered accounting contract (5.11): fills at the registered executable price, fees,
   slippage, funding cashflows, mark-to-market of open positions at each daily mark and across
   closures, and terminal liquidation. It reports both as the evidence numbers, with coverage. The
   backend `trades` table and `pnl_net` are not involved, because the harness has its own DB. The
   harness never imports live-book defaults and never opens the app DB.
9. **Inputs.** A chain may only use inputs with a live public source and gap detection already
   recorded, e.g. the market recorder streams and stored candles. G1 checks eligibility; a chain
   needing a new feed waits for a separate, reviewed collection change.

## 13. Peer review amendments (pm-codex, PR #159 head 72cc877e)

Operator decisions (section 9) are unchanged. What changed and why:

- **R1, significance.** Dividing by k does not bound family error (alpha + alpha/2 + alpha/3 =
  11 alpha/6). Replaced by a frozen per-family allocation summing to at most alpha_F, reruns
  included, scoped to the family (6.3, 7.0).
- **R2, stopping.** A minimum trade count could move the end date. The end date is now fixed; a
  short count gives "insufficient evidence". The test, baseline comparison, denominator, serial
  dependence handling and power assumptions are now registered (6.3).
- **R3, reruns and budget.** Root claim, append-only run index, mechanical invalidation, kept
  invalid results, one rerun per attempt via an immutable addendum, and G3 only after final G2 and
  freeze (6.2, 6.3, 6.4, 7, 12.3).
- **R4, evidence.** 12.2 restated as observations and hypotheses. Closure is read from the venue's
  session field, not from missing ticks. Supporting evidence (private, hashed) is a recorder
  funding/session check whose output SHA-256 begins 087f5812.
- **R5, accounting.** Required accounting and valuation contract added (5.11, 12.8).

Second round (pm-codex, head d34cc6ad):

- **R6, test validity.** The bootstrap level is nominal, not a finite-sample guarantee; a rare-loss
  strategy can pass a short trial. Added the registered construction, degeneracy gates, pre-G3 size
  validation under null stress models, and "nominal, model-conditional" reporting (6.3).
- **R7, budget accounting.** An attempt is consumed at its first G3 start whatever its end; the
  family closes when 3 attempts are consumed. Run shares (alpha_F / 6 each by default) are frozen
  before the first G3 start and expire unused; the run index records reserved, spent and expired
  shares (6.3, 7.6, 7.8, 10).
