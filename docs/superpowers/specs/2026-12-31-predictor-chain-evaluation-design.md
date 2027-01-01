# Predictor-chain evaluation: design

Status: draft for operator approval. Author pm-claude; reviewer pm-codex. Date 2026-12-31.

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
  overwrites it. Each chain's paper trial runs on its own shadow backend (8002+) with its own DB
  copy, output root and run id (AGENTS.md "Run isolation"). Starting one needs operator approval.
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
9. **Fixed start and end dates** and the minimum trade count.
10. **Predeclared ablations.** For each step, the chain without that step (or with a stated neutral
    replacement). These are computed alongside the trial as diagnostics only (section 6.5).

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

The frozen chain runs forward on its shadow backend for a short fixed period. This checks that live
inputs arrive, signals are produced at the expected cadence and nothing crashes. Any profit is
discarded. A code fix here is allowed but creates a new frozen hash, and G2 restarts.

### 6.3 G3: the paper trial (the one scored test)

- The frozen chain hash, config and registration are recorded before the first scored bar.
- **Primary metric:** net paper P&L after the registered costs, as a daily return series, compared
  with each baseline.
- **Pass bar:** the mean daily net excess return over cash is positive at a preregistered one-sided
  confidence level, AND it beats the named baseline. On attempt k within a family, the level is
  divided by k (a simple multiple-testing guard).
- **Length:** the later of the registered end date and the minimum trade count. Both come from a
  power estimate made at registration, e.g. the days needed to detect the smallest edge worth having
  at the chosen level, given volatility seen in development. If that length is impractical, the
  registration must say so and the trial is labelled "insufficient power" from the start, not
  stretched afterwards.
- No extensions, no early "pass", no setting changes during the trial.

### 6.4 Kill and invalidation rules

- **Kill (recorded as failed):** a drawdown beyond the registered limit, or net P&L below the
  registered floor at a registered checkpoint.
- **Invalid (recorded as invalid, not failed):** input data breaks (gaps, stale feeds, wrong bars)
  covering more than a registered share of the trial; any code or setting change mid-trial; an
  isolation breach. Missing data is never counted as flat or cash.
- An invalid trial can be rerun once with the same registration, on new forward data.

### 6.5 Step diagnostics during the trial

Alongside the scored chain, the trial logs:
- each step's own output (state, forecast, signal, size, modelled cost);
- the predeclared ablation variants, computed from the same inputs without separate books.

These are diagnostics only. They cannot replace the chain or rescue a failure. Their purpose is to
show which step broke, for the revision rule.

## 7. Revision rule (changing the combination)

From the operator: if a sequence is incorrect, the combination may need to change.

1. A failed or killed chain stays recorded as failed. It is never re-scored.
2. The diagnosis uses the step diagnostics (6.5) to name which step or ordering is believed wrong,
   and why.
3. The changed chain is a **new registration** in the same family. It records:
   - the change and the reason for it, citing the diagnosis;
   - the attempt number k.
4. It goes through G1 to G3 again. Its paper trial uses only data after its own freeze; it is never
   scored on a previous trial's window.
5. The pass bar tightens with k (6.3).
6. **Family budget: 3 attempts.** After the third failure the family closes, as the slow-trend family
   did under rule 58.102, unless the operator explicitly extends it. The number is pm-claude's
   proposal for operator confirmation.
7. An invalid trial (6.4) does not use up an attempt.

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

- The 3-attempt family budget, and the confidence level divided by k.
- Ablations computed as diagnostics without extra paper books.
- The G2 plumbing check exists and is unscored.
- Cash plus one named baseline.
- An invalid trial does not use an attempt and may be rerun once.

## 11. Left to the builder

- The registration template file and its machine-readable form.
- Exact metric definitions:
  - QLIKE or an alternative volatility loss;
  - the ES coverage test;
  - the multiple-testing correction for G1 direction skill.
- The power-estimate procedure and the default confidence level.
- Shadow-backend launch and teardown steps for a trial, within existing run-isolation rules.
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
   document fixes its rule, thresholds or cadence. Development observations so far that the claim
   must respect:
   - the venue closes between sessions (observed once, 22:00-23:00 UTC) and reports it in
     `fcm_trading_session_details`; a closed session is "market closed", never missing data, so
     the no-cash-for-missing-data rule (6.4) stays intact;
   - funding is one value per hourly `funding_time` and none accrues in a closed hour;
   - whether the public snapshot rate equals the rate charged is unverified, so the registered
     cost model must state which rate it uses.
3. **Two-stage registration.** Stage 1 is the **claim**: steps, order, reasoning, roles, costs,
   baselines, metric, pass-bar method and family/attempt. It is written and hashed (committed or
   recorded in the ledger with its SHA-256) before any development fitting. Stage 2 is the
   **freeze addendum**: fitted settings, artifact hashes, power estimate, trial length and dates.
   It is written after G1 and before G2. Any change to a stage-1 field after hashing makes a new
   claim.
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
   does not enter G3. It is recorded as "not evaluated (insufficient power)" and uses no attempt.
   The claim can be re-scoped (e.g. a larger smallest-edge-worth-having, or a different cadence) as a
   new stage-1 claim.
8. **P&L source.** The evaluator computes G3 net P&L from the harness's own gross fills and the
   registered fee, and reports it as the evidence number. The backend `trades` table and
   `pnl_net` are not involved, because the harness has its own DB.
9. **Inputs.** A chain may only use inputs with a live public source and gap detection already
   recorded, e.g. the market recorder streams and stored candles. G1 checks eligibility; a chain
   needing a new feed waits for a separate, reviewed collection change.
