# US Coinbase futures: cost, funding and margin model (research input)

**Status:** proposed research input, docs only. Author pm-claude, reviewer pm-codex. Task
`strategy-futures-model-20261128`, ledger `PM-STRAT-FUT-20261128`.
**Authorizes nothing.** It does not authorize opening an account, placing orders, live or paper futures
trading, collecting data, or changing the backend. Every such step needs the operator's separate approval.
**Source baseline:** main `cfc7d3b`. Research date 2026-11-28.

## 0. Why this exists

The spot account's verified Intro tier is 0.50% maker / 0.90% taker (CHANGELOG 58.98). A taker round trip
therefore costs about 1.8%. In November 2026, paper trading made +$14.17 gross and −$62.93 net, with $77.10
in fees. Fees, not only signal quality, are a binding constraint on any short-hold strategy here. This
document asks one question: **what would the same BTC/ETH exposure cost through Coinbase's US futures?**
It answers from published terms only, and it separates verified facts from unverified ones.

It makes no profitability claim. Lower costs are necessary but not sufficient: the 58.102 conclusion
still stands. We have no validated timing candidate.

## 1. Evidence grades

| Grade | Meaning |
|---|---|
| **V** (verified) | Read in full from a primary source: a CFTC filing (cftc.gov) or the Coinbase developer docs (docs.cdp.coinbase.com) |
| **S** (snippet) | Seen only as a search-engine snippet of a coinbase.com / help.coinbase.com page. Those pages returned HTTP 403 to automated fetch and were not read |
| **NF** | Not found |

Values graded S must not enter any computation that gates a decision until they are confirmed (§7).

## 2. Instruments

US retail access is through Coinbase Financial Markets (CFM, the FCM). The exchange is Coinbase
Derivatives (CDE).

| Contract | Code | Size | Grade | Source |
|---|---|---|---|---|
| nano Bitcoin perp-style | BIP | 0.01 BTC | V | CDE submission #2025-32, cftc.gov ptc06262524818.pdf (2025-06-26) |
| nano Ether perp-style | ETP | 0.1 ETH | S | Coinbase product-table snippet |
| nano Bitcoin dated | BIT | 0.01 BTC | V | #2025-32, App. D (Rule 533 table) |
| nano Ether dated | ET | 0.1 ETH | V | same |
| Bitcoin / Ether | BTI / ETI | 1 BTC / 10 ETH | V | same |

BIP terms (V, #2025-32):
- tick of $5 per BTC, which is $0.05 per contract;
- trading from Friday 5 PM CT to Friday 4 PM CT;
- cash-settled;
- daily settlement at 3:00 PM CT, from the VWAP of trades in the prior 60 s, with fallbacks;
- price limit of 10% of the hourly reference price, followed by a 2-minute halt.

The listing gave BIP a 5-year expiry (Dec 2030). CFTC Letter 26-19 (2026-06-12) gave no-action relief to
remove expiries from perp-style contracts, and the fee schedule of 2026-08-03 names BIP/ETP "Perp" futures.
I found no specific CDE filing that removes BIP/ETP's expiry (**NF**). The model treats BIP/ETP as
non-expiring and funded. The dated BIT/ET contracts are out of scope here because their tick, expiry and
hours are NF.

## 3. Trading fees

**Exchange fee (V).** CDE fee schedule, submission #2026-46 (cftc.gov rules08032613651.pdf), filed
2026-08-03, effective 2026-08-17. For BIT/BIP/ET/ETP:

- Non-Professional, electronic: **$0.10 per side per contract**;
- Professional, electronic: $0.10 per side per contract, the same rate (Appendix A column, per the pm-codex
  review of 32f3fd9; I have not re-read that column myself);
- Market Maker: $0.07;
- block trades: $0.01.

BTI/ETI pay $0.75 per side (Non-Pro). The schedule's Non-Professional definition includes "not using a fully
automated order generating computer system", so **an API bot may be classified Professional**. The published
*exchange* component for the nano contracts is the same either way. What remains unresolved (O3) is how CFM
classifies an API account and what CFM's all-in, account-specific fee is for it.

**CFM all-in retail fee (S, unconfirmed).** According to the Coinbase blog snippet:

- "as low as" **0.02% of notional per contract**, with a **$0.15 minimum per contract**;
- "inclusive of exchange, clearing, and NFA fees".

Conflicting older figures exist: 0.05% with a $0.20 minimum (an older blog post), and a stale "0.05%"
during the beta (developer docs). No maker/taker split and no volume tiers were found (NF). The model
therefore carries **two fee scenarios** and no single point value:

| Scenario | Per-side fee per contract |
|---|---|
| F-low (S) | max(0.0002 × notional, $0.15) |
| F-high (S) | max(0.0005 × notional, $0.20) |

Here notional = contract size × futures price. No fee on funding, holding or settlement was found (NF), so
the model assumes none and lists that as an assumption.

## 4. Funding (BIP/ETP) — verified mechanics

Source: #2025-32 App. B (2025-06-26). These are the BIP terms **as listed in 2025**. The current BIP/ETP
terms are not verified: filing #2026-67's "unchanged methodology" statement covers only its own Appendix A
index contracts, not BIP/ETP. ETP is assumed to use the same formula, which is an assumption (O5).

- Premium_h = TWAP over the hour (20 samples, 3 min apart) of (FuturesMark − SpotMark) / SpotMark / 24.
- FR_h = 0.75 × Premium_h + 0.25 × FR_{h−1}.
- There is **no cap, clamp or interest term** in the filed US formula. The ±0.025% damper and caps often
  quoted belong to Coinbase International (INTX), a different product.
- Payment_h = FR_h × quantity × multiplier × FuturesMark × (−1). A positive rate means **longs pay shorts**.
- Accrual is hourly, with settlement at the mid-day and end-of-day margin runs. No rate is published for an
  hour in which the market is closed.

**Consequence.** Because the premium is divided by 24, a long held through a persistent premium of p
(futures over spot) pays about **p per day**. The holding cost of a perp long is therefore the average
basis premium. It is an empirical quantity that cannot be known in advance.

**Data.** The public products endpoint exposes the current `funding_rate`, `funding_time` and
`funding_interval` (V, docs.cdp list-public-products). **No historical funding endpoint for CDE products
was found** (NF). The docs' `get_funding_rate_history` is for Deribit, not CDE. Not finding an endpoint
does not prove that no history exists (CDE may publish it elsewhere), so this is a gap, not a fact.
Until a source is found, a funding estimate needs prospective recording, which means a separately
approved collector.

## 5. Margin and liquidation

- The API exposes `intraday_margin_rate` and `overnight_margin_rate` (long/short) and `max_leverage` per
  product (V, field names only). Current values are NF.
- Leverage: "10x" (S, product table) vs "up to 50x" (S, other pages). This is a conflict.
- Intraday-to-overnight transition: 3:30–4:00 PM ET (S). The intraday window is either 8 AM–4 PM ET (V,
  developer docs) or "22 hours, 6 PM–5 PM ET" (S). This is a conflict.
- Liquidation is triggered at a margin ratio of 100% (S). The liquidation fee is NF.
- The spot→futures transfer is automatic and one-way to meet margin; futures→spot is a manual sweep (V,
  developer docs). Interest or rewards on the US futures balance: NF (the boosted USDC rewards found apply
  to Global/INTX).

**Model choice.** Any study uses **unlevered, fully collateralized** exposure: collateral equals 100% of
notional. That is the like-for-like comparison with spot, and it removes leverage as an uncontrolled
variable. Under full collateral, a margin-ratio liquidation still depends on CFM's exact ratio definition
(NF), so liquidation risk is stated as unknown, not zero. Idle collateral is assumed to earn 0, which is
the same assumption as spot cash in 58.98.

## 6. Worked comparison (one round trip, illustrative)

Prices are the last hourly closes in the local `backend/data/history` (bar start 2026-11-22 19:00 UTC,
`start` 1795374000): BTC $60,635.72, ETH $1,713.07.

| Instrument | Notional | Spot taker (0.90%/side) | Futures F-low | Futures F-high |
|---|---|---|---|---|
| 1 BIP (0.01 BTC) | $606.36 | $10.91 (1.80%) | 2 × $0.15 = $0.30 (**0.049%**; minimum binds) | 2 × $0.3032 = $0.61 (0.10%) |
| 1 ETP (0.1 ETH) | $171.31 | $3.08 (1.80%) | 2 × $0.15 = $0.30 (**0.175%**; minimum binds) | 2 × $0.20 = $0.40 (0.233%) |

**Reading.** If the S-graded fees are confirmed, trading costs for BTC exposure fall by roughly 18–36x
compared with the spot Intro tier, and for ETH by roughly 8–10x. The fixed minimum dominates small
contracts, so ETP is much less favourable than BIP.

Funding is excluded from the table because it is unknown. As an **illustration only**: Coinbase's own
explainer example uses +0.010%/hour (S; an example, not a measured rate). That is 0.24%/day, which would
cost a long more than the BIP round trip in under 5 hours of holding. Funding, not commission, could
therefore be the dominant cost for anything held longer than intraday.

Spread and slippage are excluded for both venues (NF for futures; not measured here).

## 7. Open items, before this model can support a screen

| ID | Item | Who can close it |
|---|---|---|
| O1 | Confirm the current retail fee rate/minimum, maker/taker split and tier for a new account (help.coinbase.com is blocked to automated fetch) | operator (researching the fees as of 2026-11-28), in a browser; or a read-only public API pull if the operator approves it |
| O2 | Current BIP/ETP margin rates and leverage (public `products` endpoint) | as O1 |
| O3 | How CFM classifies an API-driven account, and the CFM all-in fee that applies to it (the published nano exchange fee is $0.10/side for both Pro and Non-Pro) | operator / Coinbase support |
| O4 | Funding history: none published. Measuring it needs a prospective recorder of `funding_rate`, which is a new data collector | operator approval; implementation via TDD + review |
| O5 | Current BIP/ETP terms: expiry-removal filing, current funding methodology (ETP's included), liquidation fee, collateral interest | further source search |
| O6 | Futures spread/slippage: needs recorded futures L2 (whether the market recorder covers BIP/ETP is unverified) | operator approval for any new subscription |

## 8. Constraints on any later futures screen

- It follows CHANGELOG 58.102: one independently motivated exact rule, preregistered, scored only on data
  arriving after its freeze, with a fixed terminal date. A cost reduction is not a reason to re-test the
  closed SMA100 or vol-target rules; those were rejected against buy-and-hold, not on fees alone.
- **No decision-bearing screen before O1 and O3 close.** A screen may only pass or select using fees
  verified as applying to this account and its order classification. F-low and F-high are illustrative
  and are not bounds: an older, higher advertised fee is not a verified upper bound. Until then they serve
  only as non-decision sensitivity.
- Funding is charged from recorded or published rates only. No assumed funding rate may make a result pass.
  Execution costs (spread/slippage, O6) and actual account terms are separate gates that correct commission
  arithmetic does not satisfy.
- It meets `docs/specs/2026-09-26-per-fold-policy-evidence.md` (PR #68) where applicable: a funded ledger,
  the same-cost buy-and-hold baseline, and drawdown from equity marked to market.
- Results are research evidence only. `deployment_eligible` stays false.

## 9. Sources

- CDE submission #2025-32, BIP listing: https://www.cftc.gov/sites/default/files/filings/ptc/25/06/ptc06262524818.pdf
- CDE fee schedule #2026-46: https://www.cftc.gov/filings/orgrules/rules08032613651.pdf
- CDE submission #2026-67: https://www.cftc.gov/filings/orgrules/rules10192634774.pdf
- CFTC Letter 26-19: https://www.cftc.gov/csl/26-19/download
- Advanced Trade futures guide: https://docs.cdp.coinbase.com/coinbase-app/advanced-trade-apis/guides/futures
- List public products (API reference): https://docs.cdp.coinbase.com/api-reference/advanced-trade-api/rest-api/public/list-public-products
- Public product candles: https://docs.cdp.coinbase.com/api-reference/advanced-trade-api/rest-api/public/get-public-product-candles
- S-graded, not read: https://www.coinbase.com/blog/perpetual-futures-have-arrived-in-the-us ;
  https://www-marketing.coinbase.com/learn/futures/us-perpetual-style-futures-101 ;
  help.coinbase.com derivatives pages (fees, leverage/margin, risk management and liquidations)
