# A quant-research blueprint: ten tools, explicit failure tests

Research date: 2026-12-31. This is an original summary of the sources linked below, plus proposed experiment designs. Only the Monte Carlo/Expected Shortfall example is implemented here. No live returns, completed market holdout, actual fills, paper-trading performance or validated trading edge are presented.

The important separation is **estimation, prediction, risk and execution**. A variance forecast is not a direction forecast. An order-book relationship is not necessarily tradable after observation delay. An optimal schedule under an assumed impact curve does not establish that the curve applies to a particular venue.

## 1. Monte Carlo and Expected Shortfall — risk measurement

For positive losses L and confidence c, define

`ES_c = integral_c^1 VaR_u(L) du / (1-c)`.

At c=0.975, average the worst 2.5% probability mass. With finite empirical samples this can include a fractional boundary observation; simply averaging every value beyond a quantile is not equivalent when there are atoms/ties. For Gaussian losses with mean mu and standard deviation s, the baseline is `mu + s*phi(Phi^-1(c))/(1-c)`. USD losses produce USD ES; specify exposure, horizon and valuation model.

**Test:** exact small samples, ties, signs, fractional mass, translation/scaling, analytic-normal comparison and repeated-seed simulation uncertainty. **Fails first:** omitted jumps, correlations, liquidity or costs. More draws address Monte Carlo error, not a wrong distribution. ES97.5 alone is not compliance with a banking capital framework. [Acerbi–Tasche, definitions and quantile integral](https://arxiv.org/pdf/cond-mat/0104295); [BIS market-risk framework](https://www.bis.org/committees/bcbs/basel-framework/standard/mar?allChapters=true).

## 2. GARCH(1,1) — conditional volatility, not direction

`r_t = mu_t + epsilon_t`, `epsilon_t = sigma_t*z_t`,
`h_t = omega + alpha*epsilon_(t-1)^2 + beta*h_(t-1)`, with `h_t=sigma_t^2`.

Returns must use one convention and interval. Decimal-return variance differs from percentage-return variance by a factor of 10,000. Common nonnegative parameters are omega>0, alpha>=0, beta>=0. Under standardized finite-variance innovations, alpha+beta<1 gives finite unconditional variance `omega/(1-alpha-beta)`; do not confuse this sufficient second-moment condition with every possible stationarity criterion.

**Baseline:** rolling variance and EWMA, with the same mean/residual convention and observation clock. **Evaluation:** rolling one-step variance forecasts, QLIKE and residual diagnostics, not in-sample fit alone. **Fails first:** regime breaks, near-integrated persistence, asymmetric shocks and an assumed Gaussian tail. Test t innovations and leverage-sensitive alternatives as separately logged development choices. Position scaling needs its own funded/costed policy test. [Bollerslev, original paper reference](https://public.econ.duke.edu/~boller/Published_Papers/joe_86.pdf); [arch maintainer equations and distribution examples](https://arch.readthedocs.io/en/latest/univariate/univariate_volatility_modeling.html).

## 3. Hidden Markov models — probabilistic regime estimation

`alpha_t(j) = b_j(r_t)*sum_i alpha_(t-1)(i)*a_ij`, starting with `alpha_1(j)=pi_j*b_j(r_1)`.

These forward weights are joint likelihood contributions. Normalize to obtain filtered `P(state_t=j | data_1:t)`; use scaling/log calculations to avoid underflow. Transition rows sum to one and emission densities must match the input units. State numbers are arbitrary labels, not intrinsic bull/bear facts.

**Baseline:** one-state emission model and a simple observable volatility threshold. Freeze state count, emission family and rolling refit schedule using development data. Evaluate predictive log score, probability stability and a separately specified downstream decision. **Fails first:** unstable state interpretation and future leakage. Smoothing conditions on later observations; Viterbi whole-sequence labels also use future sequence information. Neither is a live filtered feature. Re-estimate using past data only; handle label permutation across refits. [Rabiner, forward variables and estimation](https://www.fceia.unr.edu.ar/prodivoz/Rabiner_1989.pdf).

## 4. Hawkes process — event clustering

For the stated exponential kernel,
`lambda(t)=mu + sum_(t_i<t) a*exp[-b*(t-t_i)]`.

With time in seconds, lambda, mu and a are per-second rates; b is inverse seconds. Kernel integral `a/b` is dimensionless. For this nonnegative linear univariate model, `a/b<1` supports a finite stationary mean `mu/(1-a/b)`. Other kernel normalizations use different parameter meanings.

**Baseline:** homogeneous and time-of-day-adjusted Poisson models. Verify event definitions, duplicate handling, timestamps and gaps; evaluate held-out likelihood and time-rescaled residuals. **Fails first:** missed/batched events or shared news bursts masquerading as endogenous excitation. Market trades, cancellations and quote updates are not interchangeable events. A buy/sell multivariate model needs its branching-matrix spectral-radius check, not only separate univariate inequalities. Clustering alone predicts activity, not profitable price direction. [Hawkes, model definition and exponential case](https://www.dcscience.net/Hawkes-Biometrika-1971.pdf).

## 5. Bayesian inference — uncertainty accounting

`p(theta | D) proportional to p(D | theta)*p(theta)`.

Specify the likelihood before reading a posterior as evidence. For example, Beta–Binomial updates describe a Bernoulli success probability only under that sampling model; serially correlated trades are not automatically independent Bernoulli trials. A credible interval is conditional on the prior and model, not a model-free confidence guarantee.

**Baseline:** a simple pooled/frequentist estimate and an explicit no-effect model. Use prior predictive simulation, sensitivity across justified priors, posterior predictive diagnostics and genuinely held-out predictive scores. **Fails first:** a misspecified likelihood or repeated reuse of selected data. A narrow posterior can be confidently wrong. For strategy decisions, model net payoff magnitude, costs and dependence; a posterior win probability alone does not determine expected profit. Computational convergence also does not validate the market model. [Stan authors/maintainers, prior and posterior predictive checks](https://mc-stan.org/docs/stan-users-guide/posterior-predictive-checks.html).

## 6. Kalman filter — causal state estimation

Given `x_t=F*x_(t-1)+w_t` and `y_t=H*x_t+v_t`, propagate
`P_t^- = F*P_(t-1)*F' + Q`,
`K_t = P_t^-*H'*(H*P_t^-*H'+R)^-1`,
`xhat_t=xhat_t^-+K_t*(y_t-H*xhat_t^-)`.

Q and R are covariance matrices with units appropriate to the state and observations; choosing them tunes responsiveness and uncertainty. Linear/Gaussian assumptions yield the familiar conditional-mean interpretation; broader optimal-linear claims require their own assumptions. Filtering and full-sample smoothing are different operations.

**Baseline:** last observation and an EMA. For a hedge ratio, define the observation regression, intercept, asset units and causal returns before assuming mean reversion. **Fails first:** Q/R tuned on evaluation, outliers, covariance numerical problems or state drift inconsistent with the transition model. Check innovation autocorrelation and interval coverage; a smoother-looking line is not an edge. [Welch–Bishop, state model and covariance/gain equations](https://www.cs.columbia.edu/~drexel/CandExam/Welch_kalman_intro.pdf).

## 7. Kyle — an impact/price-discovery model

`p=p0+lambda*(x+u)` is a simplified linear pricing relation in a particular informational equilibrium. If price is USD per asset and signed flow is asset units, lambda has units USD per asset squared. It is not dimensionless.

**Baseline:** a constant/local-depth impact proxy. Any empirical regression must define signed flow, price-change horizon and controls; report uncertainty and instability out of sample. **Fails first:** treating aggregate flow as an observable decomposition into informed and noise orders, or treating a contemporaneous coefficient as a causal own-order impact law. Public flow alone does not identify which participant was informed. Use the model to structure impact measurements and stress adverse selection, not to label traders or promise alpha. [Kyle, original equilibrium setup](https://personal.utdallas.edu/~nina.baranchuk/Fin7310/papers/Kyle1985.pdf).

## 8. Order flow imbalance — microstructure measurement

`Delta midpoint approximately beta*OFI + error` summarizes a relationship at a specified event/time scale. OFI accounts for changes at best bid and ask, including quote additions/removals and price-level changes; it is not simply buy volume minus sell volume. With unchanged best prices, the basic net contribution reduces to change in bid quantity minus change in ask quantity.

**Baseline:** trade imbalance and zero predicted price change. Construct books only from valid snapshots and uninterrupted sequence lineage. Use an observation window ending before the prediction/decision time, then target a strictly future price change. **Fails first:** reconnect gaps, inconsistent quantity units, event batching or confusing contemporaneous explanation with prediction. The original empirical study concerns equities; its coefficients are not supplied for crypto or another venue. Separate predictive accuracy from spread, fees, latency and fill feasibility. [Cont–Kukanov–Stoikov, paper and study scope](https://arxiv.org/abs/1011.6402).

## 9. Avellaneda–Stoikov — inventory-aware quoting

Under the basic arithmetic-price setup,
`reservation = S - q*gamma*sigma^2*(T-t)`.

Here sigma is **absolute price volatility** per square-root time, q inventory, and gamma risk aversion per currency unit under the stated utility convention. Substituting percentage volatility without conversion breaks units. A long inventory lowers the reservation reference; that reference alone is not a complete bid/ask strategy.

**Baseline:** fixed symmetric quotes with identical exposure/inventory limits. Explicitly model arrival/fill intensity versus quote distance, ticks, queue priority and inventory boundaries. **Fails first:** Poisson/independent-fill approximations, adverse selection or treating a price touch as an executed order. Compare net marked-to-market inventory PnL and implementation shortfall, not captured spread alone. Quote placement/cancellation needs a separately reviewed execution system. [Avellaneda–Stoikov, model and approximate quoting solution](https://math.nyu.edu/inmemoriam/avellaneda/HighFrequencyTrading.pdf).

## 10. Almgren–Chriss — execution scheduling

In a continuous linear-impact benchmark,
`x(t)=X*sinh[kappa*(T-t)]/sinh(kappa*T)`
is remaining inventory, not an alpha signal. Boundary conditions are x(0)=X and x(T)=0. In the zero-urgency limit kappa->0, the ratio tends to `(T-t)/T`: TWAP. Kappa has inverse-time units; its mapping to risk aversion, volatility and temporary impact depends on the continuous/discrete convention. Do not copy it between conventions unchanged.

**Baseline:** TWAP; VWAP or participation limits only if the required volume information is available causally. **Fails first:** wrong impact curve, thin/fragmented liquidity or an infeasible terminal liquidation. Stress temporary/permanent impact separately, participation caps, volatility jumps and delayed fills. Compare implementation shortfall and remaining inventory under matched schedules and constraints. It minimizes a stated cost/risk objective, not future price prediction. [Almgren–Chriss, December 2000 original paper](https://www.smallake.kr/wp-content/uploads/2016/03/optliq.pdf).

## A concrete first experiment

The implemented `backend/tools/quant_risk.py` is a standard-library-only, offline MC/ES laboratory. Its tests exercise fractional tail mass, ties, ES/VaR/sign relationships, finite-value guards, numerical overflow/underflow, local RNG reproducibility, Gaussian closed-form ES, t5 variance standardization and cost/fill units.

From the backend directory:

```python
from tools.quant_risk import (
    empirical_expected_shortfall, gaussian_expected_shortfall,
    scenario_losses, simulate_returns,
)

r = simulate_returns(50_000, seed=42, daily_sigma=0.02)
losses = scenario_losses(r, notional_usd=10_000)
print(empirical_expected_shortfall(losses))
print(gaussian_expected_shortfall(0, 200))
```

This is a one-day, fixed-exposure linear loss example. Costs are total basis points on filled notional, applied once per scenario. Funding, margin calls, compounded equity, path-dependent stops, queue selection and real fills are absent. A partial-fill scenario must be compared with a matched-exposure baseline; lower loss from taking less exposure is not improved execution. A volatility multiplier can be labelled a latency sensitivity proxy, but it has no calibrated milliseconds-to-price mapping.

For standardized t innovations, draw Z~N(0,1) and G~Gamma(df/2,2), then use `Z*sqrt((df-2)/G)`. Its diffusion variance is one for df>2. The prototype checks this formula/variance; it does **not** independently benchmark t-tail ES against a closed form. An additive jump changes the mixture mean/variance. If any simple return is at or below -100%, the entire scenario batch fails; no clipping or favorable resampling. Unbounded arithmetic distributions are deliberately limited toys, not bounded-asset price models.

## Reusable research checklist

1. **Charter:** choose one question and classify it as prediction, risk, measurement or execution. State the decision and a simple comparator before fitting.
2. **Data contract:** record UTC event, request, receipt and availability timestamps; venue/product, sequence/snapshot lineage, units, bar-close policy, missingness and immutable input identity. Account for revisions and survivorship. Preserve originals.
3. **Development:** train on earlier observations only; log model count, feature/threshold/cost alternatives and failed runs by policy family. Split by availability, not a timestamp that predates publication. Purge overlapping targets where needed.
4. **Freeze:** bind exact equations/code, schema, fitting/refit schedule, exposure and limits, costs, gates and terminal date before accessing the scored period. Select one future window and log access campaign-wide. A new filename does not buy another first look.
5. **Equation checks:** use small exact cases, dimensional analysis and independent analytic/limiting-case baselines before plotting performance.
6. **Stress:** predeclare heavy tails, jumps, dependence/regimes, cost tiers, delay, partial/zero fills, adverse selection, reconnects, parameter uncertainty and capital depletion. Report every failure and unassessable interval; do not repair missing data into profitable cash.
7. **Evaluate once:** retain untouched evaluation outputs, provenance and failed gates. Reproducibility reruns are distinguished from changed hypotheses. Synthetic independent RNG streams are numerical validation, not an unseen market holdout.
8. **Paper observation:** only after authorized collection/execution boundaries, log causal decisions, rejections, simulated fill assumptions, fees/funding, capital/inventory and per-run identities. Reconcile expected versus observed failures. A shadow proxy remains a proxy; promotion is a separate decision.

The first deliverable from this workflow is a falsifiable experiment and honest failure report. None of these ten tools supplies a validated profitable strategy by itself.

## Source-access limitations

The primary ES, HMM, Hawkes, Kyle, OFI, Avellaneda–Stoikov and Almgren–Chriss materials were inspected through accessible text/academic copies. The direct original GARCH and Kalman PDF URLs were inaccessible during this research: the GARCH equation was checked against maintainer documentation, and the Kalman model against the attributed Welch–Bishop tutorial. Bayesian predictive checking uses Stan's author/maintainer documentation. No full-text verification is claimed for an inaccessible original; references are summaries, not copied paper passages. Sources describe models, not the current profitability of this application.
