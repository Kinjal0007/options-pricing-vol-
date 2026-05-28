# Options Pricing and Volatility Research

Python implementation of options pricing, implied volatility solving, vol surface construction, and short-volatility strategy backtesting — built alongside Sheldon Natenberg's *Option Volatility and Pricing* (2nd ed.).

The project is organized in four layers. The first layer is a dual pricing engine: a closed-form Black-Scholes pricer with five Greeks and a Cox-Ross-Rubinstein binomial tree supporting European and American exercise. The second layer is an implied volatility solver that inverts market prices to recover the market's implied vol, with arbitrage-bound pre-validation and a Brent's method root-finder. The third layer is a vol surface and skew analysis suite that constructs a full IV surface from live SPY options data, measures the realized vs implied vol gap, and visualizes how different skew models (sticky strike vs sticky delta) predict different P&L outcomes for the same spot move. The fourth layer is a strategy backtester that runs a weekly short-straddle program through five iterations — from a bare naked position through tail hedging, delta hedging, and finally realistic transaction frictions.

This is a learning project. The goal was to understand options mechanics from first principles rather than to implement a production trading system. All backtests use historical SPY data and VIX as an implied vol proxy; no real capital was deployed.

---

## Project structure

```
sheldon-natenberg/
├── Black-Scholes.py              — BS pricer + delta, gamma, theta, vega, rho (closed-form)
├── binomial.py                   — CRR binomial tree: European and American calls/puts
├── implied_vol.py                — IV solver via Brent's method with arbitrage-bound guards
├── vol_analysis.py               — Realized vs implied vol comparison on 2 years of SPY/VIX
├── vol_surface.py                — IV surface construction across strikes and expiries
├── sticky_skew_visualization.py  — Sticky strike vs sticky delta skew evolution demo
├── plot_greeks.py                — Greek profiles (price, delta, gamma, theta, vega) vs spot and expiry
├── vol_strategy.py               — Short ATM straddle backtest, V1 through V5
└── plots/                        — Generated output charts
```

---

## The four layers

### 3.1 Pricing engine

`Black-Scholes.py` implements the closed-form BS formula for European calls and puts, plus the five standard Greeks (delta, gamma, theta, vega, rho). `binomial.py` implements the Cox-Ross-Rubinstein tree for all four combinations of European/American × call/put. The backward induction is vectorized over the full node array at each step; American nodes apply an additional max(intrinsic, continuation) check.

Verification: the binomial tree converges to Black-Scholes at the predicted O(1/N) rate, confirmed visually on a log-log plot across N ∈ {5, 10, 25, 50, 100, 250, 500, 1000, 2000}. At N=2000 the absolute error for the ATM test case (S=K=100, T=1, r=5%, σ=20%) is under 0.001. Put-call parity holds to within 1e-6 across the BS pricer.

`plot_greeks.py` generates six plots showing how each Greek evolves across spot prices (S ∈ [50, 150]) and four time horizons (3 days, 1 month, 6 months, 1 year), saving them to `plots/01_call_price.png` through `plots/06_vega.png`. This makes the time-decay and convexity effects visible directly from the closed-form formulas without requiring a position.

The most useful thing building this clarified: for non-dividend-paying stocks, the early-exercise premium on American calls is exactly zero — the binomial tree confirms `|am_call − eu_call| < 1e-3` at all tested parameters. For American puts, the early-exercise premium grows monotonically as the put moves deeper in-the-money: at S=70 (30 points ITM, K=100) it is $4.44; at S=130 it is $0.03. The intuition from Natenberg — that the cost of waiting (foregone intrinsic compounding) dominates for deep ITM puts — is directly visible in the output table.

### 3.2 Implied volatility solver

`implied_vol.py` inverts a market option price to recover the implied volatility using `scipy.optimize.brentq` with `xtol=1e-6`. Before invoking the root-finder, the solver validates that the input price lies within no-arbitrage bounds: for calls, [max(S − K·e^{−rT}, 0), S]; for puts, [max(K·e^{−rT} − S, 0), K·e^{−rT}]. Prices that violate the lower bound by more than 1e-6 return `None` rather than a spurious root.

Verification: round-trip accuracy — `BS(σ) → price → implied_vol(price)` — recovers σ within 1e-6 across five test cases spanning OTM, ATM, and ITM. The solver correctly returns `None` on three constructed arbitrage-violating prices.

One non-obvious observation: vega collapses near expiration and for deep-OTM options. In those regions, small errors in the input price (bid-ask midpoint noise, rounding) produce large swings in the recovered IV. The inputs are not reliable enough to make the output meaningful. This shows up clearly in the CHECK D test, where near-expiry IVs for an OTM put jump discontinuously across small price increments.

### 3.3 Vol surface and skew analysis

`vol_surface.py` constructs a full IV surface from live SPY options data using yfinance. It applies the OTM-only convention: puts are used for strikes below spot, calls above, and near-ATM strikes (within 0.1% of spot) average the put and call IV. Data quality filters: bid and ask must be positive; the bid-ask spread ratio `(ask − bid) / mid` must be ≤ 0.30; IV must fall in [5%, 200%]; moneyness must be in [0.80, 1.20] (widened to [0.70, 1.30] if fewer than 20 valid points exist); each expiry must contribute at least 5 valid strikes or it is dropped.

`vol_analysis.py` computes rolling 30-day realized volatility from SPY log-returns (annualized via √252) and compares it to VIX as the implied vol proxy. Over the May 2024–May 2026 SPY dataset (501 trading days), VIX exceeds realized vol 86.2% of trading days, with a mean spread of 3.79 vol points. This is the volatility risk premium that short-vol strategies attempt to harvest. Both figures are runtime-computed from downloaded data.

`sticky_skew_visualization.py` isolates the sticky-strike vs sticky-delta distinction using a synthetic SPY-like skew (chosen parameters: ATM IV = 18%, OTM-put slope 200%/unit moneyness, OTM-call slope 80%/unit). These parameters are illustrative — they were chosen to produce a typical equity-index skew shape, not measured from market data. After a simulated 2% spot drop ($746 → $730), sticky-strike holds IV fixed at each absolute strike — IV at $746 stays 18%, the curve is pinned to strikes. Sticky-delta shifts the ATM minimum to the new spot — IV at $746 rises to ~19.75% because that strike is now in OTM-put territory. The IV change is material (~1.75pp at the old ATM, ~4pp at $700), and which assumption a trader makes determines the sign of their hedging P&L on a move.

### 3.4 Strategy backtester

`vol_strategy.py` backtests a weekly short ATM straddle on SPY over 2 years (May 29, 2024 – May 28, 2026). Each Friday, an at-the-money straddle is sold at prices derived from VIX; the position is held to expiry the following Friday. The strategy is developed in five versions:

- **V1 (naked short straddle):** The baseline. No risk management — collect premium, hold to expiry. Sharpe 1.02, total P&L +$482.
- **V2 (stop-loss at 2× premium):** Takes V1 and exits when mark-to-market loss exceeds 2× premium collected. This version is strictly worse than V1 on both P&L (+$422) and Sharpe (0.96). Stops rarely trigger, and when they do, they lock in losses on fast moves that would have partially recovered. This is a real finding: naive stop-loss rules can reduce return without meaningfully reducing tail risk.
- **V3 (tail-hedged straddle):** Takes V1 (not V2) and adds a 10% OTM put each week as catastrophic-loss insurance. P&L drops slightly vs V1 (+$455) because the hedge has a cost — the put usually expires worthless. But Sharpe improves to 1.28 and worst-day risk drops from −$134 to −$68. This is the first version where risk-adjusted return genuinely improves.
- **V4 (delta-hedged straddle):** Takes V3 and adds daily delta rebalancing via SPY shares. This is the cleanest expression of "trading volatility, not direction" — the straddle sells implied vol, the delta hedge neutralizes directional exposure. Highest P&L (+$537) and Sharpe (2.03) of all idealized versions.
- **V5 (realistic frictions):** Takes V4 and adds regime-dependent option bid-ask spreads (1× at VIX < 20, 1.5× at VIX 20–30, 3× at VIX ≥ 30), 2bps slippage on every SPY hedge, and 4% annual financing on 20% margin. Total P&L: −$3,736. The Sharpe ratio drops to deeply negative territory — a magnitude not directly comparable to V1–V4's positive Sharpes, because the strategy now loses money on almost every trading window while incurring non-trivial daily financing cost, compressing the return distribution into negative-mean / low-variance territory. The headline is the total P&L: margin financing alone exceeds gross premium collected over the backtest period.

V5 is the most instructive result. The vol risk premium is real and measurable, but harvesting it requires the infrastructure to make the edge larger than the friction: portfolio margin (not Reg-T), interest credit on posted collateral, and scale across uncorrelated underlyings to diversify idiosyncratic jump risk. A retail trader running this strategy at standard brokerage terms would not capture the premium.

---

## Key results

| Strategy | Total P&L | Sharpe | Max DD | Worst Day | Notes |
|---|---|---|---|---|---|
| V1 — naked | +$482 | 1.02 | −$221 | −$134 | Baseline |
| V2 — stop-loss | +$422 | 0.96 | −$221 | −$134 | Stops rarely fire |
| V3 — tail-hedged | +$455 | 1.28 | −$153 | −$68 | Insurance worked |
| V4 — delta-hedged | +$537 | 2.03 | −$181 | −$62 | Best risk-adjusted |
| V5 — + frictions | −$3,736 | −13.58 | −$3,734 | −$73 | Real-world outcome |

Backtest on SPY, May 29, 2024 – May 28, 2026 (501 trading days). Risk-free rate 5%. VIX used as 30-day ATM IV proxy. All figures are runtime-computed from downloaded market data.

---

## Validation and verification

- Put-call parity holds across the BS pricer to within 1e-6
- Binomial tree converges to Black-Scholes at O(1/N) rate, verified on a log-log plot (`plots/binomial_convergence.png`)
- American call equals European call for non-dividend-paying stock within 1e-3 at all tested parameters
- Single-step binomial (N=1) matches hand computation: expected ~12.15, code returns 12.1623 for S=K=100, T=1, r=5%, σ=20%
- IV round-trip: `BS(σ) → price → implied_vol(price)` recovers σ within 1e-6 across five test cases
- Vol surface applies OTM-only convention with bid-ask spread quality filter (MAX_SPREAD_RATIO = 0.30)

---

## What I have not done

- No real options data history — VIX is used as IV proxy throughout; actual option prices are only used in vol surface construction
- No transaction cost calibration to actual market data — friction parameters in V5 are modeled estimates
- No skew dynamics in the strategy — V4 assumes flat vol; the actual vol surface is not used in hedge sizing
- No alternative binomial trees — only CRR; Leisen-Reimer would give faster convergence at the same N
- No exotic options — only vanilla European and American calls/puts
- No dividend modeling in the binomial tree
- No statistical significance testing on backtest results — two years of weekly trades is a small sample
- No portfolio-level Greeks aggregation across multiple underlyings
- No paper trading — the strategy was never run forward in any form

---

## Stack

Python 3.x, NumPy, SciPy, pandas, matplotlib, yfinance. No frameworks beyond these. 1,721 lines of Python across all files.

---

## References

Natenberg, Sheldon. *Option Volatility and Pricing: Advanced Trading Strategies and Techniques* (2nd ed., McGraw-Hill, 2015). Chapters 1–13 worked through carefully. Additional focused reading on chapters 16, 19, 23, and 24 (early exercise, binomial pricing, models and the real world, volatility skews). Chapters 14–15, 17–18, 20–22 not yet covered.
