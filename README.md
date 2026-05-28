# Options Pricing and Volatility Research

Ground-up implementation of options pricing, implied volatility solving, vol surface construction, and short-volatility strategy backtesting in Python — built alongside a close reading of Sheldon Natenberg's *Option Volatility and Pricing* (2nd ed.).

The project covers four layers: a dual Black-Scholes / CRR binomial pricing engine with five Greeks; a Brent's method IV solver with arbitrage-bound pre-validation; a vol surface and skew analysis suite using live SPY options data; and a weekly short-straddle backtester developed through five iterations from naked exposure through delta hedging and realistic transaction frictions. All work is on historical and live market data — no real capital was deployed.

## Repository layout

```
sheldon-natenberg/   — main project (pricing, IV, vol surface, strategy)
tests/               — pytest suite for strategy logic
requirements.txt     — Python dependencies
run.sh               — entry point: runs all scripts in order
```

See [`sheldon-natenberg/README.md`](sheldon-natenberg/README.md) for full documentation, validation methodology, and results.

## Headline result — short straddle strategy on SPY

Five-version development of a weekly short ATM straddle on SPY, building from naked exposure through realistic transaction costs.

| Strategy | Total P&L | Sharpe | Max DD | Worst Day | Notes |
|---|---|---|---|---|---|
| V1 — naked | +$482 | 1.02 | −$221 | −$134 | Baseline |
| V2 — stop-loss | +$422 | 0.96 | −$221 | −$134 | Stops rarely fire |
| V3 — tail-hedged | +$455 | 1.28 | −$153 | −$68 | Insurance worked |
| V4 — delta-hedged | +$537 | 2.03 | −$181 | −$62 | Best risk-adjusted |
| V5 — + frictions | −$3,736 | −13.58 | −$3,734 | −$73 | Real-world outcome |

Backtest on SPY, May 29, 2024 – May 28, 2026. Risk-free rate 5%. VIX used as 30-day ATM IV proxy.

## Quick start

```bash
pip install -r requirements.txt

bash run.sh                                        # full suite (~3-4 min, downloads market data)
python sheldon-natenberg/plot_greeks.py            # Greeks visualization only (no network, <5s)
python sheldon-natenberg/binomial.py               # binomial tree tests only (no network, <10s)
pytest tests/ -v                                   # strategy unit tests
```

Backtest results are saved to `sheldon-natenberg/results/backtest_summary.md` after `vol_strategy.py` runs.

Note: `vol_surface.py` and `vol_analysis.py` require network access to fetch live data from Yahoo Finance via yfinance. Other scripts run offline.

## Reference

Natenberg, Sheldon. *Option Volatility and Pricing: Advanced Trading Strategies and Techniques* (2nd ed., McGraw-Hill, 2015).
