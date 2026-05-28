#!/usr/bin/env bash
# run.sh — execute the full sheldon-natenberg options research suite
#
# Scripts 1–4 are network-free and complete in seconds.
# Scripts 5–7 download market data from yfinance:
#   vol_analysis  ~30 s   (2yr SPY + VIX daily)
#   vol_surface   ~60 s   (live SPY options chain)
#   vol_strategy  ~2-3 min (2yr SPY + VIX, runs V1-V5 backtest)
#
# All output charts are written to sheldon-natenberg/plots/.
# Backtest results are saved to sheldon-natenberg/results/backtest_summary.md.

set -e

echo "==> 1. Greeks visualization"
python sheldon-natenberg/plot_greeks.py

echo "==> 2. Binomial tree (convergence + American vs European tests)"
python sheldon-natenberg/binomial.py

echo "==> 3. Implied vol solver (round-trip and edge-case tests)"
python sheldon-natenberg/implied_vol.py

echo "==> 4. Sticky skew visualization"
python sheldon-natenberg/sticky_skew_visualization.py

echo "==> 5. Realized vs implied vol analysis (downloads 2yr SPY/VIX)"
python sheldon-natenberg/vol_analysis.py

echo "==> 6. Vol surface construction (downloads live SPY options chain)"
python sheldon-natenberg/vol_surface.py

echo "==> 7. Strategy backtest V1-V5 (downloads 2yr SPY/VIX)"
python sheldon-natenberg/vol_strategy.py

echo ""
echo "Done. Charts: sheldon-natenberg/plots/"
echo "      Results: sheldon-natenberg/results/backtest_summary.md"
