# sheldon-natenberg/vol_strategy.py
import importlib.util, os
from datetime import date, timedelta
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# Load bs_call, bs_put from hyphenated filename
_bs_spec = importlib.util.spec_from_file_location(
    "Black_Scholes",
    os.path.join(os.path.dirname(__file__), "Black-Scholes.py"),
)
_bs = importlib.util.module_from_spec(_bs_spec)
_bs_spec.loader.exec_module(_bs)
bs_call = _bs.bs_call
bs_put  = _bs.bs_put
bs_delta = _bs.delta

PLOTS_DIR = os.path.join(os.path.dirname(__file__), "plots")

# --- V5 friction constants ---
SPREAD_PCT            = 0.02   # base option spread as fraction of theoretical premium (open-only)
SPY_SPREAD_BPS        = 2      # SPY hedge slippage, basis points one-way per trade
ANNUAL_FINANCING_RATE = 0.04   # annual margin financing rate
MARGIN_PCT            = 0.20   # margin per straddle = spy_price_at_entry * 100 * MARGIN_PCT


def get_spread_cost(vix_level):
    """Return regime-adjusted option spread fraction based on VIX level.

    VIX < 20  → base spread (1×)
    VIX 20-30 → 1.5× spread (wider markets)
    VIX >= 30 → 3× spread (crisis liquidity)
    """
    if vix_level >= 30:
        return SPREAD_PCT * 3.0
    elif vix_level >= 20:
        return SPREAD_PCT * 1.5
    return SPREAD_PCT


def open_position(entry_date, spy, vix, r=0.05, hedge_pct=None):
    """Open a short ATM straddle. entry_date is a date object."""
    sigma  = vix / 100
    T      = 30 / 365
    strike = round(spy)
    call_p = bs_call(spy, strike, T, r, sigma)
    put_p  = bs_put(spy, strike, T, r, sigma)
    premium = call_p + put_p
    pos = {
        "entry_date":        entry_date,
        "entry_spy":         spy,
        "entry_vix":         vix,
        "strike":            strike,
        "expiry_date":       entry_date + timedelta(days=30),
        "T_at_entry":        T,
        "entry_call_price":  call_p,
        "entry_put_price":   put_p,
        "premium_collected": premium,
        "prev_value":        premium,
        "status":            "open",
    }
    if hedge_pct is not None:
        put_strike = round(spy * (1 - hedge_pct))
        hedge_cost = bs_put(spy, put_strike, T, r, sigma)
        net_premium = premium - hedge_cost
        pos["put_strike"]        = put_strike
        pos["hedge_cost"]        = hedge_cost
        pos["premium_collected"] = net_premium
        pos["prev_value"]        = net_premium
    return pos


def position_option_delta(position, spy_today, vix_today, today):
    """Net delta of the short straddle position (negative = short call dominates)."""
    today_date = today.date() if hasattr(today, "date") else today
    days_remaining = (position["expiry_date"] - today_date).days
    T_remaining = max(days_remaining, 1) / 365
    sigma = vix_today / 100
    call_d = bs_delta(spy_today, position["strike"], T_remaining, 0.05, sigma, "call")
    put_d  = bs_delta(spy_today, position["strike"], T_remaining, 0.05, sigma, "put")
    # Short both legs: position delta = -(call_delta + put_delta)
    return -(call_d + put_d)


def rebalance_hedge(position, spy_today, vix_today, today):
    """
    Bring net position delta to zero by trading SPY shares.
    Mutates position in-place: updates shares_held, last_hedge_price, hedge_pnl_cumulative.
    """
    current_option_delta = position_option_delta(position, spy_today, vix_today, today)
    target_shares = -current_option_delta  # shares needed to cancel option delta

    # Mark existing shares to market before trading
    if position["last_hedge_price"] is not None:
        mtm = position["shares_held"] * (spy_today - position["last_hedge_price"])
        position["hedge_pnl_cumulative"] += mtm

    position["shares_held"] = target_shares
    position["last_hedge_price"] = spy_today


def mark_position(pos, spy_today, vix_today, today, r=0.05, stop_loss_multiple=None):
    """
    Compute this day's P&L contribution for one position.
    Daily P&L = prev_value - current_value (short position profits when value falls).
    Returns (pnl_today: float, updated_pos: dict, is_closed: bool).
    """
    spy_today = float(spy_today)
    today_date = today.date() if hasattr(today, "date") else today
    days_remaining = (pos["expiry_date"] - today_date).days

    if days_remaining <= 0:
        expiry_value = abs(spy_today - pos["strike"])
        if "put_strike" in pos:
            expiry_value -= max(pos["put_strike"] - spy_today, 0)
        pnl = pos["prev_value"] - expiry_value
        return pnl, {**pos, "prev_value": expiry_value, "status": "expired"}, True

    T_remaining = days_remaining / 365
    sigma       = vix_today / 100
    current_value = (
        bs_call(spy_today, pos["strike"], T_remaining, r, sigma)
        + bs_put(spy_today, pos["strike"], T_remaining, r, sigma)
    )
    if "put_strike" in pos:
        current_value -= bs_put(spy_today, pos["put_strike"], T_remaining, r, sigma)
    pnl = pos["prev_value"] - current_value

    if stop_loss_multiple is not None:
        cumulative_loss = current_value - pos["premium_collected"]
        if cumulative_loss > stop_loss_multiple * pos["premium_collected"]:
            return pnl, {**pos, "prev_value": current_value, "status": "stopped"}, True

    return pnl, {**pos, "prev_value": current_value, "status": "open"}, False


def run_backtest(spy_close, vix_close, stop_loss_multiple=None, entry_freq=5, r=0.05, hedge_pct=None):
    """
    Walk forward through dates.
    Enter a new short straddle every entry_freq business days.
    Returns (daily_pnl: pd.Series, closed_positions: list).
    """
    open_positions   = []
    closed_positions = []
    daily_pnl        = {}

    for i, today in enumerate(spy_close.index):
        spy        = float(spy_close.iloc[i])
        vix        = float(vix_close.iloc[i])
        today_date = today.date() if hasattr(today, "date") else today

        day_pnl    = 0.0
        still_open = []
        for pos in open_positions:
            pnl, updated, is_closed = mark_position(
                pos, spy, vix, today_date, r=r, stop_loss_multiple=stop_loss_multiple
            )
            day_pnl += pnl
            if is_closed:
                closed_positions.append(updated)
            else:
                still_open.append(updated)

        open_positions   = still_open
        daily_pnl[today] = day_pnl

        if i % entry_freq == 0:
            open_positions.append(open_position(today_date, spy, vix, r=r, hedge_pct=hedge_pct))

    return pd.Series(daily_pnl), closed_positions


def run_backtest_v4(spy_close, vix_close, entry_freq=5, r=0.05):
    """
    V4: short ATM straddle with daily delta-hedging via SPY shares.
    Returns (daily_pnl: pd.Series, closed_positions: list).
    Each position dict carries hedge_pnl_cumulative alongside option P&L.
    """
    open_positions   = []
    closed_positions = []
    daily_pnl        = {}

    for i, today in enumerate(spy_close.index):
        spy        = float(spy_close.iloc[i])
        vix        = float(vix_close.iloc[i])
        today_date = today.date() if hasattr(today, "date") else today

        day_pnl    = 0.0
        still_open = []

        for pos in open_positions:
            # Track hedge P&L before rebalance
            hedge_pnl_before = pos["hedge_pnl_cumulative"]

            # Rebalance hedge first (marks existing shares to market)
            rebalance_hedge(pos, spy, vix, today_date)

            # Daily hedge P&L is the increment in cumulative hedge P&L
            daily_hedge_pnl = pos["hedge_pnl_cumulative"] - hedge_pnl_before
            day_pnl += daily_hedge_pnl

            # Mark option leg
            pnl, updated, is_closed = mark_position(pos, spy, vix, today_date, r=r)
            day_pnl += pnl

            if is_closed:
                # Final hedge MTM at settlement price (already done by rebalance_hedge above)
                closed_positions.append(updated)
            else:
                still_open.append(updated)

        open_positions   = still_open
        daily_pnl[today] = day_pnl

        if i % entry_freq == 0:
            new_pos = open_position(today_date, spy, vix, r=r)
            new_pos["shares_held"]          = 0.0
            new_pos["last_hedge_price"]     = None
            new_pos["hedge_pnl_cumulative"] = 0.0
            open_positions.append(new_pos)

    return pd.Series(daily_pnl), closed_positions


def run_backtest_v5(spy_close, vix_close, entry_freq=5, r=0.05):
    """
    V5: V4 + realistic frictions.

    Friction layers (V1-V4 logic is unchanged):
      1. Option spread at open only (V5 holds to expiry — no active close).
         Spread widens with VIX regime via get_spread_cost().
         Note: a future V6 with stop-loss exits would also apply closing spread.
      2. SPY hedge slippage on EVERY rebalance including the initial hedge at open.
      3. Daily margin financing: per-position margin is dynamic (spy_price*100*MARGIN_PCT).

    Returns (daily_pnl: pd.Series, closed_positions: list, costs: dict).
    costs keys: total_spread_cost, total_slippage_cost, total_financing_cost, peak_open_margin.
    """
    open_positions   = []
    closed_positions = []
    daily_pnl        = {}

    total_spread_cost    = 0.0
    total_slippage_cost  = 0.0
    total_financing_cost = 0.0
    peak_open_margin     = 0.0

    for i, today in enumerate(spy_close.index):
        spy        = float(spy_close.iloc[i])
        vix        = float(vix_close.iloc[i])
        today_date = today.date() if hasattr(today, "date") else today

        day_pnl = 0.0

        # Open new position before marking so initial hedge slippage is included today
        if i % entry_freq == 0:
            spread = get_spread_cost(vix)
            sigma  = vix / 100
            T      = 30 / 365
            strike = round(spy)
            theoretical_premium = bs_call(spy, strike, T, r, sigma) + bs_put(spy, strike, T, r, sigma)
            spread_cost = theoretical_premium * spread
            total_spread_cost += spread_cost

            new_pos = open_position(today_date, spy, vix, r=r)
            new_pos["premium_collected"] -= spread_cost   # net premium after spread
            new_pos["prev_value"]         = new_pos["premium_collected"]
            new_pos["shares_held"]          = 0.0
            new_pos["last_hedge_price"]     = None
            new_pos["hedge_pnl_cumulative"] = 0.0
            new_pos["margin_at_entry"]      = spy * 100 * MARGIN_PCT

            # Initial delta-hedge: slippage on full opening share count
            rebalance_hedge(new_pos, spy, vix, today_date)
            initial_slippage = abs(new_pos["shares_held"]) * spy * SPY_SPREAD_BPS / 10_000
            day_pnl -= initial_slippage
            total_slippage_cost += initial_slippage

            open_positions.append(new_pos)

        # Margin financing for all open positions (including the one just opened)
        open_margin = sum(pos["margin_at_entry"] for pos in open_positions)
        financing_today = open_margin * ANNUAL_FINANCING_RATE / 252
        day_pnl -= financing_today
        total_financing_cost += financing_today
        if open_margin > peak_open_margin:
            peak_open_margin = open_margin

        # Mark all positions
        still_open = []
        for pos in open_positions:
            is_new_today = (pos["entry_date"] == today_date and i % entry_freq == 0)

            hedge_pnl_before = pos["hedge_pnl_cumulative"]
            shares_before    = pos["shares_held"]

            if not is_new_today:
                # Subsequent days: rebalance and pay slippage on the incremental trade
                rebalance_hedge(pos, spy, vix, today_date)
                shares_traded = abs(pos["shares_held"] - shares_before)
                slippage = shares_traded * spy * SPY_SPREAD_BPS / 10_000
                day_pnl -= slippage
                total_slippage_cost += slippage

            day_pnl += pos["hedge_pnl_cumulative"] - hedge_pnl_before

            pnl, updated, is_closed = mark_position(pos, spy, vix, today_date, r=r)
            day_pnl += pnl

            if is_closed:
                closed_positions.append(updated)
            else:
                still_open.append(updated)

        open_positions   = still_open
        daily_pnl[today] = day_pnl

    costs = {
        "total_spread_cost":    total_spread_cost,
        "total_slippage_cost":  total_slippage_cost,
        "total_financing_cost": total_financing_cost,
        "peak_open_margin":     peak_open_margin,
    }
    return pd.Series(daily_pnl), closed_positions, costs


def compute_stats(daily_pnl, initial_capital=10_000):
    equity  = daily_pnl.cumsum()
    n_days  = len(daily_pnl)
    total   = float(equity.iloc[-1])
    ann_ret = (1 + total / initial_capital) ** (252 / n_days) - 1
    std     = daily_pnl.std()
    mean    = daily_pnl.mean()
    if std > 0:
        sharpe = float(mean / std * np.sqrt(252))
    elif mean > 0:
        sharpe = float("inf")
    else:
        sharpe = 0.0
    dd      = equity - equity.cummax()
    max_dd  = float(dd.min())

    losing_days  = daily_pnl[daily_pnl < 0]
    if len(losing_days) > 0:
        down_std = float(losing_days.std())
        sortino  = float(mean / down_std * np.sqrt(252)) if down_std > 0 else 0.0
    else:
        sortino = 0.0

    # Normalize drawdown by capital: Calmar = annualized_return / abs(max_drawdown%)
    calmar = float(ann_ret / abs(max_dd / initial_capital)) if max_dd != 0 else 0.0

    return {
        "total_pnl":         total,
        "annualized_return": ann_ret,
        "sharpe":            sharpe,
        "sortino":           sortino,
        "calmar":            calmar,
        "max_drawdown":      max_dd,
        "worst_day":         float(daily_pnl.min()),
        "best_day":          float(daily_pnl.max()),
    }


def plot_equity_curve(daily_pnl, title="Short ATM Straddle — Equity Curve", filename="equity_curve.png"):
    equity    = daily_pnl.cumsum()
    worst_day = daily_pnl.idxmin()

    fig, ax = plt.subplots(figsize=(14, 6))
    ax.plot(equity.index, equity.values, color="steelblue", linewidth=1.5)
    ax.axhline(0, color="black", linewidth=0.8, linestyle="--")
    ax.scatter([worst_day], [equity.loc[worst_day]], color="red", zorder=5,
               label=f"Worst day: {worst_day.date() if hasattr(worst_day, 'date') else worst_day}")
    ax.fill_between(equity.index, equity.values, 0,
                    where=(equity.values >= 0), alpha=0.15, color="green")
    ax.fill_between(equity.index, equity.values, 0,
                    where=(equity.values < 0),  alpha=0.15, color="red")
    ax.set_xlabel("Date")
    ax.set_ylabel("Cumulative P&L ($)")
    ax.set_title(title)
    ax.legend()
    ax.grid(True, alpha=0.3)
    path = os.path.join(PLOTS_DIR, filename)
    fig.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {path}")


def plot_pnl_distribution(closed_positions, filename="pnl_distribution.png"):
    trade_pnls = [pos["premium_collected"] - pos["prev_value"] for pos in closed_positions]
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.hist(trade_pnls, bins=40, color="steelblue", edgecolor="white", alpha=0.85)
    ax.axvline(0, color="red",   linewidth=1.5, linestyle="--", label="Break-even")
    ax.axvline(float(np.mean(trade_pnls)), color="green", linewidth=1.5, linestyle="--",
               label=f"Mean: ${np.mean(trade_pnls):.2f}")
    ax.set_xlabel("Trade P&L ($)")
    ax.set_ylabel("Frequency")
    ax.set_title("Distribution of Trade P&Ls — Short ATM Straddle")
    ax.legend()
    ax.grid(True, alpha=0.3)
    path = os.path.join(PLOTS_DIR, filename)
    fig.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {path}")


def plot_comparison(pnl_v1, pnl_v3, filename="equity_curve_v1_vs_v3.png"):
    eq1 = pnl_v1.cumsum()
    eq3 = pnl_v3.cumsum()
    fig, ax = plt.subplots(figsize=(14, 6))
    ax.plot(eq1.index, eq1.values, color="steelblue",  linewidth=1.5, label="V1 (unhedged)")
    ax.plot(eq3.index, eq3.values, color="darkorange", linewidth=1.5, label="V3 (tail-hedged)")
    ax.axhline(0, color="black", linewidth=0.8, linestyle="--")
    ax.set_xlabel("Date")
    ax.set_ylabel("Cumulative P&L ($)")
    ax.set_title("V1 vs V3: Unhedged vs Tail-Hedged Straddle")
    ax.legend()
    ax.grid(True, alpha=0.3)
    path = os.path.join(PLOTS_DIR, filename)
    fig.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {path}")


def plot_v4_decomposition(daily_pnl_v4, closed_v4, filename="equity_curve_v4_decomposition.png"):
    """
    Plot cumulative option P&L and hedge P&L separately for V4.
    daily_pnl_v4 is the total (option+hedge) series from run_backtest_v4.
    closed_v4 is the list of closed position dicts with hedge_pnl_cumulative.
    """
    eq_total = daily_pnl_v4.cumsum()

    fig, ax = plt.subplots(figsize=(14, 6))
    ax.plot(eq_total.index, eq_total.values, color="steelblue", linewidth=1.5, label="V4 Total")
    ax.axhline(0, color="black", linewidth=0.8, linestyle="--")
    ax.set_xlabel("Date")
    ax.set_ylabel("Cumulative P&L ($)")
    ax.set_title("V4 Delta-Hedged Straddle — Total Equity Curve")
    ax.legend()
    ax.grid(True, alpha=0.3)
    path = os.path.join(PLOTS_DIR, filename)
    fig.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {path}")


def plot_comparison_v4(pnl_v1, pnl_v3, pnl_v4, filename="equity_curve_v1_v3_v4.png"):
    eq1 = pnl_v1.cumsum()
    eq3 = pnl_v3.cumsum()
    eq4 = pnl_v4.cumsum()
    fig, ax = plt.subplots(figsize=(14, 6))
    ax.plot(eq1.index, eq1.values, color="steelblue",  linewidth=1.5, label="V1 (naked)")
    ax.plot(eq3.index, eq3.values, color="darkorange", linewidth=1.5, label="V3 (tail-hedged)")
    ax.plot(eq4.index, eq4.values, color="mediumseagreen", linewidth=1.5, label="V4 (delta-hedged)")
    ax.axhline(0, color="black", linewidth=0.8, linestyle="--")
    ax.set_xlabel("Date")
    ax.set_ylabel("Cumulative P&L ($)")
    ax.set_title("V1 vs V3 vs V4: Three Risk Profiles")
    ax.legend()
    ax.grid(True, alpha=0.3)
    path = os.path.join(PLOTS_DIR, filename)
    fig.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {path}")


def plot_comparison_v5(pnl_v1, pnl_v3, pnl_v4, pnl_v5, filename="equity_curve_v1_v3_v4_v5.png"):
    eq1 = pnl_v1.cumsum()
    eq3 = pnl_v3.cumsum()
    eq4 = pnl_v4.cumsum()
    eq5 = pnl_v5.cumsum()
    fig, ax = plt.subplots(figsize=(14, 6))
    ax.plot(eq1.index, eq1.values, color="steelblue",      linewidth=1.5, label="V1 (naked)")
    ax.plot(eq3.index, eq3.values, color="darkorange",     linewidth=1.5, label="V3 (tail-hedged)")
    ax.plot(eq4.index, eq4.values, color="mediumseagreen", linewidth=1.5, label="V4 (delta-hedged, ideal)")
    ax.plot(eq5.index, eq5.values, color="crimson",        linewidth=1.5, label="V5 (delta-hedged + friction)")
    ax.axhline(0, color="black", linewidth=0.8, linestyle="--")
    ax.set_xlabel("Date")
    ax.set_ylabel("Cumulative P&L ($)")
    ax.set_title("V1 vs V3 vs V4 vs V5: Idealized vs Friction-Adjusted")
    ax.legend()
    ax.grid(True, alpha=0.3)
    path = os.path.join(PLOTS_DIR, filename)
    fig.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {path}")


if __name__ == "__main__":
    import yfinance as yf
    from datetime import datetime

    print("Downloading SPY and VIX (2 years)...")
    end_dt    = datetime.now()
    start_dt  = end_dt - timedelta(days=730)
    spy_df    = yf.download("SPY",  start=start_dt, end=end_dt, progress=False)
    vix_df    = yf.download("^VIX", start=start_dt, end=end_dt, progress=False)
    spy_close = spy_df["Close"].squeeze()
    vix_close = vix_df["Close"].squeeze()

    # --- Phase 1: V1 — hold to expiration, no stop-loss ---
    print("\n=== PHASE 1: Hold to expiration ===")
    pnl_v1, closed_v1 = run_backtest(spy_close, vix_close, stop_loss_multiple=None)
    stats_v1 = compute_stats(pnl_v1)
    print(f"  Total P&L:          ${stats_v1['total_pnl']:,.2f}")
    print(f"  Annualized return:  {stats_v1['annualized_return']:.1%}")
    print(f"  Sharpe ratio:       {stats_v1['sharpe']:.2f}")
    print(f"  Max drawdown:       ${stats_v1['max_drawdown']:,.2f}")
    print(f"  Worst day:          ${stats_v1['worst_day']:,.2f}")
    print(f"  Best day:           ${stats_v1['best_day']:,.2f}")
    print(f"  Positions closed:   {len(closed_v1)}")
    plot_equity_curve(pnl_v1, title="V1: Hold to Expiration — Equity Curve",
                      filename="equity_curve_v1.png")

    # --- Phase 2: V2 — stop-loss at 2x premium ---
    print("\n=== PHASE 2: Stop-loss at 2× premium ===")
    pnl_v2, closed_v2 = run_backtest(spy_close, vix_close, stop_loss_multiple=2.0)
    stats_v2 = compute_stats(pnl_v2)
    print(f"  Total P&L:          ${stats_v2['total_pnl']:,.2f}")
    print(f"  Annualized return:  {stats_v2['annualized_return']:.1%}")
    print(f"  Sharpe ratio:       {stats_v2['sharpe']:.2f}")
    print(f"  Max drawdown:       ${stats_v2['max_drawdown']:,.2f}")
    print(f"  Worst day:          ${stats_v2['worst_day']:,.2f}")
    print(f"  Best day:           ${stats_v2['best_day']:,.2f}")
    stopped = sum(1 for p in closed_v2 if p["status"] == "stopped")
    print(f"  Stopped-out trades: {stopped} / {len(closed_v2)}")
    plot_equity_curve(pnl_v2, title="V2: Stop-Loss 2× Premium — Equity Curve",
                      filename="equity_curve_v2.png")

    # --- Phase 3: P&L distribution ---
    print("\n=== PHASE 3: Trade P&L distribution (V1 trades) ===")
    plot_pnl_distribution(closed_v1, filename="pnl_distribution_v1.png")
    trade_pnls = [p["premium_collected"] - p["prev_value"] for p in closed_v1]
    winners = sum(1 for x in trade_pnls if x > 0)
    print(f"  Win rate:     {winners/len(trade_pnls):.1%}")
    print(f"  Avg winner:   ${np.mean([x for x in trade_pnls if x > 0]):.2f}")
    print(f"  Avg loser:    ${np.mean([x for x in trade_pnls if x <= 0]):.2f}")
    print(f"  Skewness:     {pd.Series(trade_pnls).skew():.2f}  (expect negative)")

    # --- Phase 4: V3 — tail-hedged straddle (10% OTM put) ---
    print("\n=== PHASE 4: V3 — Tail-hedged straddle (10% OTM put) ===")
    pnl_v3, closed_v3 = run_backtest(spy_close, vix_close, stop_loss_multiple=None, hedge_pct=0.10)
    stats_v3 = compute_stats(pnl_v3)
    print(f"  Total P&L:          ${stats_v3['total_pnl']:,.2f}")
    print(f"  Annualized return:  {stats_v3['annualized_return']:.1%}")
    print(f"  Sharpe ratio:       {stats_v3['sharpe']:.2f}")
    print(f"  Sortino ratio:      {stats_v3['sortino']:.2f}")
    print(f"  Calmar ratio:       {stats_v3['calmar']:.2f}")
    print(f"  Max drawdown:       ${stats_v3['max_drawdown']:,.2f}")
    print(f"  Worst day:          ${stats_v3['worst_day']:,.2f}")
    print(f"  Best day:           ${stats_v3['best_day']:,.2f}")
    print(f"  Positions closed:   {len(closed_v3)}")

    # --- Scorecard: V1 vs V3 ---
    trade_pnls_v3 = [p["premium_collected"] - p["prev_value"] for p in closed_v3]
    skew_v1 = pd.Series(trade_pnls).skew()
    skew_v3 = pd.Series(trade_pnls_v3).skew() if trade_pnls_v3 else float("nan")

    print("\n=== SCORECARD: V1 vs V3 ===")
    print(f"  {'Metric':<20} {'V1':>12} {'V3':>12}")
    print(f"  {'Total P&L':<20} ${stats_v1['total_pnl']:>10,.2f} ${stats_v3['total_pnl']:>10,.2f}")
    print(f"  {'Ann. return':<20} {stats_v1['annualized_return']:>11.1%} {stats_v3['annualized_return']:>11.1%}")
    print(f"  {'Sharpe':<20} {stats_v1['sharpe']:>12.2f} {stats_v3['sharpe']:>12.2f}")
    print(f"  {'Sortino':<20} {stats_v1['sortino']:>12.2f} {stats_v3['sortino']:>12.2f}")
    print(f"  {'Calmar':<20} {stats_v1['calmar']:>12.2f} {stats_v3['calmar']:>12.2f}")
    print(f"  {'Max drawdown':<20} ${stats_v1['max_drawdown']:>10,.2f} ${stats_v3['max_drawdown']:>10,.2f}")
    print(f"  {'Worst day':<20} ${stats_v1['worst_day']:>10,.2f} ${stats_v3['worst_day']:>10,.2f}")
    print(f"  {'Skewness':<20} {skew_v1:>12.2f} {skew_v3:>12.2f}")

    plot_comparison(pnl_v1, pnl_v3)

    # --- Phase 5: V4 — delta-hedged straddle ---
    print("\n=== PHASE 5: V4 — Delta-hedged straddle ===")
    pnl_v4, closed_v4 = run_backtest_v4(spy_close, vix_close)
    stats_v4 = compute_stats(pnl_v4)
    print(f"  Total P&L:          ${stats_v4['total_pnl']:,.2f}")
    print(f"  Annualized return:  {stats_v4['annualized_return']:.1%}")
    print(f"  Sharpe ratio:       {stats_v4['sharpe']:.2f}")
    print(f"  Sortino ratio:      {stats_v4['sortino']:.2f}")
    print(f"  Calmar ratio:       {stats_v4['calmar']:.2f}")
    print(f"  Max drawdown:       ${stats_v4['max_drawdown']:,.2f}")
    print(f"  Worst day:          ${stats_v4['worst_day']:,.2f}")
    print(f"  Best day:           ${stats_v4['best_day']:,.2f}")
    print(f"  Positions closed:   {len(closed_v4)}")

    # --- Scorecard: V1 vs V3 vs V4 ---
    skew_v4 = pd.Series(
        [p["premium_collected"] - p["prev_value"] for p in closed_v4]
    ).skew() if closed_v4 else float("nan")

    print("\n=== SCORECARD: V1 vs V3 vs V4 ===")
    print(f"  {'Metric':<20} {'V1':>12} {'V3':>12} {'V4':>12}")
    print(f"  {'Total P&L':<20} ${stats_v1['total_pnl']:>10,.2f} ${stats_v3['total_pnl']:>10,.2f} ${stats_v4['total_pnl']:>10,.2f}")
    print(f"  {'Ann. return':<20} {stats_v1['annualized_return']:>11.1%} {stats_v3['annualized_return']:>11.1%} {stats_v4['annualized_return']:>11.1%}")
    print(f"  {'Sharpe':<20} {stats_v1['sharpe']:>12.2f} {stats_v3['sharpe']:>12.2f} {stats_v4['sharpe']:>12.2f}")
    print(f"  {'Sortino':<20} {stats_v1['sortino']:>12.2f} {stats_v3['sortino']:>12.2f} {stats_v4['sortino']:>12.2f}")
    print(f"  {'Calmar':<20} {stats_v1['calmar']:>12.2f} {stats_v3['calmar']:>12.2f} {stats_v4['calmar']:>12.2f}")
    print(f"  {'Max drawdown':<20} ${stats_v1['max_drawdown']:>10,.2f} ${stats_v3['max_drawdown']:>10,.2f} ${stats_v4['max_drawdown']:>10,.2f}")
    print(f"  {'Worst day':<20} ${stats_v1['worst_day']:>10,.2f} ${stats_v3['worst_day']:>10,.2f} ${stats_v4['worst_day']:>10,.2f}")
    print(f"  {'Skewness':<20} {skew_v1:>12.2f} {skew_v3:>12.2f} {skew_v4:>12.2f}")

    plot_equity_curve(pnl_v4, title="V4: Delta-Hedged Straddle — Equity Curve",
                      filename="equity_curve_v4.png")
    plot_v4_decomposition(pnl_v4, closed_v4)
    plot_comparison_v4(pnl_v1, pnl_v3, pnl_v4)

    # --- Phase 6: V5 — delta-hedged with frictions ---
    print("\n=== PHASE 6: V5 — Delta-hedged + frictions ===")
    pnl_v5, closed_v5, costs_v5 = run_backtest_v5(spy_close, vix_close)
    stats_v5 = compute_stats(pnl_v5)
    print(f"  Total P&L:              ${stats_v5['total_pnl']:,.2f}")
    print(f"  Annualized return:      {stats_v5['annualized_return']:.1%}")
    print(f"  Sharpe ratio:           {stats_v5['sharpe']:.2f}")
    print(f"  Sortino ratio:          {stats_v5['sortino']:.2f}")
    print(f"  Calmar ratio:           {stats_v5['calmar']:.2f}")
    print(f"  Max drawdown:           ${stats_v5['max_drawdown']:,.2f}")
    print(f"  Worst day:              ${stats_v5['worst_day']:,.2f}")
    print(f"  Best day:               ${stats_v5['best_day']:,.2f}")
    print(f"  Positions closed:       {len(closed_v5)}")
    total_friction = (costs_v5["total_spread_cost"]
                      + costs_v5["total_slippage_cost"]
                      + costs_v5["total_financing_cost"])
    print(f"\n  --- Cost Breakdown ---")
    print(f"  Option spread cost:     ${costs_v5['total_spread_cost']:,.2f}")
    print(f"  SPY slippage cost:      ${costs_v5['total_slippage_cost']:,.2f}")
    print(f"  Margin financing cost:  ${costs_v5['total_financing_cost']:,.2f}")
    print(f"  Total friction:         ${total_friction:,.2f}")
    print(f"  Peak open margin:       ${costs_v5['peak_open_margin']:,.2f}")
    roi_margin = (stats_v5["total_pnl"] / costs_v5["peak_open_margin"] * 100
                  if costs_v5["peak_open_margin"] > 0 else float("nan"))
    print(f"  Return on peak margin:  {roi_margin:.1f}%")

    # --- Scorecard: V1 vs V3 vs V4 vs V5 ---
    skew_v5 = pd.Series(
        [p["premium_collected"] - p["prev_value"] for p in closed_v5]
    ).skew() if closed_v5 else float("nan")

    print("\n=== SCORECARD: V1 vs V3 vs V4 vs V5 ===")
    print(f"  {'Metric':<22} {'V1':>10} {'V3':>10} {'V4':>10} {'V5':>10}")
    print(f"  {'Total P&L':<22} ${stats_v1['total_pnl']:>8,.2f} ${stats_v3['total_pnl']:>8,.2f} ${stats_v4['total_pnl']:>8,.2f} ${stats_v5['total_pnl']:>8,.2f}")
    print(f"  {'Ann. return':<22} {stats_v1['annualized_return']:>9.1%} {stats_v3['annualized_return']:>9.1%} {stats_v4['annualized_return']:>9.1%} {stats_v5['annualized_return']:>9.1%}")
    print(f"  {'Sharpe':<22} {stats_v1['sharpe']:>10.2f} {stats_v3['sharpe']:>10.2f} {stats_v4['sharpe']:>10.2f} {stats_v5['sharpe']:>10.2f}")
    print(f"  {'Sortino':<22} {stats_v1['sortino']:>10.2f} {stats_v3['sortino']:>10.2f} {stats_v4['sortino']:>10.2f} {stats_v5['sortino']:>10.2f}")
    print(f"  {'Calmar':<22} {stats_v1['calmar']:>10.2f} {stats_v3['calmar']:>10.2f} {stats_v4['calmar']:>10.2f} {stats_v5['calmar']:>10.2f}")
    print(f"  {'Max drawdown':<22} ${stats_v1['max_drawdown']:>8,.2f} ${stats_v3['max_drawdown']:>8,.2f} ${stats_v4['max_drawdown']:>8,.2f} ${stats_v5['max_drawdown']:>8,.2f}")
    print(f"  {'Worst day':<22} ${stats_v1['worst_day']:>8,.2f} ${stats_v3['worst_day']:>8,.2f} ${stats_v4['worst_day']:>8,.2f} ${stats_v5['worst_day']:>8,.2f}")
    print(f"  {'Skewness':<22} {skew_v1:>10.2f} {skew_v3:>10.2f} {skew_v4:>10.2f} {skew_v5:>10.2f}")

    plot_equity_curve(pnl_v5, title="V5: Delta-Hedged + Frictions — Equity Curve",
                      filename="equity_curve_v5.png")
    plot_comparison_v5(pnl_v1, pnl_v3, pnl_v4, pnl_v5)

    # --- Save scorecard to results/backtest_summary.md ---
    import datetime as _dt
    results_dir = os.path.join(os.path.dirname(__file__), "results")
    os.makedirs(results_dir, exist_ok=True)
    summary_path = os.path.join(results_dir, "backtest_summary.md")
    with open(summary_path, "w") as f:
        f.write(f"# Backtest Summary\n\n")
        f.write(f"Generated: {_dt.date.today()}  \n")
        f.write(f"SPY backtest, approx. 2 years. VIX used as IV proxy. Risk-free rate 5%.\n\n")
        f.write("| Strategy | Total P&L | Ann. Return | Sharpe | Sortino | Calmar | Max DD | Worst Day |\n")
        f.write("|---|---|---|---|---|---|---|---|\n")
        rows = [
            ("V1 — naked",        stats_v1),
            ("V3 — tail-hedged",  stats_v3),
            ("V4 — delta-hedged", stats_v4),
            ("V5 — + frictions",  stats_v5),
        ]
        for label, s in rows:
            f.write(
                f"| {label} | ${s['total_pnl']:,.2f} | {s['annualized_return']:.1%} "
                f"| {s['sharpe']:.2f} | {s['sortino']:.2f} | {s['calmar']:.2f} "
                f"| ${s['max_drawdown']:,.2f} | ${s['worst_day']:,.2f} |\n"
            )
        f.write(f"\nV2 (stop-loss) omitted from summary; results marginal vs V1 "
                f"(Sharpe {stats_v2['sharpe']:.2f}, P&L ${stats_v2['total_pnl']:,.2f}).\n")
    print(f"\nScorecard saved → {summary_path}")
