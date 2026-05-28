# tests/test_vol_strategy.py
import sys, os, importlib.util
from datetime import date, timedelta

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "sheldon-natenberg"))

# Load hyphenated BS file
_bs_spec = importlib.util.spec_from_file_location(
    "Black_Scholes",
    os.path.join(os.path.dirname(__file__), "..", "sheldon-natenberg", "Black-Scholes.py"),
)
_bs = importlib.util.module_from_spec(_bs_spec)
_bs_spec.loader.exec_module(_bs)
bs_call = _bs.bs_call
bs_put = _bs.bs_put

from vol_strategy import open_position, mark_position, position_option_delta, rebalance_hedge, run_backtest_v4


def test_open_position_fields():
    d = date(2024, 1, 15)
    pos = open_position(entry_date=d, spy=500.0, vix=15.0)
    assert pos["entry_date"] == d
    assert pos["strike"] == 500
    assert pos["expiry_date"] == d + timedelta(days=30)
    assert pos["status"] == "open"
    assert pos["premium_collected"] > 0
    assert pos["entry_spy"] == 500.0
    assert pos["entry_vix"] == 15.0
    assert pos["T_at_entry"] == 30 / 365
    assert "entry_call_price" in pos
    assert "entry_put_price" in pos


def test_open_position_premium_equals_bs():
    d = date(2024, 1, 15)
    spy, vix = 480.7, 18.0
    pos = open_position(d, spy, vix)
    expected_call = bs_call(spy, round(spy), 30/365, 0.05, vix/100)
    expected_put  = bs_put(spy, round(spy), 30/365, 0.05, vix/100)
    assert abs(pos["premium_collected"] - (expected_call + expected_put)) < 1e-8


def test_open_position_prev_value_equals_premium():
    pos = open_position(date(2024, 1, 15), 500.0, 15.0)
    assert pos["prev_value"] == pos["premium_collected"]


def test_mark_position_open_day():
    d = date(2024, 1, 15)
    pos = open_position(d, spy=500.0, vix=15.0)
    today = date(2024, 1, 25)
    pnl, updated, is_closed = mark_position(pos, spy_today=500.0, vix_today=12.0, today=today)
    assert is_closed is False
    assert updated["status"] == "open"
    assert pnl > 0
    assert updated["prev_value"] < pos["prev_value"]


def test_mark_position_at_expiry():
    d = date(2024, 1, 1)
    pos = open_position(d, spy=500.0, vix=15.0)
    expiry = d + timedelta(days=30)
    spy_at_expiry = 510.0
    pnl, updated, is_closed = mark_position(pos, spy_at_expiry, 12.0, today=expiry)
    assert is_closed is True
    assert updated["status"] == "expired"
    intrinsic = abs(spy_at_expiry - pos["strike"])
    expected_pnl = pos["prev_value"] - intrinsic
    assert abs(pnl - expected_pnl) < 1e-8


def test_mark_position_stop_loss_triggered():
    d = date(2024, 1, 1)
    pos2 = open_position(d, spy=500.0, vix=15.0)
    today = date(2024, 1, 10)
    pnl, updated, is_closed = mark_position(
        pos2, spy_today=450.0, vix_today=80.0, today=today, stop_loss_multiple=2.0
    )
    assert is_closed is True
    assert updated["status"] == "stopped"


def test_mark_position_stop_loss_not_triggered():
    d = date(2024, 1, 1)
    pos = open_position(d, spy=500.0, vix=15.0)
    today = date(2024, 1, 10)
    pnl, updated, is_closed = mark_position(
        pos, spy_today=502.0, vix_today=14.0, today=today, stop_loss_multiple=2.0
    )
    assert is_closed is False
    assert updated["status"] == "open"


import pandas as pd

def _make_flat_series(start="2024-01-01", periods=120, spy_val=500.0, vix_val=15.0):
    """Synthetic flat SPY/VIX for deterministic tests."""
    idx = pd.bdate_range(start, periods=periods)
    spy = pd.Series(spy_val, index=idx)
    vix = pd.Series(vix_val, index=idx)
    return spy, vix


def test_run_backtest_returns_series():
    from vol_strategy import run_backtest
    spy, vix = _make_flat_series(periods=60)
    pnl, closed = run_backtest(spy, vix, entry_freq=5)
    assert isinstance(pnl, pd.Series)
    assert len(pnl) == len(spy)
    assert isinstance(closed, list)


def test_run_backtest_entries_every_5_days():
    from vol_strategy import run_backtest
    spy, vix = _make_flat_series(periods=60)
    _, closed = run_backtest(spy, vix, entry_freq=5)
    assert len(closed) >= 8


def test_run_backtest_flat_market_positive_pnl():
    from vol_strategy import run_backtest
    spy, vix = _make_flat_series(periods=100, spy_val=500.0, vix_val=15.0)
    pnl, _ = run_backtest(spy, vix, entry_freq=5)
    assert pnl.sum() > 0


def test_run_backtest_stop_loss_closes_early():
    from vol_strategy import run_backtest
    idx = pd.bdate_range("2024-01-01", periods=40)
    spy = pd.Series([500.0] * 10 + [440.0] * 30, index=idx)
    vix = pd.Series([15.0]  * 10 + [80.0]  * 30, index=idx)
    _, closed_with_sl = run_backtest(spy, vix, stop_loss_multiple=2.0, entry_freq=5)
    stopped = [p for p in closed_with_sl if p["status"] == "stopped"]
    assert len(stopped) >= 1


def test_compute_stats_known_series():
    from vol_strategy import compute_stats
    pnl = pd.Series([1.0] * 252, index=pd.bdate_range("2024-01-01", periods=252))
    stats = compute_stats(pnl, initial_capital=10_000)
    assert stats["total_pnl"] == 252.0
    assert stats["worst_day"] == 1.0
    assert stats["best_day"]  == 1.0
    assert stats["max_drawdown"] >= -1e-9
    assert stats["sharpe"] > 0


def test_compute_stats_drawdown():
    from vol_strategy import compute_stats
    pnl = pd.Series([10.0]*50 + [-30.0] + [1.0]*50,
                    index=pd.bdate_range("2024-01-01", periods=101))
    stats = compute_stats(pnl, initial_capital=10_000)
    assert stats["max_drawdown"] < 0
    assert stats["worst_day"] == -30.0


# --- V3 hedged position tests ---

def test_open_hedged_position_keys():
    from vol_strategy import open_position
    d = date(2024, 1, 15)
    pos_plain  = open_position(d, spy=500.0, vix=15.0)
    pos_hedged = open_position(d, spy=500.0, vix=15.0, hedge_pct=0.10)
    assert "put_strike" in pos_hedged
    assert "hedge_cost" in pos_hedged
    assert pos_hedged["premium_collected"] < pos_plain["premium_collected"]
    assert "put_strike" not in pos_plain
    assert "hedge_cost" not in pos_plain


def test_open_hedged_position_put_strike():
    from vol_strategy import open_position
    spy = 500.0
    pos = open_position(date(2024, 1, 15), spy=spy, vix=15.0, hedge_pct=0.10)
    assert pos["put_strike"] == round(spy * 0.90)


def test_mark_hedged_position_open_day():
    from vol_strategy import open_position, mark_position
    d = date(2024, 1, 15)
    pos_plain  = open_position(d, spy=500.0, vix=15.0)
    pos_hedged = open_position(d, spy=500.0, vix=15.0, hedge_pct=0.10)
    today = date(2024, 1, 25)
    pnl_plain,  _, _ = mark_position(pos_plain,  500.0, 12.0, today)
    pnl_hedged, _, _ = mark_position(pos_hedged, 500.0, 12.0, today)
    # hedged position has lower premium collected, so lower theta profit
    assert pnl_hedged < pnl_plain


def test_mark_hedged_position_at_expiry_otm():
    """SPY above strike: call ITM, both puts OTM — hedge worthless."""
    from vol_strategy import open_position, mark_position
    d = date(2024, 1, 1)
    spy_entry = 500.0
    pos = open_position(d, spy=spy_entry, vix=15.0, hedge_pct=0.10)
    expiry = d + timedelta(days=30)
    spy_expiry = 510.0  # above strike=500 and put_strike=450
    pnl, updated, is_closed = mark_position(pos, spy_expiry, 12.0, today=expiry)
    assert is_closed is True
    # hedge is OTM → expiry_value = abs(510-500) - 0 = 10
    expected_expiry_value = abs(spy_expiry - pos["strike"])
    expected_pnl = pos["prev_value"] - expected_expiry_value
    assert abs(pnl - expected_pnl) < 1e-8


def test_mark_hedged_position_at_expiry_below_hedge():
    """SPY below put_strike: hedge pays off, loss is capped at strike - put_strike."""
    from vol_strategy import open_position, mark_position
    d = date(2024, 1, 1)
    spy_entry = 500.0
    pos = open_position(d, spy=spy_entry, vix=15.0, hedge_pct=0.10)
    expiry = d + timedelta(days=30)
    spy_expiry = 430.0  # below put_strike=450
    pnl, updated, is_closed = mark_position(pos, spy_expiry, 12.0, today=expiry)
    assert is_closed is True
    # expiry_value = abs(430-500) - max(450-430, 0) = 70 - 20 = 50
    expected_expiry_value = abs(spy_expiry - pos["strike"]) - max(pos["put_strike"] - spy_expiry, 0)
    expected_pnl = pos["prev_value"] - expected_expiry_value
    assert abs(pnl - expected_pnl) < 1e-8
    # confirm loss is bounded: without hedge expiry_value would be 70
    assert expected_expiry_value < abs(spy_expiry - pos["strike"])


# --- New stats: sortino and calmar ---

def test_compute_stats_sortino():
    from vol_strategy import compute_stats
    # mix of winners and losers; sortino uses only downside std
    pnl = pd.Series([1.0, -2.0, 1.0, -3.0, 1.0] * 50,
                    index=pd.bdate_range("2024-01-01", periods=250))
    stats = compute_stats(pnl, initial_capital=10_000)
    assert "sortino" in stats
    # downside std > full std → sortino < sharpe (in absolute terms for mixed pnl)
    assert stats["sortino"] != 0.0


def test_compute_stats_calmar():
    from vol_strategy import compute_stats
    import numpy as np
    # constant +1/day for 252 days — no drawdown → calmar = 0
    pnl_flat = pd.Series([1.0] * 252, index=pd.bdate_range("2024-01-01", periods=252))
    stats_flat = compute_stats(pnl_flat, initial_capital=10_000)
    assert stats_flat["calmar"] == 0.0  # no drawdown

    # series with a known drawdown
    pnl_dd = pd.Series([10.0]*100 + [-50.0] + [1.0]*151,
                       index=pd.bdate_range("2024-01-01", periods=252))
    stats_dd = compute_stats(pnl_dd, initial_capital=10_000)
    assert "calmar" in stats_dd
    assert stats_dd["calmar"] != 0.0
    assert stats_dd["max_drawdown"] < 0


# --- V4 delta-hedge tests ---

def test_position_option_delta_atm_near_zero():
    """ATM straddle at inception: net delta should be near zero."""
    d = date(2024, 6, 1)
    pos = open_position(d, spy=500.0, vix=20.0)
    delta_val = position_option_delta(pos, spy_today=500.0, vix_today=20.0, today=d)
    # Short call (delta≈+0.54) + short put (delta≈-0.46) → net ≈ 0.08 due to interest rate
    assert abs(delta_val) < 0.15


def test_position_option_delta_spy_down():
    """After SPY drops, short straddle has positive net delta (put dominates)."""
    d = date(2024, 6, 1)
    pos = open_position(d, spy=500.0, vix=20.0)
    later = d + timedelta(days=10)
    delta_val = position_option_delta(pos, spy_today=460.0, vix_today=25.0, today=later)
    # Put delta more negative → short put = positive exposure → net delta > 0
    assert delta_val > 0.1


def test_position_option_delta_spy_up():
    """After SPY rallies, short straddle has negative net delta (call dominates)."""
    d = date(2024, 6, 1)
    pos = open_position(d, spy=500.0, vix=20.0)
    later = d + timedelta(days=10)
    delta_val = position_option_delta(pos, spy_today=540.0, vix_today=18.0, today=later)
    assert delta_val < -0.1


# --- V4 delta-hedge rebalance tests ---

def test_rebalance_hedge_initial_state():
    """First hedge: no prior MTM, shares set to cancel option delta."""
    d = date(2024, 6, 1)
    pos = open_position(d, spy=500.0, vix=20.0)
    pos["shares_held"] = 0.0
    pos["last_hedge_price"] = None
    pos["hedge_pnl_cumulative"] = 0.0

    rebalance_hedge(pos, spy_today=500.0, vix_today=20.0, today=d)

    option_delta = position_option_delta(pos, 500.0, 20.0, d)
    # After rebalance, shares_held should equal -option_delta
    assert abs(pos["shares_held"] - (-option_delta)) < 1e-6
    # No prior position, so no MTM P&L yet
    assert pos["hedge_pnl_cumulative"] == 0.0
    assert pos["last_hedge_price"] == 500.0


def test_rebalance_hedge_mtm_accumulates():
    """Second hedge: P&L from price move on existing shares is recorded."""
    d = date(2024, 6, 1)
    pos = open_position(d, spy=500.0, vix=20.0)
    pos["shares_held"] = 0.0
    pos["last_hedge_price"] = None
    pos["hedge_pnl_cumulative"] = 0.0

    # Day 1: hedge at 500
    rebalance_hedge(pos, spy_today=500.0, vix_today=20.0, today=d)
    shares_after_day1 = pos["shares_held"]

    # Day 2: SPY moved to 510 — existing shares should show MTM gain/loss
    later = d + timedelta(days=1)
    rebalance_hedge(pos, spy_today=510.0, vix_today=19.0, today=later)

    expected_mtm = shares_after_day1 * (510.0 - 500.0)
    assert abs(pos["hedge_pnl_cumulative"] - expected_mtm) < 1e-6


def test_rebalance_hedge_sign_opposes_option_loss():
    """After SPY falls sharply, shares_held should be negative (short SPY)."""
    d = date(2024, 6, 1)
    pos = open_position(d, spy=500.0, vix=20.0)
    pos["shares_held"] = 0.0
    pos["last_hedge_price"] = None
    pos["hedge_pnl_cumulative"] = 0.0

    # Hedge at 500
    rebalance_hedge(pos, spy_today=500.0, vix_today=20.0, today=d)

    # SPY crashes to 450
    later = d + timedelta(days=5)
    rebalance_hedge(pos, spy_today=450.0, vix_today=35.0, today=later)
    # After a big down move, position has positive delta → hedge should be short SPY
    assert pos["shares_held"] < 0


# --- V4 perfect-hedge P&L tests ---

def test_perfect_hedge_pnl_near_zero():
    """
    When IV = realized vol exactly, delta-hedged straddle P&L ≈ 0.
    Uses a synthetic SPY path at constant 20% annualized vol.
    Runs 30 days. Total P&L should be within ±30% of premium collected.
    """
    import numpy as np
    rng = np.random.default_rng(42)
    sigma_ann = 0.20
    sigma_daily = sigma_ann / np.sqrt(252)
    spy = 500.0
    vix = sigma_ann * 100  # IV = realized vol = 20

    d = date(2024, 1, 2)
    pos = open_position(d, spy=spy, vix=vix)
    pos["shares_held"] = 0.0
    pos["last_hedge_price"] = None
    pos["hedge_pnl_cumulative"] = 0.0

    total_option_pnl = 0.0
    current_spy = spy

    for day_offset in range(1, 31):
        current_spy *= np.exp(rng.normal(0, sigma_daily))
        today = d + timedelta(days=day_offset)

        rebalance_hedge(pos, spy_today=current_spy, vix_today=vix, today=today)

        pnl, pos, is_closed = mark_position(pos, current_spy, vix, today)
        total_option_pnl += pnl

        if is_closed:
            break

    final_hedge_pnl = pos["hedge_pnl_cumulative"]
    total_pnl = total_option_pnl + final_hedge_pnl
    premium = pos["premium_collected"]

    # Total P&L should be small relative to premium — within ±30% due to discretization
    assert abs(total_pnl) < 0.30 * premium, (
        f"Perfect hedge P&L too large: {total_pnl:.4f} vs premium {premium:.4f}. "
        "Sign error or bookkeeping bug in hedge."
    )


def test_run_backtest_v4_returns_series():
    """run_backtest_v4 returns a pd.Series of daily P&L and list of closed positions."""
    import numpy as np
    rng = np.random.default_rng(7)
    dates = pd.date_range("2024-01-02", periods=60, freq="B")
    spy_vals = 500.0 * np.exp(np.cumsum(rng.normal(0, 0.01, len(dates))))
    vix_vals = np.full(len(dates), 20.0)
    spy_close = pd.Series(spy_vals, index=dates)
    vix_close = pd.Series(vix_vals, index=dates)

    daily_pnl, closed = run_backtest_v4(spy_close, vix_close)

    assert isinstance(daily_pnl, pd.Series)
    assert len(daily_pnl) == len(dates)
    assert isinstance(closed, list)


def test_run_backtest_v4_lower_variance_than_v1():
    """V4 daily P&L std should be lower than V1 (hedging reduces variance)."""
    from vol_strategy import run_backtest
    import numpy as np
    rng = np.random.default_rng(99)
    dates = pd.date_range("2024-01-02", periods=120, freq="B")
    spy_vals = 500.0 * np.exp(np.cumsum(rng.normal(0, 0.012, len(dates))))
    vix_vals = np.full(len(dates), 20.0)
    spy_close = pd.Series(spy_vals, index=dates)
    vix_close = pd.Series(vix_vals, index=dates)

    pnl_v1, _ = run_backtest(spy_close, vix_close)
    pnl_v4, _ = run_backtest_v4(spy_close, vix_close)

    assert pnl_v4.std() < pnl_v1.std(), (
        f"V4 std {pnl_v4.std():.4f} should be less than V1 std {pnl_v1.std():.4f}"
    )
