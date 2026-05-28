# sheldon-natenberg/vol_surface.py
#
# SPY Implied Volatility Surface
# Plots: (1) skew for nearest expiry, (2) ATM term structure, (3) full IV heatmap.
#
# Option selection follows the OTM convention (CBOE/OptionMetrics standard):
#   strike < spot  → put   (OTM, pure time value → clean IV)
#   strike > spot  → call  (OTM, pure time value → clean IV)
#   strike ≈ spot  → average of call IV and put IV
#
# Rationale: ITM options are dominated by intrinsic value; the backed-out IV
# is numerically sensitive to small price errors. OTM options carry pure time
# value, so IV is stable and directly comparable across strikes.

import importlib.util, os
import yfinance as yf
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from datetime import datetime

# --- Load implied_vol via importlib (Black-Scholes.py has a hyphen) ---
_iv_spec = importlib.util.spec_from_file_location(
    "implied_vol",
    os.path.join(os.path.dirname(__file__), "implied_vol.py"),
)
_iv_mod = importlib.util.module_from_spec(_iv_spec)
_iv_spec.loader.exec_module(_iv_mod)
implied_vol = _iv_mod.implied_vol

PLOTS_DIR = os.path.join(os.path.dirname(__file__), "plots")

# --- Quality filter thresholds ---
MIN_IV            = 0.05   # below this is numerical noise
MAX_IV            = 2.00   # above this is deep-OTM illiquidity artefact
MIN_VOLUME        = 5      # minimum contracts traded
MAX_SPREAD_RATIO  = 0.30   # (ask-bid)/mid must be ≤ this; wider = junk quote
MIN_MONEYNESS     = 0.80   # primary moneyness window …
MAX_MONEYNESS     = 1.20   # … widened to 0.7–1.3 if < 20 points survive
MIN_POINTS_TOTAL  = 20     # trigger for moneyness window widening
MIN_POINTS_EXPIRY = 5      # discard any expiry with fewer valid points than this
ATM_BAND          = 0.001  # |strike/spot - 1| ≤ this → ATM, average call+put IV


# ---------------------------------------------------------------------------
# Core builder
# ---------------------------------------------------------------------------

def _compute_iv_row(market_price, spot, strike, T, r, option_type):
    """Return IV or None after all arithmetic checks."""
    if market_price <= 0 or T <= 0:
        return None
    return implied_vol(market_price, spot, strike, T, r, option_type)


def _is_quote_valid(bid, ask):
    """Return (valid: bool, mid: float)."""
    if bid <= 0 or ask <= 0 or ask < bid:
        return False, 0.0
    mid = (bid + ask) / 2.0
    spread_ratio = (ask - bid) / mid
    if spread_ratio > MAX_SPREAD_RATIO:
        return False, 0.0
    return True, mid


def build_surface(ticker, spot, max_expiries=8):
    """
    Fetch options chains and compute IV for each (expiry, strike) pair.

    Selection convention:
      strike < spot*(1-ATM_BAND)  → put (OTM)
      strike > spot*(1+ATM_BAND)  → call (OTM)
      otherwise                   → average IV of call and put

    Filter chain (in order):
      1. bid > 0, ask > 0
      2. (ask-bid)/mid ≤ MAX_SPREAD_RATIO
      3. implied_vol() returns non-None, MIN_IV ≤ iv ≤ MAX_IV
      4. moneyness in [MIN_MONEYNESS, MAX_MONEYNESS]  (widened if < 20 pts)
      5. volume ≥ MIN_VOLUME
      6. expiry has ≥ MIN_POINTS_EXPIRY valid strikes

    Returns pd.DataFrame with columns:
      expiry, T_years, strike, moneyness, type, iv, volume
    """
    today = datetime.now()
    rows  = []

    for exp_str in ticker.options[:max_expiries]:
        exp_date = datetime.strptime(exp_str, "%Y-%m-%d")
        T = (exp_date - today).days / 365.0
        if T <= 0:
            continue

        chain = ticker.option_chain(exp_str)

        # Index calls and puts by strike for fast ATM lookup
        calls_by_strike = chain.calls.set_index("strike")
        puts_by_strike  = chain.puts.set_index("strike")

        all_strikes = sorted(
            set(calls_by_strike.index.tolist()) | set(puts_by_strike.index.tolist())
        )

        for strike in all_strikes:
            moneyness = strike / spot
            atm = abs(moneyness - 1.0) <= ATM_BAND

            # Determine which leg(s) to use
            use_call = (moneyness >= 1.0) or atm   # OTM call or ATM
            use_put  = (moneyness <= 1.0) or atm   # OTM put  or ATM

            iv_call = iv_put = None
            vol_call = vol_put = 0

            if use_call and strike in calls_by_strike.index:
                crow = calls_by_strike.loc[strike]
                bid, ask = float(crow.get("bid", 0)), float(crow.get("ask", 0))
                ok, mid = _is_quote_valid(bid, ask)
                if ok:
                    iv_call = _compute_iv_row(mid, spot, strike, T, 0.05, "call")
                    vol_call = int(crow.get("volume") or 0) if pd.notna(crow.get("volume")) else 0

            if use_put and strike in puts_by_strike.index:
                prow = puts_by_strike.loc[strike]
                bid, ask = float(prow.get("bid", 0)), float(prow.get("ask", 0))
                ok, mid = _is_quote_valid(bid, ask)
                if ok:
                    iv_put = _compute_iv_row(mid, spot, strike, T, 0.05, "put")
                    vol_put = int(prow.get("volume") or 0) if pd.notna(prow.get("volume")) else 0

            # Combine IVs
            valid_ivs = [v for v in [iv_call, iv_put] if v is not None and MIN_IV <= v <= MAX_IV]
            if not valid_ivs:
                continue
            iv_final  = float(np.mean(valid_ivs))
            opt_type  = "atm" if atm else ("call" if iv_put is None else "put")
            volume    = max(vol_call, vol_put)

            rows.append({
                "expiry":    exp_str,
                "T_years":   T,
                "strike":    float(strike),
                "moneyness": moneyness,
                "type":      opt_type,
                "iv":        iv_final,
                "volume":    volume,
            })

    df = pd.DataFrame(rows)
    if df.empty:
        return df

    # --- Filter 4: moneyness window ---
    df = df[df["moneyness"].between(MIN_MONEYNESS, MAX_MONEYNESS)]
    if len(df) < MIN_POINTS_TOTAL:
        print(f"  [filter] Only {len(df)} points in 0.8–1.2 window; widening to 0.7–1.3")
        # re-run from the unfiltered rows
        df_wide = pd.DataFrame(rows)
        df_wide = df_wide[df_wide["moneyness"].between(0.70, 1.30)]
        df = df_wide

    # --- Filter 5: volume ---
    df = df[df["volume"] >= MIN_VOLUME]

    # --- Filter 6: expiry coverage ---
    counts = df.groupby("expiry").size()
    valid_expiries = counts[counts >= MIN_POINTS_EXPIRY].index
    df = df[df["expiry"].isin(valid_expiries)]

    return df.reset_index(drop=True)


# ---------------------------------------------------------------------------
# ATM IV interpolation
# ---------------------------------------------------------------------------

def atm_iv_interpolated(chunk, spot):
    """
    Linearly interpolate IV at exactly spot using the two strikes that
    bracket it. Returns None if no bracket exists (all strikes on one side).
    """
    chunk = chunk.sort_values("strike")
    below = chunk[chunk["strike"] <= spot]
    above = chunk[chunk["strike"] >= spot]

    if below.empty or above.empty:
        return None

    s_lo, iv_lo = below.iloc[-1]["strike"], below.iloc[-1]["iv"]
    s_hi, iv_hi = above.iloc[0]["strike"],  above.iloc[0]["iv"]

    if s_lo == s_hi:              # exact ATM strike exists
        return iv_lo

    # Linear interpolation
    weight = (spot - s_lo) / (s_hi - s_lo)
    return iv_lo + weight * (iv_hi - iv_lo)


# ---------------------------------------------------------------------------
# Plots
# ---------------------------------------------------------------------------

def plot_skew(surface_df, spot):
    """Plot IV vs strike for the nearest expiry."""
    expiry = surface_df.sort_values("T_years")["expiry"].iloc[0]
    data   = surface_df[surface_df["expiry"] == expiry].sort_values("strike")

    calls = data[data["type"] == "call"]
    puts  = data[data["type"] == "put"]
    atm   = data[data["type"] == "atm"]

    fig, ax = plt.subplots(figsize=(10, 6))
    if not puts.empty:
        ax.plot(puts["strike"],  puts["iv"] * 100,  "o-", color="darkred",    label="Puts (OTM)",  linewidth=1.5)
    if not calls.empty:
        ax.plot(calls["strike"], calls["iv"] * 100, "o-", color="steelblue",  label="Calls (OTM)", linewidth=1.5)
    if not atm.empty:
        ax.plot(atm["strike"],   atm["iv"] * 100,   "s",  color="darkorange", label="ATM (avg)",   markersize=8, zorder=5)

    ax.axvline(spot, color="gray", linestyle="--", alpha=0.6, label=f"Spot ${spot:.0f}")
    ax.set_xlabel("Strike")
    ax.set_ylabel("Implied Volatility (%)")
    ax.set_title(f"SPY Volatility Skew — {expiry}")
    ax.legend()
    ax.grid(True, alpha=0.3)
    path = os.path.join(PLOTS_DIR, "vol_skew.png")
    fig.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {path}")


def plot_term_structure(surface_df, spot):
    """Plot interpolated ATM IV vs days-to-expiry across all expiries."""
    term_rows = []
    for exp_str, chunk in surface_df.groupby("expiry"):
        iv_atm = atm_iv_interpolated(chunk, spot)
        if iv_atm is None:
            continue
        T = chunk["T_years"].iloc[0]
        term_rows.append({"expiry": exp_str, "T": T, "iv_atm": iv_atm * 100})

    if not term_rows:
        print("  [term structure] No valid ATM interpolation points — skipping plot")
        return

    term_df = pd.DataFrame(term_rows).sort_values("T")

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(term_df["T"] * 365, term_df["iv_atm"], "o-", color="darkgreen", markersize=8, linewidth=1.5)
    for _, r in term_df.iterrows():
        ax.annotate(r["expiry"], (r["T"] * 365, r["iv_atm"]),
                    textcoords="offset points", xytext=(4, 4), fontsize=7, alpha=0.7)
    ax.set_xlabel("Days to Expiration")
    ax.set_ylabel("ATM Implied Volatility (%)")
    ax.set_title("SPY ATM Volatility Term Structure (interpolated)")
    ax.grid(True, alpha=0.3)
    path = os.path.join(PLOTS_DIR, "vol_term_structure.png")
    fig.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {path}")


def plot_surface_heatmap(surface_df, spot):
    """
    Heatmap using pcolormesh on a regular strike grid.
    Each expiry gets its own column; strikes are interpolated onto a shared
    uniform grid so NaN gaps don't produce white stripes.
    """
    pivot = surface_df.pivot_table(
        values="iv",
        index="strike",
        columns="T_years",
        aggfunc="mean",
    ) * 100

    pivot = pivot.sort_index(axis=0).sort_index(axis=1)

    # Interpolate NaNs along the strike axis within each expiry column
    pivot = pivot.interpolate(method="index", axis=0, limit_direction="both")

    T_cols  = pivot.columns.values          # T in years
    strikes = pivot.index.values
    T_days  = T_cols * 365

    # pcolormesh needs cell edges, not centres — compute midpoint edges
    def edges(arr):
        mid = (arr[:-1] + arr[1:]) / 2
        return np.concatenate([[arr[0] - (mid[0] - arr[0])], mid,
                                [arr[-1] + (arr[-1] - mid[-1])]])

    T_edges = edges(T_days)
    K_edges = edges(strikes)
    T_grid, K_grid = np.meshgrid(T_edges, K_edges)

    fig, ax = plt.subplots(figsize=(12, 8))
    mesh = ax.pcolormesh(T_grid, K_grid, pivot.values,
                         cmap="viridis", shading="flat")
    plt.colorbar(mesh, ax=ax, label="Implied Volatility (%)")
    ax.axhline(spot, color="white", linestyle="--", linewidth=1.2, alpha=0.8,
               label=f"Spot ${spot:.0f}")
    # Mark each expiry column
    for t in T_days:
        ax.axvline(t, color="white", linewidth=0.4, alpha=0.3)
    ax.set_xlabel("Days to Expiration")
    ax.set_ylabel("Strike")
    ax.set_title(f"SPY Implied Volatility Surface — Heatmap  (spot = ${spot:.0f})")
    ax.legend(loc="upper right")
    path = os.path.join(PLOTS_DIR, "vol_surface_heatmap.png")
    fig.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {path}")


def plot_surface_3d(surface_df, spot):
    """
    3D surface plot: X = days to expiry, Y = strike, Z = IV (%).
    Uses scipy griddata to interpolate scattered (T, strike, IV) points
    onto a regular grid for smooth surface rendering.
    """
    from scipy.interpolate import griddata
    from mpl_toolkits.mplot3d import Axes3D  # noqa: F401 — registers 3D projection

    T_days  = surface_df["T_years"].values * 365
    strikes = surface_df["strike"].values
    ivs     = surface_df["iv"].values * 100

    # Build regular grid spanning the data range
    T_grid_pts = np.linspace(T_days.min(),  T_days.max(),  60)
    K_grid_pts = np.linspace(strikes.min(), strikes.max(), 60)
    TT, KK = np.meshgrid(T_grid_pts, K_grid_pts)

    ZZ = griddata(
        points=np.column_stack([T_days, strikes]),
        values=ivs,
        xi=(TT, KK),
        method="linear",
    )

    fig = plt.figure(figsize=(14, 9))
    ax  = fig.add_subplot(111, projection="3d")

    surf = ax.plot_surface(TT, KK, ZZ, cmap="viridis",
                           edgecolor="none", alpha=0.9)
    fig.colorbar(surf, ax=ax, shrink=0.5, aspect=10, label="IV (%)")

    # Mark spot price on the strike axis
    ax.plot([T_days.min(), T_days.max()], [spot, spot],
            [np.nanmin(ZZ), np.nanmin(ZZ)],
            color="red", linewidth=1.5, linestyle="--",
            label=f"Spot ${spot:.0f}", zorder=5)

    ax.set_xlabel("Days to Expiry", labelpad=10)
    ax.set_ylabel("Strike",         labelpad=10)
    ax.set_zlabel("IV (%)",         labelpad=10)
    ax.set_title(f"SPY Implied Volatility Surface — 3D  (spot = ${spot:.0f})")
    views = [
        ("vol_surface_3d.png",          25, -60,  "default"),
        ("vol_surface_3d_front.png",     15,   0,  "front"),
        ("vol_surface_3d_side.png",      15, -90,  "side"),
        ("vol_surface_3d_top.png",       75, -60,  "top-down"),
    ]
    for filename, elev, azim, label in views:
        ax.view_init(elev=elev, azim=azim)
        ax.set_title(f"SPY Implied Volatility Surface — 3D  (spot = ${spot:.0f})  [{label}]")
        path = os.path.join(PLOTS_DIR, filename)
        fig.savefig(path, dpi=120, bbox_inches="tight")
        print(f"Saved: {path}")

    plt.close(fig)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    print("Fetching SPY spot price...")
    ticker = yf.Ticker("SPY")
    spot   = float(ticker.history(period="1d")["Close"].iloc[-1])
    print(f"  SPY spot: ${spot:.2f}")
    print(f"  Available expiries: {len(ticker.options)}")

    print("\nBuilding IV surface (up to 8 expiries)...")
    surface_df = build_surface(ticker, spot, max_expiries=8)

    if surface_df.empty:
        print("ERROR: No valid IV data points after filtering. Exiting.")
        raise SystemExit(1)

    # --- Diagnostic filter report ---
    print(f"\n  Valid IV points:     {len(surface_df)}")
    print(f"  Expiries with data:  {surface_df['expiry'].nunique()}")
    print(f"  Strike range:        {surface_df['strike'].min():.0f} – {surface_df['strike'].max():.0f}")
    print(f"  T range:             {surface_df['T_years'].min()*365:.0f} – {surface_df['T_years'].max()*365:.0f} days")
    print(f"  IV range:            {surface_df['iv'].min()*100:.1f}% – {surface_df['iv'].max()*100:.1f}%")
    print(f"\n  Points per expiry:")
    for exp, cnt in surface_df.groupby("expiry").size().items():
        T_days = surface_df[surface_df["expiry"] == exp]["T_years"].iloc[0] * 365
        print(f"    {exp}  ({T_days:.0f}d)  →  {cnt} points")

    # --- Plots ---
    print("\nGenerating plots...")
    plot_skew(surface_df, spot)
    plot_term_structure(surface_df, spot)
    plot_surface_heatmap(surface_df, spot)
    plot_surface_3d(surface_df, spot)
    print("\nDone.")
