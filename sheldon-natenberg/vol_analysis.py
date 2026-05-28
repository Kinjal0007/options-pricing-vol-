import importlib.util, os
import yfinance as yf
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from datetime import datetime, timedelta

# Load implied_vol from sibling file
_spec = importlib.util.spec_from_file_location(
    "implied_vol",
    os.path.join(os.path.dirname(__file__), "implied_vol.py"),
)
_iv_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_iv_mod)
implied_vol = _iv_mod.implied_vol

PLOTS_DIR = os.path.join(os.path.dirname(__file__), "plots")

# --- Step 1: Pull data ---
end_date = datetime.now()
start_date = end_date - timedelta(days=730)

print("Downloading SPY and VIX data...")
spy = yf.download("SPY", start=start_date, end=end_date, progress=False)
vix = yf.download("^VIX", start=start_date, end=end_date, progress=False)

print(f"\nSPY rows: {len(spy)}, VIX rows: {len(vix)}")
print(spy.head())
print(vix.head())

# --- Step 2: Realized vol ---
# yfinance returns MultiIndex columns (Close, SPY) — squeeze to Series
spy_close = spy["Close"].squeeze()
log_returns = np.log(spy_close / spy_close.shift(1))
realized_vol = log_returns.rolling(window=30).std() * np.sqrt(252)

# --- Step 3: VIX close (already annualized %) ---
vix_close = vix["Close"].squeeze()

# --- Step 4: Plot ---
plt.figure(figsize=(14, 7))
plt.plot(realized_vol.index, realized_vol * 100, label="30-day Realized Vol (SPY)", color="steelblue")
plt.plot(vix_close.index, vix_close, label="VIX (Implied Vol Proxy)", color="darkred", alpha=0.8)
plt.fill_between(
    realized_vol.index,
    realized_vol * 100,
    vix_close.reindex(realized_vol.index),
    where=(vix_close.reindex(realized_vol.index) > realized_vol * 100),
    alpha=0.2, color="green", label="Vol Risk Premium (IV > RV)",
)
plt.xlabel("Date")
plt.ylabel("Annualized Volatility (%)")
plt.title("Realized vs Implied Volatility — SPY, 2 Years")
plt.legend()
plt.grid(True, alpha=0.3)
plt.savefig(os.path.join(PLOTS_DIR, "vol_rv_vs_iv.png"), dpi=120, bbox_inches="tight")
plt.show()
print("Plot saved to plots/vol_rv_vs_iv.png")

# --- Step 5: Summary statistics ---
aligned = pd.DataFrame({
    "RV": realized_vol * 100,
    "IV": vix_close,
}).dropna()

avg_rv = aligned["RV"].mean()
avg_iv = aligned["IV"].mean()
vrp = avg_iv - avg_rv
pct_iv_above_rv = (aligned["IV"] > aligned["RV"]).mean() * 100

print(f"\nAverage realized vol:      {avg_rv:.2f}%")
print(f"Average implied vol (VIX): {avg_iv:.2f}%")
print(f"Volatility risk premium:   {vrp:.2f} vol points")
print(f"% of days IV > RV:         {pct_iv_above_rv:.1f}%")

# --- Step 6: Live options chain + IV solver vs yfinance ---
print("\n--- ATM options chain ---")
ticker = yf.Ticker("SPY")
expirations = ticker.options

target_date = end_date + timedelta(days=30)
closest_exp = min(
    expirations,
    key=lambda x: abs((datetime.strptime(x, "%Y-%m-%d") - target_date).days),
)
print(f"Using expiration: {closest_exp}")

chain = ticker.option_chain(closest_exp)
calls = chain.calls

current_spy = float(spy_close.iloc[-1])
atm_call = calls.iloc[(calls["strike"] - current_spy).abs().argsort()[:1]]
print(atm_call[["strike", "bid", "ask", "lastPrice", "impliedVolatility"]].to_string(index=False))

mid_price = (atm_call["bid"].values[0] + atm_call["ask"].values[0]) / 2
K = atm_call["strike"].values[0]
T = (datetime.strptime(closest_exp, "%Y-%m-%d") - end_date).days / 365
r = 0.05

my_iv = implied_vol(mid_price, current_spy, K, T, r, "call")
yf_iv = atm_call["impliedVolatility"].values[0]

print(f"\nMid price: ${mid_price:.2f}, K={K}, T={T:.4f}y, r={r}")
print(f"My IV:        {my_iv:.4f}  ({my_iv*100:.2f}%)" if my_iv else "My IV: None (unsolvable)")
print(f"yfinance IV:  {yf_iv:.4f}  ({yf_iv*100:.2f}%)")
if my_iv:
    print(f"Difference:   {abs(my_iv - yf_iv)*100:.2f} vol points")
