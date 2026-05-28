import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from pathlib import Path

PLOTS_DIR = Path(__file__).parent / "plots"
PLOTS_DIR.mkdir(exist_ok=True)

# Parameters
S0, S1 = 746, 730
strikes = np.arange(680, 812, 2)

def iv_from_moneyness(m):
    atm = 0.18
    return np.where(m < 1.0, atm + (1.0 - m) * 2.0, atm + (m - 1.0) * 0.8)

# Today's curve
iv_today = iv_from_moneyness(strikes / S0)

# Sticky strike: same IV at each absolute strike, spot moved
iv_sticky_strike = iv_today.copy()  # IV doesn't change — spot shift is irrelevant to the curve

# Sticky delta: ATM tracks new spot — moneyness recalculated from new spot
iv_sticky_delta = iv_from_moneyness(strikes / S1)

# ── Plots ──────────────────────────────────────────────────────────────────────
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 10))
fig.suptitle("Sticky Strike vs Sticky Delta: IV Skew Evolution\nSPY drops $16 (${:.0f} → ${:.0f})".format(S0, S1), fontsize=14)

# Top: three curves
ax1.plot(strikes, iv_today * 100, color="blue", lw=2, label="Today (spot $746)")
ax1.plot(strikes, iv_sticky_strike * 100, color="red", lw=2, ls="--", label="Sticky Strike tomorrow (spot $730)")
ax1.plot(strikes, iv_sticky_delta * 100, color="green", lw=2, ls="--", label="Sticky Delta tomorrow (spot $730)")
ax1.axvline(S0, color="gray", ls="--", lw=1, label="Today spot $746")
ax1.axvline(S1, color="black", ls="--", lw=1, label="Tomorrow spot $730")
ax1.set_ylabel("Implied Volatility (%)")
ax1.set_title("Skew Curves by Strike")
ax1.legend(fontsize=9)
ax1.grid(True, alpha=0.3)
ax1.yaxis.set_major_formatter(mticker.FormatStrFormatter("%.1f%%"))

# Bottom: IV change vs today
delta_sticky_strike = (iv_sticky_strike - iv_today) * 100  # always 0
delta_sticky_delta = (iv_sticky_delta - iv_today) * 100

ax2.axhline(0, color="red", lw=1.5, ls="--", label="Sticky Strike ΔIV = 0 everywhere")
ax2.plot(strikes, delta_sticky_delta, color="green", lw=2, label="Sticky Delta ΔIV")
ax2.fill_between(strikes, delta_sticky_delta, 0, where=delta_sticky_delta > 0, alpha=0.15, color="green")
ax2.fill_between(strikes, delta_sticky_delta, 0, where=delta_sticky_delta < 0, alpha=0.15, color="red")
ax2.axvline(S0, color="gray", ls="--", lw=1)
ax2.axvline(S1, color="black", ls="--", lw=1)
ax2.set_xlabel("Strike ($)")
ax2.set_ylabel("ΔIV (percentage points)")
ax2.set_title("Change in IV at Each Strike (Tomorrow − Today)")
ax2.legend(fontsize=9)
ax2.grid(True, alpha=0.3)
ax2.yaxis.set_major_formatter(mticker.FormatStrFormatter("%.1f pp"))

plt.tight_layout()
out = PLOTS_DIR / "sticky_skew_comparison.png"
plt.savefig(out, dpi=150, bbox_inches="tight")
print(f"Saved → {out}\n")

# ── Terminal table ─────────────────────────────────────────────────────────────
key_strikes = [700, 720, 746, 760, 780]
header = f"{'Strike':>8} | {'Today':>10} | {'Stky-Strike':>12} | {'Stky-Delta':>12} | {'ΔSS':>8} | {'ΔSD':>8}"
print(header)
print("-" * len(header))
for K in key_strikes:
    m0, m1 = K / S0, K / S1
    iv0 = iv_from_moneyness(np.array([m0]))[0] * 100
    ivss = iv0  # sticky strike: unchanged
    ivsd = iv_from_moneyness(np.array([m1]))[0] * 100
    print(f"  ${K:>5} | {iv0:>9.2f}% | {ivss:>11.2f}% | {ivsd:>11.2f}% | {ivss-iv0:>+7.2f} | {ivsd-iv0:>+7.2f}")
