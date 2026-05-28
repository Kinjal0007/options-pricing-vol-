import os
import pathlib
import importlib.util

import numpy as np
import matplotlib.pyplot as plt

# Black-Scholes.py has a hyphen so standard import won't work — load dynamically.
_spec = importlib.util.spec_from_file_location(
    "black_scholes",
    pathlib.Path(__file__).parent / "Black-Scholes.py",
)
_bs = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_bs)

bs_call = _bs.bs_call
bs_put  = _bs.bs_put
delta   = _bs.delta
gamma   = _bs.gamma
vega    = _bs.vega
theta   = _bs.theta

# --- Base parameters (fixed across all plots) ---
K     = 100
r     = 0.05
sigma = 0.20

S_range  = np.linspace(50, 150, 200)
T_values = [0.01, 0.10, 0.50, 1.00]
T_labels = ["3 days", "1 month", "6 months", "1 year"]

PLOTS_DIR = pathlib.Path(__file__).parent / "plots"
os.makedirs(PLOTS_DIR, exist_ok=True)


def plot_curves(compute_fn, title, ylabel, fn_name):
    plt.figure(figsize=(10, 6))
    for T, label in zip(T_values, T_labels):
        Y = compute_fn(S_range, T)
        plt.plot(S_range, Y, label=f"T = {label}")
    plt.axvline(x=K, color="gray", linestyle="--", alpha=0.5, label=f"Strike K={K}")
    plt.xlabel("Underlying price S")
    plt.ylabel(ylabel)
    plt.title(title)
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.savefig(PLOTS_DIR / f"{fn_name}.png", dpi=120, bbox_inches="tight")
    plt.show()


plot_curves(
    compute_fn=lambda S, T: bs_call(S, K, T, r, sigma),
    title="Call price vs underlying, across times to expiration",
    ylabel="Call price",
    fn_name="01_call_price",
)

plot_curves(
    compute_fn=lambda S, T: bs_put(S, K, T, r, sigma),
    title="Put price vs underlying, across times to expiration",
    ylabel="Put price",
    fn_name="02_put_price",
)

plot_curves(
    compute_fn=lambda S, T: delta(S, K, T, r, sigma, "call"),
    title="Call delta vs underlying, across times to expiration",
    ylabel="Delta",
    fn_name="03_call_delta",
)

plot_curves(
    compute_fn=lambda S, T: gamma(S, K, T, r, sigma),
    title="Gamma vs underlying, across times to expiration",
    ylabel="Gamma",
    fn_name="04_gamma",
)

plot_curves(
    compute_fn=lambda S, T: theta(S, K, T, r, sigma, "call") / 365,
    title="Call theta (per day) vs underlying, across times to expiration",
    ylabel="Theta per day",
    fn_name="05_theta",
)

plot_curves(
    compute_fn=lambda S, T: vega(S, K, T, r, sigma) / 100,
    title="Vega (per 1 vol point) vs underlying, across times to expiration",
    ylabel="Vega per 1%",
    fn_name="06_vega",
)