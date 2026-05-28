import importlib.util, os
import numpy as np
from scipy.optimize import brentq

# Black-Scholes.py has a hyphen so plain import won't work — use importlib
_spec = importlib.util.spec_from_file_location(
    "Black_Scholes",
    os.path.join(os.path.dirname(__file__), "Black-Scholes.py"),
)
_bs = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_bs)
bs_call = _bs.bs_call
bs_put = _bs.bs_put


def implied_vol(market_price, S, K, T, r, option_type="call"):
    """
    Return σ such that BS(S, K, T, r, σ) == market_price.
    Returns None if price violates arbitrage bounds or root cannot be bracketed.
    """
    discount = np.exp(-r * T)

    if option_type == "call":
        lower_bound = max(S - K * discount, 0.0)
        upper_bound = S
    else:
        lower_bound = max(K * discount - S, 0.0)
        upper_bound = K * discount

    eps = 1e-6
    if market_price < lower_bound - eps or market_price > upper_bound + eps:
        return None

    def f(sigma):
        if option_type == "call":
            return bs_call(S, K, T, r, sigma) - market_price
        return bs_put(S, K, T, r, sigma) - market_price

    try:
        return brentq(f, 0.0001, 5.0, xtol=1e-6)
    except ValueError:
        return None


if __name__ == "__main__":
    print("=" * 60)
    print("CHECK A: Round-trip accuracy")
    print("=" * 60)
    cases = [
        dict(S=100, K=100, T=1.0, r=0.05, sigma=0.25, opt="call"),
        dict(S=100, K=100, T=1.0, r=0.05, sigma=0.25, opt="put"),
        dict(S=110, K=100, T=0.5, r=0.03, sigma=0.20, opt="call"),
        dict(S=90,  K=100, T=0.5, r=0.03, sigma=0.35, opt="call"),
        dict(S=100, K=100, T=1.0, r=0.00, sigma=1.50, opt="call"),
    ]
    for c in cases:
        price_fn = bs_call if c["opt"] == "call" else bs_put
        price = price_fn(c["S"], c["K"], c["T"], c["r"], c["sigma"])
        recovered = implied_vol(price, c["S"], c["K"], c["T"], c["r"], c["opt"])
        match = "PASS" if recovered is not None and abs(recovered - c["sigma"]) < 1e-5 else "FAIL"
        print(f"  [{match}] S={c['S']:>3}, K={c['K']}, T={c['T']}, σ={c['sigma']:.2f} "
              f"({c['opt']}) → recovered σ={recovered:.8f}" if recovered else
              f"  [{match}] S={c['S']:>3}, K={c['K']}, T={c['T']}, σ={c['sigma']:.2f} "
              f"({c['opt']}) → recovered σ=None")

    print()
    print("=" * 60)
    print("CHECK B: Arbitrage-violation handling")
    print("=" * 60)
    arb_cases = [
        dict(price=5.0,   S=110, K=100, T=1.0, r=0.05, opt="call", label="call below intrinsic"),
        dict(price=105.0, S=100, K=100, T=1.0, r=0.05, opt="call", label="call above stock price"),
        dict(price=1.0,   S=100, K=110, T=1.0, r=0.05, opt="put",  label="put below intrinsic"),
    ]
    for c in arb_cases:
        result = implied_vol(c["price"], c["S"], c["K"], c["T"], c["r"], c["opt"])
        print(f"  {c['label']}: price={c['price']} → IV={result}  (expect None)")

    print()
    print("=" * 60)
    print("CHECK C: Deep OTM ill-conditioning")
    print("=" * 60)
    print("  S=100, K=150, T=1/12  (1-month, 50% OTM call)")
    print(f"  {'Market Price':>15}  {'Implied Vol':>12}")
    print(f"  {'-'*15}  {'-'*12}")
    S, K, T, r = 100, 150, 1 / 12, 0.05
    for price in [0.01, 0.05, 0.10, 0.20, 0.50, 1.00]:
        iv = implied_vol(price, S, K, T, r, "call")
        iv_str = f"{iv:.1%}" if iv is not None else "None"
        print(f"  ${price:>14.2f}  {iv_str:>12}")
    print()
    print("  Tiny price differences → huge IV swings: vega collapse in action.")

    print()
    print("=" * 60)
    print("CHECK D: Near-expiration IV unreliability")
    print("=" * 60)
    print("  ATM call: S=100, K=100, r=0.05, true σ=0.25")
    print("  Market price computed at true σ, then ±$0.01 noise added")
    print()
    print(f"  {'Time to Expiry':>18}  {'Vega':>10}  {'IV at price':>12}  {'IV at price+0.01':>18}  {'ΔIV':>10}")
    print(f"  {'-'*18}  {'-'*10}  {'-'*12}  {'-'*18}  {'-'*10}")

    bs_vega = _bs.vega
    S, K, r, true_sigma = 100, 100, 0.05, 0.25
    for label, T in [("1 year", 1.0), ("1 month", 1/12), ("1 week", 1/52),
                     ("1 day", 1/252), ("1 hour", 1/(252*6.5))]:
        price = bs_call(S, K, T, r, true_sigma)
        v = bs_vega(S, K, T, r, true_sigma)
        iv_base = implied_vol(price, S, K, T, r, "call")
        iv_nudge = implied_vol(price + 0.01, S, K, T, r, "call")
        if iv_base is not None and iv_nudge is not None:
            delta_iv = iv_nudge - iv_base
            print(f"  {label:>18}  {v:>10.4f}  {iv_base:>11.1%}  {iv_nudge:>17.1%}  {delta_iv:>+10.1%}")
        else:
            print(f"  {label:>18}  {v:>10.4f}  {'unsolvable':>12}  {'unsolvable':>18}  {'N/A':>10}")
    print()
    print("  As T→0, vega→0. A $0.01 price noise causes exploding IV error.")