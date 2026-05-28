import numpy as np
# pyrefly: ignore [missing-import]
from scipy.stats import norm


def _d1_d2(S, K, T, r, sigma):
    """Compute d1 and d2. Used by every other function."""
    d1 = (np.log(S / K) + (r + 0.5 * sigma ** 2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)
    return d1, d2


def bs_call(S, K, T, r, sigma):
    """European call price."""
    d1, d2 = _d1_d2(S, K, T, r, sigma)
    return S * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2)


def bs_put(S, K, T, r, sigma):
    """European put price."""
    d1, d2 = _d1_d2(S, K, T, r, sigma)
    return K * np.exp(-r * T) * norm.cdf(-d2) - S * norm.cdf(-d1)


def delta(S, K, T, r, sigma, option_type="call"):
    """Δ - sensitivity to underlying price."""
    d1, _ = _d1_d2(S, K, T, r, sigma)
    if option_type == "call":
        return norm.cdf(d1)
    return norm.cdf(d1) - 1


def gamma(S, K, T, r, sigma):
    """Γ - sensitivity of delta to underlying."""
    d1, _ = _d1_d2(S, K, T, r, sigma)
    return norm.pdf(d1) / (S * sigma * np.sqrt(T))


def vega(S, K, T, r, sigma):
    """ν - sensitivity to volatility. Returns per 1.0 sigma change."""
    d1, _ = _d1_d2(S, K, T, r, sigma)
    return S * norm.pdf(d1) * np.sqrt(T)


def theta(S, K, T, r, sigma, option_type="call"):
    """Θ - sensitivity to time. Returns per year of decay."""
    d1, d2 = _d1_d2(S, K, T, r, sigma)
    decay = -S * norm.pdf(d1) * sigma / (2 * np.sqrt(T))
    if option_type == "call":
        return decay - r * K * np.exp(-r * T) * norm.cdf(d2)
    return decay + r * K * np.exp(-r * T) * norm.cdf(-d2)


def rho(S, K, T, r, sigma, option_type="call"):
    """ρ - sensitivity to interest rate. Returns per 1.0 r change."""
    _, d2 = _d1_d2(S, K, T, r, sigma)
    if option_type == "call":
        return K * T * np.exp(-r * T) * norm.cdf(d2)
    return -K * T * np.exp(-r * T) * norm.cdf(-d2)


if __name__ == "__main__":
    S, K, T, r, sigma = 100, 100, 1.0, 0.05, 0.20

    C = bs_call(S, K, T, r, sigma)
    P = bs_put(S, K, T, r, sigma)

    print(f"Call price : {C:.4f}")
    print(f"Put price  : {P:.4f}")

    parity_lhs = C - P
    parity_rhs = S - K * np.exp(-r * T)
    print(f"\nPut-call parity  C - P = {parity_lhs:.6f}")
    print(f"                 S - Ke^(-rT) = {parity_rhs:.6f}")
    assert abs(parity_lhs - parity_rhs) < 1e-10, "Put-call parity violated"
    print("Put-call parity: PASS")

    print(f"\nGreeks (call):")
    print(f"  Delta : {delta(S, K, T, r, sigma, 'call'):.4f}")
    print(f"  Gamma : {gamma(S, K, T, r, sigma):.4f}")
    print(f"  Vega  : {vega(S, K, T, r, sigma):.4f}")
    print(f"  Theta : {theta(S, K, T, r, sigma, 'call'):.4f}")
    print(f"  Rho   : {rho(S, K, T, r, sigma, 'call'):.4f}")

    print(f"\nGreeks (put):")
    print(f"  Delta : {delta(S, K, T, r, sigma, 'put'):.4f}")
    print(f"  Gamma : {gamma(S, K, T, r, sigma):.4f}")
    print(f"  Vega  : {vega(S, K, T, r, sigma):.4f}")
    print(f"  Theta : {theta(S, K, T, r, sigma, 'put'):.4f}")
    print(f"  Rho   : {rho(S, K, T, r, sigma, 'put'):.4f}")

    # Deep ITM call delta should be close to 1
    deep_itm_delta = delta(200, 100, 1.0, 0.05, 0.20, "call")
    assert deep_itm_delta > 0.99, f"Deep ITM delta unexpected: {deep_itm_delta}"
    print("\nDeep ITM delta check: PASS")
