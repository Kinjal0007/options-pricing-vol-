import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

PLOTS_DIR = Path(__file__).parent / "plots"
PLOTS_DIR.mkdir(exist_ok=True)


def binomial_european_call(S, K, T, r, sigma, N=100):
    """Price a European call via CRR binomial tree."""
    dt = T / N
    u = np.exp(sigma * np.sqrt(dt))
    d = 1.0 / u
    p = (np.exp(r * dt) - d) / (u - d)
    j = np.arange(N + 1)
    V = np.maximum(S * u**j * d**(N - j) - K, 0.0)
    disc = np.exp(-r * dt)
    for _ in range(N):
        V = disc * (p * V[1:] + (1 - p) * V[:-1])
    return V[0]


def binomial_european_put(S, K, T, r, sigma, N=100):
    """Price a European put via CRR binomial tree."""
    dt = T / N
    u = np.exp(sigma * np.sqrt(dt))
    d = 1.0 / u
    p = (np.exp(r * dt) - d) / (u - d)
    j = np.arange(N + 1)
    V = np.maximum(K - S * u**j * d**(N - j), 0.0)
    disc = np.exp(-r * dt)
    for _ in range(N):
        V = disc * (p * V[1:] + (1 - p) * V[:-1])
    return V[0]


def binomial_american_put(S, K, T, r, sigma, N=100):
    """Price an American put via CRR binomial tree with early-exercise check."""
    dt = T / N
    u = np.exp(sigma * np.sqrt(dt))
    d = 1.0 / u
    p = (np.exp(r * dt) - d) / (u - d)
    j = np.arange(N + 1)
    V = np.maximum(K - S * u**j * d**(N - j), 0.0)
    disc = np.exp(-r * dt)
    for step in range(N - 1, -1, -1):
        j = np.arange(step + 1)
        S_node = S * u**j * d**(step - j)
        intrinsic = np.maximum(K - S_node, 0.0)
        continuation = disc * (p * V[1:step + 2] + (1 - p) * V[:step + 1])
        V = np.maximum(intrinsic, continuation)
    return V[0]


def binomial_american_call(S, K, T, r, sigma, N=100):
    """Price an American call via CRR binomial tree with early-exercise check."""
    dt = T / N
    u = np.exp(sigma * np.sqrt(dt))
    d = 1.0 / u
    p = (np.exp(r * dt) - d) / (u - d)
    j = np.arange(N + 1)
    V = np.maximum(S * u**j * d**(N - j) - K, 0.0)
    disc = np.exp(-r * dt)
    for step in range(N - 1, -1, -1):
        j = np.arange(step + 1)
        S_node = S * u**j * d**(step - j)
        intrinsic = np.maximum(S_node - K, 0.0)
        continuation = disc * (p * V[1:step + 2] + (1 - p) * V[:step + 1])
        V = np.maximum(intrinsic, continuation)
    return V[0]


if __name__ == "__main__":
    import importlib.util, sys
    spec = importlib.util.spec_from_file_location(
        "black_scholes", Path(__file__).parent / "Black-Scholes.py"
    )
    bs_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(bs_mod)
    bs_call, bs_put = bs_mod.bs_call, bs_mod.bs_put

    S, K, T, r, sigma = 100.0, 100.0, 1.0, 0.05, 0.20
    ns = [5, 10, 25, 50, 100, 250, 500, 1000, 2000]

    # ── A. European convergence ────────────────────────────────────────────────
    bsc = bs_call(S, K, T, r, sigma)
    bsp = bs_put(S, K, T, r, sigma)

    print("\n── A. European CALL convergence ──")
    print(f"{'N':>6}  {'Binomial':>10}  {'BS':>10}  {'|Error|':>10}  {'Rel%':>8}")
    errors_call = []
    for n in ns:
        bc = binomial_european_call(S, K, T, r, sigma, N=n)
        err = abs(bc - bsc)
        errors_call.append(err)
        print(f"{n:>6}  {bc:>10.6f}  {bsc:>10.6f}  {err:>10.6f}  {err/bsc*100:>7.4f}%")

    print("\n── A. European PUT convergence ──")
    print(f"{'N':>6}  {'Binomial':>10}  {'BS':>10}  {'|Error|':>10}  {'Rel%':>8}")
    errors_put = []
    for n in ns:
        bp = binomial_european_put(S, K, T, r, sigma, N=n)
        err = abs(bp - bsp)
        errors_put.append(err)
        print(f"{n:>6}  {bp:>10.6f}  {bsp:>10.6f}  {err:>10.6f}  {err/bsp*100:>7.4f}%")

    # log-log convergence plot
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.loglog(ns, errors_call, "o-b", label="European Call error")
    ax.loglog(ns, errors_put,  "s-r", label="European Put error")
    ref = [errors_call[0] * ns[0] / n for n in ns]
    ax.loglog(ns, ref, "--k", alpha=0.5, label="O(1/N) reference")
    ax.set_xlabel("N (steps)")
    ax.set_ylabel("Absolute error vs Black-Scholes")
    ax.set_title("CRR Binomial Tree Convergence")
    ax.legend()
    ax.grid(True, which="both", alpha=0.3)
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "binomial_convergence.png", dpi=150, bbox_inches="tight")
    print(f"\nSaved → plots/binomial_convergence.png")

    # ── B. American vs European premium ───────────────────────────────────────
    print("\n── B. American vs European (N=500) ──")
    N500 = 500
    eu_call = binomial_european_call(S, K, T, r, sigma, N=N500)
    am_call = binomial_american_call(S, K, T, r, sigma, N=N500)
    eu_put  = binomial_european_put(S, K, T, r, sigma, N=N500)
    am_put  = binomial_american_put(S, K, T, r, sigma, N=N500)

    call_match = abs(am_call - eu_call) < 1e-3
    put_premium = am_put > eu_put
    print(f"  European call:  {eu_call:.6f}")
    print(f"  American call:  {am_call:.6f}  → {'PASS' if call_match else 'FAIL'} (am_call ≈ eu_call)")
    print(f"  European put:   {eu_put:.6f}")
    print(f"  American put:   {am_put:.6f}  → {'PASS' if put_premium else 'FAIL'} (am_put > eu_put)")
    print(f"  Early exercise premium (put): {am_put - eu_put:.6f}")

    # ── C. Early exercise across moneyness ────────────────────────────────────
    print("\n── C. Early exercise premium across moneyness (N=500) ──")
    print(f"{'S':>6}  {'EU Put':>10}  {'AM Put':>10}  {'Premium':>10}")
    for s in [70, 80, 90, 100, 110, 120, 130]:
        ep = binomial_european_put(s, K, T, r, sigma, N=500)
        ap = binomial_american_put(s, K, T, r, sigma, N=500)
        print(f"{s:>6}  {ep:>10.6f}  {ap:>10.6f}  {ap - ep:>10.6f}")

    # ── D. Single-step sanity check ───────────────────────────────────────────
    print("\n── D. Single-step sanity check (N=1) ──")
    n1 = binomial_european_call(100, 100, 1.0, 0.05, 0.20, N=1)
    print(f"  Hand-computed: ~12.15,  Code output: {n1:.4f}")
