import numpy as np
from scipy.stats import norm

# ---- CLOCK 1: DETECTION ----
# P observes X(1..n) ~ Bern(p), p = 1/2 + f. Wants to reject H0: p=1/2.
# Two-sided test, level alpha, power 1-gamma. Exact-ish normal approximation.
def n_detect(f, alpha=0.05, power=0.80):
    if f <= 0: return np.inf
    za, zb = norm.ppf(1-alpha/2), norm.ppf(power)
    p = 0.5 + f
    return ((za*np.sqrt(0.25) + zb*np.sqrt(p*(1-p)))**2) / f**2

# ---- CLOCK 2: RUIN ----
# log-wealth drift per round under proportional staking (exact, not small-rho):
# g = p*log(1-rho) + (1-p)*log(1+rho)
def g_drift(f, rho):
    p = 0.5 + f
    return p*np.log(1-rho) + (1-p)*np.log(1+rho)

def n_ruin(f, rho, x=0.5):          # rounds to lose fraction (1-x) of wealth
    g = g_drift(f, rho)
    return np.log(1/x)/(-g) if g < 0 else np.inf

print("Ruined before you can prove you're being cheated?  (lose 50% of wealth)\n")
print(f"{'rho':>6} {'f(iota)':>8} {'edge %':>7} | {'n_detect':>9} {'n_ruin':>8} | {'winner':>12}")
for rho in (0.05, 0.20, 0.50):
    for f in (0.001, 0.005, 0.01, 0.05, 0.15):
        nd, nr = n_detect(f), n_ruin(f, rho)
        w = "RUIN FIRST" if nr < nd else "detects in time"
        print(f"{rho:>6} {f:>8} {100*f:>6.1f}% | {nd:>9.0f} {nr:>8.0f} | {w:>12}")
    print()

# ---- THE BOUNDARY: largest edge f*(rho) at which ruin still beats detection ----
def f_star(rho, x=0.5):
    lo, hi = 1e-6, 0.499
    for _ in range(200):
        mid = (lo+hi)/2
        if n_ruin(mid, rho, x) < n_detect(mid): lo = mid
        else: hi = mid
    return lo

print("EXPLOITABILITY WINDOW  f in (0, f*(rho)]  -- designer wins the race")
print(f"{'rho':>6} {'f*(rho)':>10} {'as edge %':>11}")
for rho in (0.01,0.05,0.10,0.20,0.35,0.50,0.70):
    fs = f_star(rho)
    print(f"{rho:>6} {fs:>10.4f} {100*fs:>10.2f}%")
