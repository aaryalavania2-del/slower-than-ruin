"""Direct operational threshold: N_x = ln(1/alpha) / (KL * t_median) directly?
Compute it at the paper's operating point and gate it against a Monte Carlo
operational crossover (P(warned in time) = 1/2), same conventions as
run_pooled.counterfactual_fleet: agents always bet until ruin, (A-INFO) keeps
their outcomes, deadline = the fleet's own median ruin round.
"""
import math
import numpy as np

f, rho, a, b, x = 0.01, 0.25, 0.05, 0.20, 0.5
START, FLOOR, H = 100.0, 50.0, 40

KL = (0.5 + f) * math.log(1 + 2 * f) + (0.5 - f) * math.log(1 - 2 * f)
Ibar = (1 - b) * math.log((1 - b) / a) + b * math.log(b / (1 - a))
logA = math.log((1 - b) / a)          # boundary the paper's MC used (ln 16)
log1a = math.log(1 / a)               # one-sided boundary (ln 20)
L = math.log(1 / x)
D = -0.5 * math.log(1 - rho ** 2)
lam = math.log((1 + rho) / (1 - rho))
t_fluid = L / (D + f * lam)
Nstar = Ibar / (t_fluid * KL)

# exact ruin-time distribution of an always-bet agent (player wins w.p. 1/2 - f)
pw = 0.5 - f
dist = {(0, 0): 1.0}                  # (wins, losses) among survivors
ruin_pmf = np.zeros(H + 1)
for t in range(1, H + 1):
    nd = {}
    for (w, l), p in dist.items():
        for (w2, l2, q) in ((w + 1, l, pw), (w, l + 1, 1 - pw)):
            bal = START * 1.25 ** w2 * 0.75 ** l2
            if bal <= FLOOR:
                ruin_pmf[t] += p * q
            else:
                nd[(w2, l2)] = nd.get((w2, l2), 0) + p * q
    dist = nd
cdf = np.cumsum(ruin_pmf)
t_med = int(np.argmax(cdf >= 0.5))
Em = sum(min(t, t_med) * ruin_pmf[t] for t in range(1, H + 1)) + t_med * (1 - cdf[H])

print(f"KL(f)            = {KL:.6e}")
print(f"Ibar             = {Ibar:.4f}   ln16 = {logA:.4f}   ln20 = {log1a:.4f}")
print(f"fluid ruin       = {t_fluid:.3f}   median ruin round = {t_med}   P(ruin<=t_med)={cdf[t_med]:.3f}")
print(f"E[min(tau,t_med)]= {Em:.3f}")
print(f"N* (paper)       = {Nstar:.1f}")
print()
print("closed-form single-boundary thresholds  N = boundary / (KL * budget):")
for bname, B in (("ln(1/a)=ln20", log1a), ("ln((1-b)/a)=ln16 [paper MC]", logA)):
    for mname, m in (("t_median", t_med), ("E[m]", Em)):
        print(f"  {bname:<28} x {mname:<8}: {B / (KL * m):8.1f}")
print()

# ---------------- Monte Carlo operational crossover
rng = np.random.default_rng(20261120)
lw, ll = math.log(1 - 2 * f), math.log(1 + 2 * f)   # LLR per player win / loss

def p_warn(N, B, fleets=800):
    hits = 0
    for _ in range(fleets):
        wins = rng.random((N, H)) < pw
        logbal = np.cumsum(np.where(wins, math.log(1.25), math.log(0.75)), axis=1)
        ruined = logbal <= math.log(FLOOR / START)
        tau = np.where(ruined.any(1), ruined.argmax(1) + 1, H + 1)   # ruin round
        active = np.arange(1, H + 1)[None, :] <= tau[:, None]          # bets incl. ruin round
        gw = (wins & active).sum(0)
        gl = (~wins & active).sum(0)
        llr = np.cumsum(gl * ll + gw * lw)
        det = np.flatnonzero(llr >= B)
        t_det = det[0] + 1 if det.size else 0
        nr = np.array([(tau <= t).sum() for t in range(1, H + 1)])
        med = np.flatnonzero(2 * nr >= N)
        t_rm = med[0] + 1 if med.size else H
        hits += bool(t_det) and t_det <= t_rm
    return hits / fleets

def crossover(B, lo, hi):
    grid = np.linspace(lo, hi, 9).astype(int)
    ps = [p_warn(n, B) for n in grid]
    for n, p in zip(grid, ps):
        print(f"    N={n:5d}  P(warned)={p:.3f}")
    # linear interpolation at 1/2
    for i in range(len(grid) - 1):
        if ps[i] < 0.5 <= ps[i + 1]:
            return grid[i] + (0.5 - ps[i]) * (grid[i + 1] - grid[i]) / (ps[i + 1] - ps[i])
    return float("nan")

print("MC gate: boundary ln16 (should land near the paper's 1458)")
c16 = crossover(logA, 1100, 1900)
print(f"  -> N_x(ln16) ~= {c16:.0f}")
print("MC: boundary ln20 (the one-sided warning)")
c20 = crossover(log1a, 1200, 2100)
print(f"  -> N_x(ln20) ~= {c20:.0f}")
rev = log1a / (KL * t_med)
print(f"\ndirect formula {rev:.0f} vs MC {c20:.0f}: {100*(rev/c20-1):+.1f}%")
print(f"ratio to N*: formula {rev/Nstar:.2f}x, MC {c20/Nstar:.2f}x")
