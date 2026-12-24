"""
T2: closed-form derivation of the collective detection threshold N*.

Companion to the algebra in DERIVATION_T2.md. Nothing here is simulation-only:
Parts 1-3 are symbolic (sympy), Parts 4-7 are Monte Carlo checks of the symbolic
result. Run:  python3 test_T2_Nstar_closed_form.py

MODEL (as fixed in Phase 1 / T1)
  Per round an agent observes X in {D-win, P-win}.  H0: P(D-win)=1/2 (fair).
                                                    H1: P(D-win)=p=1/2+f.
  Wealth is staked proportionally at fraction rho: W <- W(1-rho) on a D-win,
  W <- W(1+rho) on a P-win.

STANDING ASSUMPTION (A-INFO), stated explicitly per the Phase-2 brief:
  Pooling requires the INFORMATION to survive to detection time, not a living
  agent.  An agent's pre-ruin observations still count toward the pooled
  log-likelihood ratio after that agent is ruined.  Without (A-INFO) a ruined
  agent's evidence evaporates and the budget identity in Part 1 is false.
"""
import sys
import numpy as np
import sympy as sp
from scipy.stats import invgauss

RESULTS = []
def check(name, ok, detail=""):
    RESULTS.append((name, bool(ok)))
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f"  {detail}" if detail else ""))

def rule(t): print("\n" + "=" * 78 + f"\n{t}\n" + "=" * 78)

# --------------------------------------------------------------------------
# Design primitives.  a = type-I error, b = type-II error, x = ruin fraction
# (agent is "ruined" when wealth falls to x*W0).  Values from Phase 1.
# --------------------------------------------------------------------------
A_, B_, X_ = 0.05, 0.20, 0.5

rule("PART 1  SYMBOLIC: the two clocks, the pooling step, and N*")

f, rho, N, x, a, b, t, n = sp.symbols('f rho N x a b t n', positive=True)
p = sp.Rational(1, 2) + f

# ---- Clock 1, single agent.  Per-observation log-likelihood ratio ----------
#   D-win: log((1/2+f)/(1/2)) = log(1+2f)    P-win: log((1/2-f)/(1/2)) = log(1-2f)
ell_win, ell_lose = sp.log(2 * p), sp.log(2 * (1 - p))
D_kl = sp.simplify(p * ell_win + (1 - p) * ell_lose)          # E_1[LLR increment]

# Wald boundaries and the ASN numerator I = E_1[LLR at the stopping time].
A_up, B_lo = sp.log((1 - b) / a), sp.log(b / (1 - a))
I_asn = (1 - b) * A_up + b * B_lo          # Wald ASN numerator (mean stop level)
I_one = A_up                               # one-sided first passage to A only

# ---- STEP 2 OF THE BRIEF: write the pooling out, do not assert it ---------
# N agents, streams conditionally independent given the hypothesis.  The joint
# likelihood factorises, so the joint LLR is the SUM of the individual LLRs:
#
#   Lambda_N(t) = log [ prod_i prod_s P1(X^i_s) / prod_i prod_s P0(X^i_s) ]
#               = sum_{i=1}^{N} sum_{s=1}^{t} ell(X^i_s).
#
# Linearity of expectation (no independence needed for THIS step, only for the
# factorisation above) then gives the drift:
#
#   E_1[Lambda_N(t)] = sum_i sum_s E_1[ell] = N * t * D_kl.
#
# Verified symbolically as a finite double sum rather than asserted:
i_, s_ = sp.symbols('i s', integer=True, positive=True)
pooled_drift = sp.simplify(sp.Sum(sp.Sum(D_kl, (s_, 1, t)), (i_, 1, N)).doit())
check("pooled LLR drift E[Lambda_N(t)] = N*t*D(f)  (double sum evaluated)",
      sp.simplify(pooled_drift - N * t * D_kl) == 0, f"= {sp.simplify(pooled_drift)}")

# Consequence: the pooled SPRT keeps the SAME boundaries (the error spec is on
# the decision, not per agent), so Wald's identity I = E[T]*drift gives
#   E[T_det(N)] = I/(N*D) = n_det(1)/N.        <-- the "N times faster" claim
n_det_1 = I_asn / D_kl
n_det_N = I_asn / (N * D_kl)
check("E[T_det(N)] = n_det(1)/N  (evidence accrues N times faster)",
      sp.simplify(n_det_N - n_det_1 / N) == 0)

# ---- Clock 2, single agent: log-wealth drift ------------------------------
g = p * sp.log(1 - rho) + (1 - p) * sp.log(1 + rho)
# Regroup into an even "volatility drag" part and an odd "tilt" part:
V = -sp.log(1 - rho**2)                    # drag,  even in rho, present at f=0
Lam = sp.log((1 + rho) / (1 - rho))        # tilt,  odd in rho
Rdecay = V / 2 + f * Lam                   # = -g, the per-round decay of log W
check("-g = V(rho)/2 + f*Lam(rho)  with V=-log(1-rho^2), Lam=log((1+rho)/(1-rho))",
      all(abs(float((-g - Rdecay).subs({f: ff, rho: rr}))) < 1e-14
          for ff in (0.001, 0.05, 0.2, 0.45) for rr in (0.01, 0.1, 0.5, 0.9)))

n_ruin = sp.log(1 / x) / Rdecay            # fluid time for log W to fall to log x

# ---- STEP 3 OF THE BRIEF: solve n_det(1)/N = n_ruin for N ------------------
Nstar_eq = sp.Eq(n_det_1 / N, n_ruin)
Nstar = sp.solve(Nstar_eq, N)[0]
check("solve n_det(1)/N = n_ruin  =>  N* = n_det(1)/n_ruin",
      sp.simplify(Nstar - n_det_1 / n_ruin) == 0)

# Equivalent and more revealing under (A-INFO): an information-BUDGET identity.
# One agent's lifetime evidence budget is n_ruin * D nats; detection needs I.
check("equivalent budget form  N* = I / (n_ruin * D(f))",
      sp.simplify(Nstar - I_asn / (n_ruin * D_kl)) == 0)

Nstar_explicit = (I_asn / sp.log(1 / x)) * Rdecay / D_kl
check("N* closed form  =  [I/log(1/x)] * (V/2 + f*Lam) / D(f)",
      sp.simplify(Nstar - Nstar_explicit) == 0)

print("\n  N*(f,rho; a,b,x) =")
sp.pprint(sp.simplify(Nstar_explicit), use_unicode=True)

# ---- CIRCULARITY CHECK (the project checklist standing check 2) ----------
prims = {f, rho, x, a, b}
check("no circularity: N* depends only on primitives {f,rho,a,b,x}, not on itself",
      Nstar_explicit.free_symbols <= prims,
      f"free symbols = {sorted(map(str, Nstar_explicit.free_symbols))}")
# and the horizon at which the race is called back out of N* must reproduce n_ruin
check("round trip: substituting N* back gives n_det(1)/N* == n_ruin (not an identity in disguise)",
      sp.simplify(n_det_1 / Nstar_explicit - n_ruin) == 0)

rule("PART 2  SYMBOLIC: the exact constant multiplying rho^2/f^2")

ser_D = sp.series(D_kl, f, 0, 7)
ser_R = sp.series(sp.expand(Rdecay.subs(f, f)), rho, 0, 5)
print(f"  D(f)   = {ser_D}")
print(f"  -g     = {ser_R}")
check("D(f) = 2f^2 + (4/3)f^4 + O(f^6)",
      sp.simplify(ser_D.removeO() - (2 * f**2 + sp.Rational(4, 3) * f**4
                                     + sp.Rational(32, 15) * f**6)) == 0)
check("-g = rho^2/2 + 2*f*rho + rho^4/4 + (2/3)*f*rho^3 + O(6)",
      sp.simplify(ser_R.removeO() - (rho**2 / 2 + 2 * f * rho + rho**4 / 4
                                     + sp.Rational(2, 3) * f * rho**3)) == 0)

# Leading order: drag/2 over 2f^2, i.e. (rho^2/2)/(2 f^2) = rho^2/(4 f^2).
Ibar = sp.symbols('Ibar', positive=True)
Nstar_I = (Ibar / sp.log(1 / x)) * Rdecay / D_kl
C_sym = sp.simplify(sp.limit(sp.limit((Nstar_I * f**2 / rho**2).subs(f, rho**2), rho, 0), rho, 0))
check("C := lim_{rho->0, f/rho->0} N* f^2/rho^2 = Ibar / (4 log(1/x))",
      sp.simplify(C_sym - Ibar / (4 * sp.log(1 / x))) == 0, f"C = {C_sym}")

# Relative correction, expanded jointly with f = eps^2*s, rho = eps*r.
eps, s_, r_ = sp.symbols('epsilon s r', positive=True)
ratio = sp.simplify(Nstar_I / ((Ibar / (4 * sp.log(1 / x))) * rho**2 / f**2))
corr = sp.expand(sp.simplify(sp.series(ratio.subs({f: eps**2 * s_, rho: eps * r_}),
                                       eps, 0, 4).removeO()))
check("N* = C*(rho^2/f^2)*[1 + 4f/rho + rho^2/2 + (4/3)f*rho + ...]",
      sp.simplify(corr.subs({eps: 1, s_: f, r_: rho})
                  - (1 + 4 * f / rho + rho**2 / 2 + sp.Rational(4, 3) * f * rho)) == 0,
      f"correction = {corr.subs({eps:1, s_:f, r_:rho})}")

# Exact constants at the Phase-1 design point (a,b,x) = (1/20, 1/5, 1/2).
sub = {a: sp.Rational(1, 20), b: sp.Rational(1, 5), x: sp.Rational(1, 2)}
C_asn = sp.simplify((I_asn / (4 * sp.log(1 / x))).subs(sub))
C_one = sp.simplify((I_one / (4 * sp.log(1 / x))).subs(sub))
print(f"\n  at a=1/20, b=1/5, x=1/2:")
print(f"    Wald ASN numerator  Ibar = {sp.simplify(I_asn.subs(sub))} = {float(I_asn.subs(sub)):.9f}")
print(f"    C (ASN)        = {sp.simplify(C_asn)}  = {float(C_asn):.9f}")
print(f"    C (one-sided)  = {sp.simplify(C_one)}  = {float(C_one):.9f}")
check("C_ASN = (18*log2 - log19)/(20*log2) exactly",
      sp.simplify(sp.expand_log(C_asn - (18 * sp.log(2) - sp.log(19))
                                / (20 * sp.log(2)), force=True)) == 0)
check("C_one = log((1-b)/a)/(4 log(1/x)) = 1 exactly here (log16 = 4log2 coincidence)",
      sp.simplify(C_one - 1) == 0)

# --------------------------------------------------------------------------
# numeric versions of everything above
# --------------------------------------------------------------------------
Ai, Bi = np.log((1 - B_) / A_), np.log(B_ / (1 - A_))
IBAR_ASN, IBAR_ONE = (1 - B_) * Ai + B_ * Bi, Ai
LOGX = np.log(1 / X_)
nD    = lambda ff: (0.5 + ff) * np.log(1 + 2 * ff) + (0.5 - ff) * np.log(1 - 2 * ff)
nR    = lambda ff, rr: -0.5 * np.log(1 - rr**2) + ff * np.log((1 + rr) / (1 - rr))
nruin = lambda ff, rr: LOGX / nR(ff, rr)
ndet  = lambda ff, I=IBAR_ASN: I / nD(ff)
NSTAR = lambda ff, rr, I=IBAR_ASN: ndet(ff, I) / nruin(ff, rr)

rule("PART 3  REGIME: where does rho^2/f^2 actually hold?")
print("  -g = rho^2/2 (drag) + 2 f rho (tilt).  Drag dominates iff f < rho/4.")
print("  Below rho/4:  N* ~ C rho^2/f^2.      Above rho/4:  N* ~ [Ibar/(2 log(1/x))] * rho/f.")
print(f"\n  {'rho':>6}{'f':>9}{'4f/rho':>9}{'N* exact':>12}{'C rho^2/f^2':>13}{'rel err':>9}")
ok_lo, ok_hi = [], []
for rr in (0.05, 0.1, 0.2):
    for ff in (0.0002, 0.001, 0.005, 0.02, 0.05):
        ex = NSTAR(ff, rr); lead = float(C_asn) * rr**2 / ff**2
        rel = lead / ex - 1
        (ok_lo if 4 * ff / rr < 0.1 else ok_hi).append(abs(rel))
        print(f"  {rr:>6}{ff:>9}{4*ff/rr:>9.3f}{ex:>12.2f}{lead:>13.2f}{rel:>9.1%}")
check("leading constant accurate to <12% whenever 4f/rho < 0.1 (drag-dominated)",
      max(ok_lo) < 0.12, f"max rel err = {max(ok_lo):.1%}")
check("leading constant FAILS (>20% err) once 4f/rho >~ 0.4 -- scaling is regime-restricted",
      max(ok_hi) > 0.20, f"max rel err = {max(ok_hi):.1%}")

# The T1 window is much wider than the drag regime.
from scipy.optimize import brentq
print(f"\n  T1 exploitability window vs the drag regime  (f* solves N*=1):")
print(f"  {'rho':>6}{'f*(rho)':>12}{'rho/4':>10}{'f*/(rho/4)':>12}")
ratios = []
for rr in (0.01, 0.05, 0.1, 0.2):
    fs = brentq(lambda ff: NSTAR(ff, rr) - 1, 1e-5, 0.4999)
    ratios.append(fs / (rr / 4))
    print(f"  {rr:>6}{fs:>12.5f}{rr/4:>10.5f}{fs/(rr/4):>12.2f}")
check("f*(rho) >> rho/4: the rho^2/f^2 regime is a STRICT SUB-WINDOW of T1",
      min(ratios) > 5, f"f*/(rho/4) >= {min(ratios):.1f}")

# --------------------------------------------------------------------------
def race(N, rr, ff, reps, T, seed):
    """Streaming pooled SPRT + agent-0 wealth. O(reps) memory, so T can be large
    enough that censoring is negligible -- a truncated horizon biases E[T_det]
    downward and would fake a violation of Wald's identity."""
    r = np.random.default_rng(seed)
    p_ = 0.5 + ff
    l1, l0 = np.log(2 * p_), np.log(2 * (1 - p_))
    up, dn = np.log(1 - rr), np.log(1 + rr)
    logx = np.log(X_)
    llr = np.zeros(reps); lw = np.zeros(reps)
    det = np.full(reps, T + 1, np.int64); ru = np.full(reps, T + 1, np.int64)
    lam_at = np.zeros(reps)
    for tt in range(1, T + 1):
        a0 = r.random(reps) < p_
        k = a0.astype(np.int64) + (r.binomial(N - 1, p_, reps) if N > 1 else 0)
        llr += k * l1 + (N - k) * l0
        lw += np.where(a0, up, dn)
        nd = (det > T) & (llr >= Ai)
        det[nd] = tt; lam_at[nd] = llr[nd]
        nr = (ru > T) & (lw <= logx)
        ru[nr] = tt
        if (det <= T).all() and (ru <= T).all():
            break
    return det, ru, lam_at

def pooled_llr_at(N, rr, ff, horizon, reps, seed):
    """E[Lambda_N(H)] by direct draw: total D-wins over N*H observations."""
    r = np.random.default_rng(seed)
    p_ = 0.5 + ff
    tot = N * horizon
    K = r.binomial(tot, p_, reps)
    return (K * np.log(2 * p_) + (tot - K) * np.log(2 * (1 - p_))).mean()

rule("PART 4  MONTE CARLO: does the pooling step (Part 1) actually hold?")
RR, FF, REPS = 0.2, 0.05, 40000
print(f"  rho={RR}, f={FF}, reps={REPS}.  Wald identity: E[Lambda_T] = N*D*E[T].")
print(f"  {'N':>5}{'E[T_det]':>11}{'A/(N D)':>10}{'E[Lam_T]':>10}{'overshoot':>11}"
      f"{'cens.':>8}{'Wald ratio':>12}")
wald = []
for Nn in (5, 10, 20, 32, 50, 80):
    T = int(25 * Ai / (Nn * nD(FF))) + 100          # 25x the mean -> censoring ~0
    det, _, lam_at = race(Nn, RR, FF, REPS, T, 100 + Nn)
    cens = float((det > T).mean())
    fin = det <= T
    ET, lam = det[fin].mean(), lam_at[fin].mean()
    ratio = lam / (Nn * nD(FF) * ET)
    wald.append(abs(ratio - 1))
    print(f"  {Nn:>5}{ET:>11.2f}{Ai/(Nn*nD(FF)):>10.2f}{lam:>10.3f}{lam-Ai:>11.3f}"
          f"{cens:>8.2%}{ratio:>12.4f}")
check("Wald identity E[Lambda_T] = N*D(f)*E[T_det] holds to <1%  (pooling is linear in N)",
      max(wald) < 0.01, f"max |ratio-1| = {max(wald):.4f}")
print("  NB overshoot grows with N: the effective boundary is A + eps_N, not A.")
print("      eps_N -> 0 only as rho -> 0 (per-round pooled step ~ 2*sqrt(C)*rho at N=N*).")

rule("PART 5  MONTE CARLO: the closed form itself (evidence-budget identity)")
print("  N* is defined by: N agents' pooled evidence at the ruin horizon equals Ibar.")
print("  Test E[Lambda_N(n_ruin)] == Ibar at N = N*, over a parameter sweep.\n")
print(f"  {'rho':>6}{'f':>8}{'n_ruin':>9}{'N*':>10}{'E[Lam] MC':>11}{'Ibar':>8}{'rel err':>9}")
budget = []
for rr, ff in ((0.2, 0.05), (0.2, 0.02), (0.1, 0.02), (0.1, 0.005), (0.05, 0.005)):
    ns = NSTAR(ff, rr)
    H = int(round(nruin(ff, rr)))
    Nn = max(1, int(round(ns)))
    raw = pooled_llr_at(Nn, rr, ff, H, 200000, 7)
    # scale the MC mean from the integer horizon H and integer N back to (n_ruin, N*)
    mc = raw * (nruin(ff, rr) / H) * (ns / Nn)
    rel = mc / IBAR_ASN - 1
    budget.append(abs(rel))
    print(f"  {rr:>6}{ff:>8}{nruin(ff,rr):>9.2f}{ns:>10.2f}{mc:>11.4f}{IBAR_ASN:>8.4f}{rel:>9.2%}")
check("evidence-budget identity matches MC to within simulation noise (<1.5%)",
      max(budget) < 0.015, f"max rel err = {max(budget):.2%}")

rule("PART 6  MONTE CARLO: the race, and why it sits ABOVE the deterministic N*")
print("  Existing sim measures P(pooled detection before agent-0 ruin). The 50%")
print("  crossing is a DIFFERENT quantity from the deterministic balance. Decompose.\n")
TMAX = 20000
_, ru, _ = race(1, RR, FF, REPS, TMAX, 11)
ru_med, ru_mean = float(np.median(ru)), float(ru[ru <= TMAX].mean())
print(f"  ruin clock:  fluid n_ruin = {nruin(FF,RR):.2f}   MC mean = {ru_mean:.2f}   MC median = {ru_med:.2f}")

grid, probs = [1, 5, 10, 20, 32, 44, 50, 64, 80, 120, 200], []
for Nn in grid:
    det, rux, _ = race(Nn, RR, FF, 20000, 3000, 500 + Nn)
    probs.append(float((det < rux).mean()))
    print(f"    N={Nn:>4}  P(warned in time) = {probs[-1]:6.1%}")
pa = np.array(probs)
j = int(np.argmax(pa >= 0.5))
Ncross = np.interp(0.5, pa[j-1:j+1], np.array(grid, float)[j-1:j+1])
ns_one = NSTAR(FF, RR, IBAR_ONE)
print(f"\n  MC 50% crossing        N_50  = {Ncross:.1f}")
print(f"  closed form (one-sided) N*   = {ns_one:.1f}      N_50/N* = {Ncross/ns_one:.2f}")
print(f"  closed form (Wald ASN)  N*   = {NSTAR(FF,RR):.1f}")
print(f"    gap factor 1  fluid ruin / median ruin      = {nruin(FF,RR)/ru_med:.3f}")
print(f"    gap factor 2  LLR overshoot at the boundary = {1 + (0.48/Ai):.3f}  (approx, from Part 4)")
check("closed-form N* predicts the MC race crossing to within a factor of 1.6",
      0.6 < Ncross / ns_one < 1.6, f"N_50/N* = {Ncross/ns_one:.2f}")
check("the race crossing lies ABOVE the deterministic N* (both corrections push up)",
      Ncross > ns_one)

rule("PART 7  MEAN vs MEDIAN (the project checklist standing check 3)")
print("  E[W(t)] decays at rate -log(1-2 rho f): pure tilt, NO volatility drag.")
print("  Typical (log) wealth decays at rate rho^2/2 + 2 f rho.  Different EXPONENT:\n")
print(f"  {'rho':>6}{'f':>8}{'N* typical':>13}{'N* mean-W':>12}{'ratio':>9}   scaling")
rats = []
for rr in (0.1, 0.2):
    for ff in (0.001, 0.01, 0.05):
        nm = ndet(ff) / (LOGX / -np.log(1 - 2 * rr * ff))
        nt = NSTAR(ff, rr)
        rats.append(nt / nm)
        print(f"  {rr:>6}{ff:>8}{nt:>13.2f}{nm:>12.2f}{nt/nm:>9.2f}   rho^2/f^2 vs rho/f")
check("mean-wealth ruin gives Theta(rho/f), NOT Theta(rho^2/f^2): ratio diverges as f->0",
      max(rats) / min(rats) > 10,
      f"ratio spans [{min(rats):.2f}, {max(rats):.2f}] -- the exponent is notion-dependent")

print("\n  The fluid n_ruin is the MEAN ruin time, not the median. In the drag-dominated")
print("  diffusion limit the ruin time is inverse-Gaussian with shape/mean ratio")
print("  lambda/m = log(1/x)*(1/2 + 2f/rho)  ->  log(1/x)/2, independent of rho and f.")
print(f"\n  {'rho':>7}{'f':>9}{'lam/m':>9}{'pred log(1/x)/2':>17}{'IG median/mean':>16}")
shapes, meds = [], []
for rr, ff in ((0.2, 0.05), (0.1, 0.01), (0.05, 0.002), (0.02, 0.0005), (0.01, 0.0001)):
    p_ = 0.5 + ff
    mu = nR(ff, rr); s2 = p_ * (1 - p_) * np.log((1 + rr) / (1 - rr))**2
    m = LOGX / mu; lam = LOGX**2 / s2
    med = invgauss.median(mu=m / lam, scale=lam)
    shapes.append(lam / m); meds.append(med / m)
    print(f"  {rr:>7}{ff:>9}{lam/m:>9.4f}{LOGX/2:>17.4f}{med/m:>16.4f}")
check("IG shape ratio -> log(1/x)/2 as rho->0 with f/rho->0 (universal in x alone)",
      abs(shapes[-1] - LOGX / 2) < 0.02, f"lam/m = {shapes[-1]:.4f} vs {LOGX/2:.4f}")
check("median ruin time / mean ruin time -> a constant ~0.448 != 1 (does NOT vanish)",
      abs(meds[-1] - 0.448) < 0.02 and abs(meds[-1] - 1) > 0.4,
      f"median/mean -> {meds[-1]:.4f}")

# --------------------------------------------------------------------------
rule("SUMMARY")
bad = [nm for nm, ok in RESULTS if not ok]
for nm, ok in RESULTS:
    print(f"  {'PASS' if ok else 'FAIL'}  {nm}")
print(f"\n  {len(RESULTS)-len(bad)}/{len(RESULTS)} checks passed.")
if bad:
    print("  OVERALL: FAIL"); sys.exit(1)
print("""
  OVERALL: PASS

  N*(f,rho) = [Ibar(a,b)/log(1/x)] * [ -log(1-rho^2)/2 + f*log((1+rho)/(1-rho)) ]
                                   / [ (1/2+f)log(1+2f) + (1/2-f)log(1-2f) ]

  and, for f << rho/4,   N* = C * rho^2/f^2 * [1 + 4f/rho + rho^2/2 + ...],
  C = Ibar/(4 log(1/x)) = (18 log2 - log19)/(20 log2) = 0.687603624...  at (a,b,x)=(1/20,1/5,1/2).
""")
