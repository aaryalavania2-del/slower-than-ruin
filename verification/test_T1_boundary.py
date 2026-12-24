"""T1 exploitability boundary f*(rho): where ruin stops beating SPRT detection.

WHY THIS FILE EXISTS
    test_sprt_and_pooling.py::test_T1_solo_always_loses FAILED at (f=0.15, rho=0.05).
    That was not a bug in the test. T1 as stated ("the solo agent is always ruined
    before SPRT decides") is FALSE. It is true only on a window f < f*(rho), and
    (0.15, 0.05) sits just outside it -- f*(0.05) = 0.14713.

THE TWO CLOCKS (both exact, no small-rho expansion)
    Detection.  P observes X(1),X(2),... ~ Bern(p), p = 1/2 + f, and runs an SPRT of
    H0: p=1/2 against H1: p=1/2+f at levels (a, b). Wald's expected sample number
    under H1 is
        n_SPRT(f) = C / KL(f),
        C  = (1-b)*ln((1-b)/a) + b*ln(b/(1-a)),
        KL(f) = (1/2+f)*ln(1+2f) + (1/2-f)*ln(1-2f).
    Ruin.  Proportional staking of fraction rho. Log-wealth drift per round is
        g(f,rho) = p*ln(1-rho) + (1-p)*ln(1+rho) = -[ D(rho) + f*lam(rho) ],
        D(rho)   = -ln(1-rho^2)/2        (volatility drag, the f-independent term)
        lam(rho) = ln((1+rho)/(1-rho))   (drift per unit edge)
    so the time for the typical path to fall to x*W0 is
        t_ruin(f,rho) = L / (D(rho) + f*lam(rho)),   L = ln(1/x).

THE BOUNDARY
    Ruin beats detection  <=>  t_ruin < n_SPRT  <=>  Psi(f;rho) < 0, where
        Psi(f;rho) = L*KL(f) - C*[ D(rho) + f*lam(rho) ].
    Psi is strictly convex in f with Psi(0;rho) = -C*D(rho) < 0, so it has AT MOST
    ONE root on (0,1/2). Let
        rho_c = 1 - 2^(-L/C).
    (i)  rho >= rho_c: Psi < 0 on all of (0,1/2). Ruin wins for every edge; f* := 1/2.
    (ii) rho <  rho_c: unique root f*(rho) in (0,1/2), and t_ruin < n_SPRT <=> f < f*(rho).
    Small-rho:  f*(rho) = kappa*rho + O(rho^2),  kappa = (C + sqrt(C*(C+L))) / (2L).

MEAN vs MEDIAN (the project checklist standing check 3) -- read this before quoting f*.
    n_SPRT is a MEAN (Wald's E_1[N], overshoot ignored); t_ruin is the deterministic
    drift-crossing time, which is neither the mean nor the median first passage: at
    rho=0.2, f=0.05 it reads 17.04 rounds against an MC mean of 19.62 and an MC median
    of 13.00 (test_T2_Nstar_closed_form.py PART 6). So f*(rho) compares TIMESCALES, not
    the two random stopping times on a path, and its conservatism rests on measurement,
    not on a moment label. Section 6 measures the gap by pathwise simulation: the
    pathwise boundary, where P(detect before ruin) = 1/2, sits at ~1.27 * f*(rho).
    f*(rho) is therefore a CONSERVATIVE sufficient condition, the safe direction for T1.
"""
import numpy as np, sympy as sp
from scipy.optimize import brentq

ALPHA, BETA_II, XRUIN = 0.05, 0.20, 0.5          # SPRT type-I, type-II, ruin threshold
A_W  = np.log((1 - BETA_II) / ALPHA)
B_W  = np.log(BETA_II / (1 - ALPHA))
C    = (1 - BETA_II) * A_W + BETA_II * B_W       # Wald ESN numerator
L    = np.log(1 / XRUIN)
FAIL = []

def KL(f):    p = 0.5 + f; return p * np.log(2 * p) + (1 - p) * np.log(2 * (1 - p))
def drag(r):  return -0.5 * np.log(1 - r ** 2)
def lam(r):   return np.log((1 + r) / (1 - r))
def n_sprt(f):        return C / KL(f)
def t_ruin(f, r):     return L / (drag(r) + f * lam(r))
def Psi(f, r):        return L * KL(f) - C * (drag(r) + f * lam(r))

RHO_C = 1 - 2 ** (-L / C)
KAPPA = (C + np.sqrt(C * (C + L))) / (2 * L)

def f_star(rho):
    """Exact boundary. Returns 0.5 when rho >= rho_c (window is all of (0,1/2))."""
    if rho >= RHO_C: return 0.5
    return brentq(lambda f: Psi(f, rho), 1e-14, 0.5 - 1e-14, xtol=1e-15, rtol=8.9e-16)

def check(name, ok, detail=""):
    print(f"    [{'ok ' if ok else 'FAIL'}] {name}" + (f"   {detail}" if detail else ""))
    if not ok: FAIL.append(name)

# ---------------------------------------------------------------- 1. symbolic
print("=" * 78)
print(f"1. SYMBOLIC DERIVATION   (a={ALPHA}, b={BETA_II}, x={XRUIN}"
      f"  ->  C={C:.6f}, L={L:.6f})")
print("=" * 78)
sf = sp.Symbol('f', positive=True); sr = sp.Symbol('rho', positive=True)
sC = sp.Symbol('C', positive=True); sL = sp.Symbol('L', positive=True)
sKL   = (sp.Rational(1,2)+sf)*sp.log(1+2*sf) + (sp.Rational(1,2)-sf)*sp.log(1-2*sf)
sdrag = -sp.log(1-sr**2)/2
slam  = sp.log((1+sr)/(1-sr))
sPsi  = sL*sKL - sC*sdrag - sC*slam*sf

resid = sp.simplify((sC/sKL - sL/(sdrag+sf*slam)) * sKL * (sdrag+sf*slam) + sPsi)
check("Psi is exactly the cross-multiplied clock difference", resid == 0,
      f"(n_SPRT - t_ruin)*KL*(D+f*lam) + Psi = {resid}")
check("KL > 0 and D+f*lam > 0 on (0,1/2)x(0,1), so sign(Psi) = sign(n_SPRT - t_ruin)",
      all(KL(f) > 0 and drag(r)+f*lam(r) > 0
          for f in (1e-9, .1, .3, .499) for r in (1e-9, .1, .5, .99)))

d2 = sp.simplify(sp.diff(sPsi, sf, 2))
check("Psi strictly convex in f", sp.simplify(d2 - 4*sL/(1-4*sf**2)) == 0, f"Psi'' = {d2} > 0")
check("Psi(0;rho) < 0 (ruin always wins at zero edge)",
      sp.simplify(sPsi.subs(sf,0) - sC*sp.log(1-sr**2)/2) == 0,
      "Psi(0) = -C*D(rho) < 0  => convex + negative at 0 => at most ONE root")

lim = sp.limit(sKL, sf, sp.Rational(1,2), '-')
ident = sp.simplify(sp.N((sdrag+slam/2).subs(sr, sp.Rational(37,100)) + sp.log(sp.Rational(63,100))))
check("endpoint: KL(1/2-) = ln2  and  D(rho)+lam(rho)/2 = -ln(1-rho)",
      lim == sp.log(2) and abs(ident) < 1e-15,
      f"=> Psi(1/2,rho) = L*ln2 + C*ln(1-rho)")
rc = sp.solve(sp.Eq(sL*sp.log(2), -sC*sp.log(1-sr)), sr)[0]
check("rho_c closed form", sp.simplify(rc - (1 - 2**(-sL/sC))) == 0,
      f"rho_c = {rc} = {RHO_C:.6f}")

fa = sp.Symbol('f_a', positive=True)                       # KL~2f^2, D~rho^2/2, lam~2rho
asym = [s for s in sp.solve(sp.Eq(sL*2*fa**2, sC*sr**2/2 + sC*2*sr*fa), fa)
        if sp.N(s.subs({sC:1, sL:1, sr:1})) > 0][0]
check("small-rho slope kappa = (C+sqrt(C(C+L)))/(2L)",
      sp.simplify(asym/sr - (sC+sp.sqrt(sC*(sC+sL)))/(2*sL)) == 0,
      f"kappa = {KAPPA:.6f}  (numeric f*(1e-5)/1e-5 = {f_star(1e-5)/1e-5:.6f})")

# The project checklist standing check 2: circularity.
rhs_syms = set().union(*[e.free_symbols for e in (sdrag, slam)]) | {sC, sL}
check("CIRCULARITY: f* defined from primitives (rho,x,a,b) only -- no f, iota or T on RHS",
      sf not in rhs_syms, f"RHS symbols = {sorted(str(s) for s in rhs_syms)}")

# --------------------------------------------------- 2. the reported failure
print("\n" + "=" * 78)
print("2. THE REPORTED T1 FAILURE, EXPLAINED")
print("=" * 78)
fs05 = f_star(0.05)
print(f"    rho=0.05, f=0.15:  n_SPRT = {n_sprt(0.15):.2f}   t_ruin = {t_ruin(0.15,0.05):.2f}"
      f"   -> detection wins by {100*(t_ruin(0.15,0.05)/n_sprt(0.15)-1):.1f}%")
print(f"    f*(0.05) = {fs05:.6f}.  The grid point f=0.15 overshoots it by "
      f"{100*(0.15/fs05-1):.1f}% -- a real crossing, not a numerical artifact.")
check("f=0.15 lies OUTSIDE the window at rho=0.05", 0.15 > fs05)
check("f=0.14 lies INSIDE it (boundary is genuinely between)", 0.14 < fs05
      and t_ruin(0.14,0.05) < n_sprt(0.14))
check("every other point of the original 4x4 grid lies inside its window",
      all(f < f_star(r) for r in (0.05,0.1,0.2,0.5) for f in (0.002,0.01,0.05,0.15)
          if not (r == 0.05 and f == 0.15)))

# ------------------------------------------------------------ 3. f*(rho) table
print("\n" + "=" * 78)
print("3. f*(rho)  -- exact root vs closed-form asymptote")
print("=" * 78)
print(f"    {'rho':>8} {'f*(rho)':>11} {'kappa*rho':>11} {'rel err':>9} {'regime':>26}")
for rho in (0.001,0.005,0.01,0.02,0.05,0.10,0.15,0.20,RHO_C,0.25,0.50):
    fs = f_star(rho); ap = KAPPA*rho
    reg = "ruin wins for ALL f" if rho >= RHO_C else "window f in (0, f*)"
    err = "     --" if rho >= RHO_C else f"{100*(ap/fs-1):>8.3f}%"
    print(f"    {rho:>8.5f} {fs:>11.6f} {ap:>11.6f} {err:>9} {reg:>26}")
print(f"\n    rho_c = 1 - 2^(-L/C) = {RHO_C:.6f}   kappa = {KAPPA:.6f}")
check("f* strictly increasing in rho below rho_c",
      all(f_star(r1) < f_star(r2) for r1, r2 in zip(*[np.linspace(1e-4, RHO_C*0.999, 60)[i:]
          for i in (0,1)])))
check("asymptote accurate to <0.1% for rho <= 0.01",
      all(abs(KAPPA*r/f_star(r) - 1) < 1e-3 for r in (1e-4, 1e-3, 5e-3, 1e-2)))
check("rho_c is the exact (i)/(ii) switch",
      Psi(0.5-1e-12, RHO_C*0.999) > 0 and Psi(0.5-1e-12, RHO_C*1.001) < 0)

# --------------------------------------------------------- 4. dense sweep
print("\n" + "=" * 78)
print("4. DENSE SWEEP -- clocks recomputed from their DEFINITIONS, not from Psi")
print("=" * 78)
rhos = np.concatenate([np.linspace(0.002, 0.22, 90), np.linspace(0.23, 0.95, 30)])
bad_in = bad_out = 0; n_in = n_out = 0; roots_found = []
for rho in rhos:
    fs = f_star(rho)
    for m in (0.02,0.1,0.3,0.5,0.7,0.9,0.97,0.999):                 # strictly inside
        f = m*fs
        if not 0 < f < 0.5: continue
        n_in += 1
        if not t_ruin(f, rho) < n_sprt(f): bad_in += 1
    if rho < RHO_C:
        for m in (1.001,1.03,1.1,1.5,2.0,3.0):                      # strictly outside
            f = m*fs
            if not 0 < f < 0.5: continue
            n_out += 1
            if not t_ruin(f, rho) > n_sprt(f): bad_out += 1
    g = np.linspace(1e-6, 0.5-1e-6, 4000)                           # uniqueness scan
    roots_found.append(int(np.sum(np.diff(np.sign(Psi(g, rho))) != 0)))
print(f"    {n_in} points inside the window, {n_out} outside, {len(rhos)} rho values.")
check(f"ruin beats SPRT at ALL {n_in} interior points", bad_in == 0, f"violations = {bad_in}")
check(f"SPRT beats ruin at ALL {n_out} exterior points", bad_out == 0, f"violations = {bad_out}")
check("Psi has exactly one sign change below rho_c, zero above (uniqueness)",
      all(k == (1 if r < RHO_C else 0) for k, r in zip(roots_found, rhos)))

# ------------------------------------- 5. robustness to the (a,b,x) primitives
print("\n" + "=" * 78)
print("5. ROBUSTNESS -- f* moves with the primitives, structure does not")
print("=" * 78)
print(f"    {'a':>6} {'b':>6} {'x':>6} | {'C':>8} {'rho_c':>8} {'kappa':>8} {'f*(0.05)':>10}")
struct_ok = True
for a_, b_, x_ in [(0.05,0.20,0.5),(0.01,0.05,0.5),(0.10,0.30,0.5),
                   (0.05,0.20,0.9),(0.05,0.20,0.1),(0.001,0.01,0.5)]:
    Aw, Bw = np.log((1-b_)/a_), np.log(b_/(1-a_))
    C_, L_ = (1-b_)*Aw + b_*Bw, np.log(1/x_)
    rc_, ka_ = 1-2**(-L_/C_), (C_+np.sqrt(C_*(C_+L_)))/(2*L_)
    P_ = lambda f, r: L_*KL(f) - C_*(drag(r)+f*lam(r))
    fs_ = 0.5 if 0.05 >= rc_ else brentq(lambda f: P_(f,0.05), 1e-14, 0.5-1e-14, xtol=1e-15)
    struct_ok &= (P_(1e-9, 0.05) < 0) and (ka_ > 0) and (0 < rc_ < 1)
    print(f"    {a_:>6} {b_:>6} {x_:>6} | {C_:>8.4f} {rc_:>8.4f} {ka_:>8.4f} {fs_:>10.6f}")
check("convex/one-root structure and 0<rho_c<1 hold for every (a,b,x) tried", struct_ok)

def f_star_x(rho, x_):                       # f* as a function of the ruin threshold
    L_ = np.log(1/x_); rc_ = 1 - 2**(-L_/C)
    if rho >= rc_: return 0.5
    return brentq(lambda f: L_*KL(f) - C*(drag(rho)+f*lam(rho)), 1e-14, 0.5-1e-14, xtol=1e-15)
check("window WIDENS as x -> 1 (a shallower ruin target is reached sooner)",
      all(f_star_x(0.05, x1) <= f_star_x(0.05, x2)
          for x1, x2 in zip([0.05,0.1,0.25,0.5,0.75,0.9], [0.1,0.25,0.5,0.75,0.9,0.95])),
      f"x=0.9 (lose 10 pct): f*(0.05)={f_star_x(0.05,0.9):.4f}   "
      f"x=0.1 (lose 90 pct): f*(0.05)={f_star_x(0.05,0.1):.4f}")
def f_star_ab(rho, a_, b_):                  # (C, f*) as functions of the SPRT levels
    C_ = (1-b_)*np.log((1-b_)/a_) + b_*np.log(b_/(1-a_)); rc_ = 1 - 2**(-L/C_)
    if rho >= rc_: return C_, 0.5
    return C_, brentq(lambda f: L*KL(f) - C_*(drag(rho)+f*lam(rho)), 1e-14, 0.5-1e-14, xtol=1e-15)
levels = [(0.10,0.30), (0.05,0.20), (0.01,0.05), (0.001,0.01)]      # loosest -> strictest
by_rho = {r: [f_star_ab(r, a_, b_) for a_, b_ in levels] for r in (0.01, 0.05, 0.10, 0.20)}
check("window WIDENS as the detector is made stricter (smaller a, b)",
      all(c1 < c2 and (f1 < f2 or f1 == f2 == 0.5)
          for row in by_rho.values() for (c1, f1), (c2, f2) in zip(row, row[1:])),
      f"loosest to strictest (a,b): C = {', '.join(f'{c:.2f}' for c, _ in by_rho[0.05])};  "
      f"f*(0.05) = {', '.join(f'{fs:.4f}' for _, fs in by_rho[0.05])}")
print("    => T1 must always name its ruin threshold x AND its levels (a,b).")
print("       f*(rho) is meaningless without all three; quoting 2.98*rho alone is a bug.")

# ----------------------------------------- 6. pathwise falsification (mean/median)
print("\n" + "=" * 78)
print("6. PATHWISE FALSIFICATION -- one X stream drives BOTH clocks")
print("=" * 78)
rng = np.random.default_rng(20260830)
def p_detect_first(f, rho, R=60000, chunk=3000):
    p = 0.5+f
    T = int(min(20000, 4*max(n_sprt(f), t_ruin(f,rho)) + 60))
    l1, l0 = np.log(2*p), np.log(2*(1-p)); w1, w0 = np.log(1-rho), np.log(1+rho)
    hit = tot = 0
    for s in range(0, R, chunk):
        n = min(chunk, R-s); X = rng.random((n, T)) < p
        llr = np.cumsum(np.where(X, l1, l0), 1); lw = np.cumsum(np.where(X, w1, w0), 1)
        hA, hR = llr >= A_W, lw <= -L
        td = np.where(hA.any(1), hA.argmax(1)+1, T+1)
        tr = np.where(hR.any(1), hR.argmax(1)+1, T+1)
        hit += int((td < tr).sum()); tot += n
    return hit/tot
print(f"    {'rho':>6} {'f/f*':>6} {'f':>9} | {'P(detect before ruin)':>22}   verdict")
mono_ok = interior_ok = True
for rho in (0.02, 0.05, 0.10):
    prev = -1.0
    for m in (0.3, 0.7, 1.0, 1.3, 2.0):
        f = m*f_star(rho)
        if f >= 0.4995: continue
        q = p_detect_first(f, rho)
        print(f"    {rho:>6} {m:>6.2f} {f:>9.4f} | {q:>21.1%}   "
              f"{'ruin wins' if q < 0.5 else 'DETECTION wins'}")
        if m <= 1.0 and q >= 0.5: interior_ok = False
        if q < prev - 0.02: mono_ok = False
        prev = q
    print()
check("inside the window, ruin wins the pathwise race too (P(detect) < 1/2)", interior_ok)
check("P(detect before ruin) increases in f", mono_ok)
ratios = []
for rho in (0.01, 0.02, 0.05):
    fs = f_star(rho); lo, hi = 0.6*fs, min(2.5*fs, 0.4995)
    for _ in range(14):
        mid = (lo+hi)/2
        if p_detect_first(mid, rho, R=24000) < 0.5: lo = mid
        else: hi = mid
    ratios.append((lo+hi)/2/fs)
print(f"    pathwise P=1/2 boundary sits at {np.mean(ratios):.3f} x f*(rho) "
      f"(per-rho: {', '.join(f'{r:.3f}' for r in ratios)})")
check("f*(rho) is CONSERVATIVE: true pathwise boundary is strictly larger",
      all(r > 1.05 for r in ratios),
      f"safety margin ~{100*(np.mean(ratios)-1):.0f}%")
check("rho >= rho_c: ruin wins pathwise at every edge",
      all(p_detect_first(f, r, R=20000) < 0.5 for r in (0.25, 0.5) for f in (0.05, 0.3, 0.49)))

# ---------------------------------------------------------------- 7. verdict
print("\n" + "=" * 78)
print("7. NOVELTY FLAG (the project checklist standing check 4)")
print("=" * 78)
print("""    f*(rho) composes two textbook results -- Wald's SPRT ESN (1945) and the
    Kelly/volatility-drag log-drift (Kelly 1956) -- so the MATHEMATICS is not new
    and must not be claimed as such. What looks new is using their crossover as a
    feasibility condition on an extraction mechanism. CHECK THE LITERATURE before
    claiming even that: nearest neighbours are quickest detection under a deadline
    (Shiryaev; Tsitsiklis, Veeravalli), bandits with knapsacks (budget-limited
    exploration), and the advantage-play / biased-casino detection literature,
    where "can the player prove the game is crooked before going broke" is the
    same race under a different name.""")

print("\n" + "=" * 78)
print("8. T1, RESTATED WITH ITS CONDITION")
print("=" * 78)
print(f"""    Let x in (0,1) be the ruin threshold, (a,b) the SPRT error levels,
        C = (1-b)ln((1-b)/a) + b ln(b/(1-a)),   L = ln(1/x),
        rho_c = 1 - 2^(-L/C),                   kappa = (C + sqrt(C(C+L)))/(2L).
    For rho < rho_c let f*(rho) be the unique root in (0,1/2) of
        Psi(f;rho) = L*KL(1/2+f || 1/2) - C*[ D(rho) + f*lam(rho) ] = 0,
    and set f*(rho) = 1/2 for rho >= rho_c.

    Theorem 3.1(a), timescales.  IF  f(iota) < f*(rho),  the SPRT's expected sample
    size exceeds the ruin timescale, n_SPRT(f) > t_ruin(f,rho), with equality at
    f*(rho) and the inequality reversed above it (sections 1-4). This compares a mean
    against a drift-crossing time, NOT the order of the two random stopping times.
    Theorem 3.1(b), pathwise, measured.  With one X stream driving both clocks,
    P(detect before ruin) = 1/2 at {np.mean(ratios):.3f} x f*(rho) (section 6), so (a) is a
    conservative sufficient condition for the designer, not the pathwise boundary.

    For (a,b,x) = ({ALPHA}, {BETA_II}, {XRUIN}):  rho_c = {RHO_C:.5f},  kappa = {KAPPA:.5f},
    so f*(rho) ~= {KAPPA:.2f}*rho for small rho, and the condition is VACUOUS
    (always satisfied) once rho >= {RHO_C:.5f}.

    Scaling caveat: "ruin ~ 1/rho^2" holds only when f << rho, where D(rho) ~ rho^2/2
    dominates. At the boundary f* ~ {KAPPA:.2f}*rho the drift term f*lam(rho) ~ 2*f*rho
    dominates instead and ruin ~ 1/(f*rho). The 1/rho^2 regime is strictly interior
    to the window, so the headline scaling and the boundary describe different corners.""")

print("\n" + "=" * 78)
print(("T1 BOUNDARY: PASS -- f*(rho) verified" if not FAIL
       else f"T1 BOUNDARY: FAIL -- {len(FAIL)} check(s): {FAIL}"))
print("=" * 78)
raise SystemExit(1 if FAIL else 0)
