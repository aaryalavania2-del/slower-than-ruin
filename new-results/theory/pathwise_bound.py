#!/usr/bin/env python3
"""Pathwise impossibility of single-agent detection before ruin .

Note: comparing Wald's expected sample number with a drift-crossing time
"does not establish the probability that detection occurs before ruin";
the sufficient-condition claim "should be restricted or supported by a
probability bound". This file proves and checks one.

SETUP. Upper-boundary warning (the paper's warning event): the agent's LLR of
H1 (house edge f) vs H0 (fair) must reach A = ln((1-b)/a). Per round:
    loss:  LLR += l1 = ln(1+2f)       log W -= d = -ln(1-rho)
    win :  LLR -= l0 = -ln(1-2f)      log W += u =  ln(1+rho)
Ruin: log W0 - log W >= L = ln(1/x).

LEMMA. With c = l1/d, the process  LLR_t - c*(log W0 - log W_t)  never
increases: a loss changes it by l1 - c*d = 0, a win by -l0 + c*u < 0,
because u < d and l1 < l0. Hence on EVERY path, while the agent is alive
(log-wealth loss < L),   LLR_t < c*L.

PROPOSITION (pathwise impossibility). If  L*ln(1+2f) <= A*(-ln(1-rho)),
then P(warning before ruin) = 0 exactly, for every horizon. Exact discrete
criterion: warning before ruin is possible iff ceil(A/l1)*d < L (the
all-loss path; wins never help).

COROLLARY (pathwise critical stake). The condition holds for every f < 1/2
iff rho >= rho_p := 1 - 2^(-L/A). At (a,b,x) = (0.05,0.20,0.5):
rho_p = 1 - 2^(-1/4) = 0.1591 < rho_c = 0.2228. Small-stake form of the
condition: f <~ (A/(2L)) * rho = 2 rho.

Also checked here: sign check after eq. (3).

Run: python pathwise_bound.py
"""
import math
import sys

import numpy as np
import sympy as sp
from scipy.optimize import brentq

a, b, x = 0.05, 0.20, 0.5
A = math.log((1 - b) / a)
C = (1 - b) * math.log((1 - b) / a) + b * math.log(b / (1 - a))
L = math.log(1 / x)
FAIL = []


def check(name, ok, detail=""):
    print(f"   [{'ok ' if ok else 'FAIL'}] {name}" + (f"   {detail}" if detail else ""))
    if not ok:
        FAIL.append(name)


KL = lambda f: (0.5 + f) * math.log(1 + 2 * f) + (0.5 - f) * math.log(1 - 2 * f)
Dg = lambda r: -0.5 * math.log(1 - r * r)
lam = lambda r: math.log((1 + r) / (1 - r))
RHO_C = 1 - 2 ** (-L / C)
RHO_P = 1 - 2 ** (-L / A)


def fstar(r):
    if r >= RHO_C:
        return 0.5
    return brentq(lambda f: L * KL(f) - C * (Dg(r) + f * lam(r)), 1e-12, 0.5 - 1e-12)


def continuous_impossible(r, f):
    return L * math.log(1 + 2 * f) <= A * (-math.log(1 - r))


def discrete_possible(r, f):
    l1, d = math.log(1 + 2 * f), -math.log(1 - r)
    return math.ceil(A / l1 - 1e-12) * d < L - 1e-12


def lattice_possible(r, f, R=400):
    """Exhaustive: is there an alive state (k losses, w wins) with LLR >= A?
    Any alive (k, w) is reachable along wins-first, all intermediate states
    alive, so checking final states is exhaustive over paths."""
    l1, l0 = math.log(1 + 2 * f), -math.log(1 - 2 * f)
    d, u = -math.log(1 - r), math.log(1 + r)
    for k in range(R + 1):
        for w in range(R + 1 - k):
            if k * d - w * u < L - 1e-12 and k * l1 - w * l0 >= A - 1e-12:
                return True
    return False


def main():
    print("=" * 78)
    print(f"PATHWISE BOUND   A = ln 16 = {A:.4f}   L = ln 2 = {L:.4f}   "
          f"A/L = {A/L:.3f}")
    print("=" * 78)

    print("\n1. sign check (symbolic)")
    f, r, Cs, Ls = sp.symbols("f rho C L", positive=True)
    kl = (sp.Rational(1, 2) + f) * sp.log(1 + 2 * f) + (sp.Rational(1, 2) - f) * sp.log(1 - 2 * f)
    dd = -sp.log(1 - r ** 2) / 2 + f * sp.log((1 + r) / (1 - r))
    psi = Ls * kl - Cs * dd
    gap = Cs / kl - Ls / dd                                     # n_SPRT - t_ruin
    check("(n_SPRT - t_ruin) * KL * (D + f lam) = -Psi, so sign(Psi) = "
          "sign(t_ruin - n_SPRT): the sentence after eq. (3) has the sign "
          "reversed (the inequality used later is correct)",
          sp.simplify(gap * kl * dd + psi) == 0)

    print("\n2. Lemma: wins never help detection relative to wealth")
    rs = np.linspace(1e-4, 0.999, 400)
    fs = np.linspace(1e-4, 0.4999, 400)
    R_, F_ = np.meshgrid(rs, fs)
    win_step = -(-np.log(1 - 2 * F_)) + (np.log(1 + 2 * F_) / -np.log(1 - R_)) * np.log(1 + R_)
    check("win increment of LLR - c*(wealth loss) is < 0 on a 400x400 grid",
          bool((win_step < 0).all()), f"max = {win_step.max():.3e}")

    print("\n3. Proposition vs exhaustive lattice search")
    pts = [(r_, f_) for r_ in (0.01, 0.02, 0.05, 0.08, 0.10, 0.12, 0.15, 0.159,
                               0.16, 0.20, 0.25, 0.5)
           for f_ in (0.005, 0.01, 0.05, 0.10, 0.12, 0.14, 0.15, 0.2, 0.3, 0.45, 0.4999)]
    agree = all(lattice_possible(r_, f_) == discrete_possible(r_, f_) for r_, f_ in pts)
    check("discrete all-loss criterion == exhaustive search over every alive "
          "state", agree, f"{len(pts)} (rho, f) points")
    suff = all(not lattice_possible(r_, f_) for r_, f_ in pts
               if continuous_impossible(r_, f_))
    check("continuous condition L ln(1+2f) <= A(-ln(1-rho)) implies "
          "impossibility, every point", suff)

    print("\n4. Pathwise critical stake")
    print(f"   rho_p = 1 - 2^(-L/A) = {RHO_P:.4f}      rho_c = 1 - 2^(-L/C) = "
          f"{RHO_C:.4f}")
    above = all(not lattice_possible(r_, f_)
                for r_ in (RHO_P + 1e-4, 0.17, 0.2, 0.2228, 0.25, 0.5, 0.9)
                for f_ in (0.01, 0.1, 0.3, 0.45, 0.49, 0.4999))
    check("rho >= rho_p: no path warns before ruin, at any edge", above)
    # The closed form is SUFFICIENT, not tight: losses are integers, so the
    # exact threshold (from the discrete criterion) sits lower. Locate it.
    grid_r = np.arange(0.100, 0.1600, 0.0005)
    exact = next(r_ for r_ in grid_r
                 if not any(lattice_possible(r_, f_, R=60)
                            for f_ in np.linspace(0.30, 0.4999, 60)))
    print(f"   exact (integer-loss) threshold at these levels: rho ~ {exact:.4f};"
          f" closed form {RHO_P:.4f} is conservative")
    check("the closed-form rho_p lies at or above the exact threshold "
          "(sufficient, never overstated)", RHO_P >= exact - 1e-9)

    print("\n5. How much of the window carries the exact guarantee")
    print(f"   {'rho':>6} {'f*(rho)':>8} {'f_path(rho)':>11} {'share':>6}  "
          f"(f_path = largest f with P(warn before ruin) = 0)")
    for r_ in (0.01, 0.02, 0.05, 0.08, 0.10, 0.12, 0.15, 0.159, 0.20):
        fp = 0.5 if r_ >= RHO_P else brentq(
            lambda ff: L * math.log(1 + 2 * ff) - A * (-math.log(1 - r_)),
            1e-12, 0.5 - 1e-12)
        fs_ = fstar(r_)
        print(f"   {r_:>6} {fs_:>8.4f} {min(fp, fs_):>11.4f} "
              f"{min(fp, fs_) / fs_:>6.0%}")
    print("   small rho: f_path ~ (A/(2L)) rho = 2.00 rho  vs  f* ~ 2.98 rho "
          "(two-thirds of the window)")

    print("\n6. arithmetic: 1.265 x f*(0.2)")
    print(f"   f*(0.2) = {fstar(0.2):.4f};  x 1.265 = {1.265 * fstar(0.2):.4f} > 1/2")
    check("rho = 0.2 lies above rho_p, so no pathwise crossover exists there: "
          "the 1.265 factor (measured at rho = 0.01, 0.02, 0.05) cannot extend "
          "to it", 0.2 > RHO_P)
    check("the three rho values where 1.265 was measured lie below rho_p",
          all(r_ < RHO_P for r_ in (0.01, 0.02, 0.05)))

    print("\n7. Operating points used in the paper and the new results")
    for name, r_, f_ in (("paper (Section 6)", 0.25, 0.01),
                         ("inside window (new results)", 0.10, 0.15)):
        l1, d = math.log(1 + 2 * f_), -math.log(1 - r_)
        print(f"   {name:<26} rho={r_} f={f_}: losses to warn {math.ceil(A/l1)}, "
              f"losses to ruin {math.ceil(L/d - 1e-12)}, warning possible: "
              f"{lattice_possible(r_, f_)}")

    print()
    print("PASS: all gated claims hold." if not FAIL else f"FAIL: {FAIL}")
    return 1 if FAIL else 0


if __name__ == "__main__":
    sys.exit(main())
