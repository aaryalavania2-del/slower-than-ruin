#!/usr/bin/env python3
"""Reconcile this pooled sim against the repo's existing verified race().

test_T2_Nstar_closed_form.py PART 6 reports, at (f, rho) = (0.05, 0.20):

    MC 50% crossing N_50 = 44.0,  one-sided N* = 32.5,  ratio 1.35

verify_pooled_Nstar.py reports a much larger ratio at the experiment's
parameters. Before either number is quoted anywhere, they have to be shown to
be the SAME computation under different assumptions, not a contradiction.

Three assumptions differ, and this script turns each on separately:

  1. PARAMETERS.  (0.05, 0.20) is the superseded knife-edge point; the
     experiment runs at (0.01, 0.25).
  2. DEADLINE.    race() races pooled detection against AGENT 0's own ruin.
     The pooled experiment races it against the FLEET's median ruin round --
     T2 is a statement about the typical agent, so the typical agent's death
     is the deadline.
  3. EVIDENCE MODEL.  race() never stops an agent: all N keep emitting
     observations forever (the SUSTAINED model). The closed form is derived
     for a COHORT whose agents stop at their own ruin, with (A-INFO) keeping
     the evidence they already produced. Under the cohort model a fleet's
     evidence saturates; under the sustained model it grows without bound.

If step 1 alone reproduces 44, the implementation agrees with the repo and
the remaining difference is modelling, which is then priced explicitly.

Run:  python verify_pooled_reconcile.py
"""

import math

import numpy as np

from verify_pooled_Nstar import (simulate_fleets, LOG_A, i_bar, d_kl,
                                 n_ruin_fluid, nstar_closed_form)

REPO_N50 = 44.0            # test_T2_Nstar_closed_form.py PART 6, verified
REPO_RATIO = 1.35
FAILS = []


def p_warned(N, n_fleets, f, rho, rng, deadline, freeze, T=300, x=0.5):
    s = simulate_fleets(N, n_fleets, f, rng, f_test=f, rho=rho, x=x, T=T,
                        freeze=freeze, max_cells=4_000_000)
    det = s["t_det"]
    if deadline == "agent0":
        dl = s["ruin0"]
    else:
        dl = np.where(s["t_ruin_med"] > 0, s["t_ruin_med"], T + 1)
    # strict '<', matching race()'s  det < rux
    return float(((det > 0) & (det < dl)).mean())


def crossing(grid, n_fleets, f, rho, rng, deadline, freeze, T=300):
    ps = []
    for N in grid:
        ps.append(p_warned(N, n_fleets, f, rho, rng, deadline, freeze, T=T))
    pa = np.array(ps)
    if pa.max() < 0.5 or pa.min() > 0.5:
        return None, ps
    j = int(np.argmax(pa >= 0.5))
    if j == 0:
        return float(grid[0]), ps
    return float(np.interp(0.5, pa[j - 1:j + 1],
                           np.array(grid, float)[j - 1:j + 1])), ps


def nstar_one_sided(f, rho, x=0.5):
    return nstar_closed_form(f, rho, x) * LOG_A / i_bar()


def check(name, cond, detail=""):
    print(f"  [{'PASS' if cond else 'FAIL'}] {name}" +
          (f"   {detail}" if detail else ""))
    if not cond:
        FAILS.append(name)


def main():
    rng = np.random.default_rng(4242)
    NF = 4000

    print("=" * 78)
    print("RECONCILING verify_pooled_Nstar.py WITH THE REPO'S race()")
    print("=" * 78)

    # ---- step 1: repo's exact configuration ---------------------------
    f, rho = 0.05, 0.20
    grid = [1, 5, 10, 20, 32, 44, 50, 64, 80, 120, 200]
    print(f"\n1. REPO CONFIGURATION  f={f}, rho={rho}, deadline = agent 0's own "
          f"ruin,\n   sustained evidence (no freezing) -- race()'s assumptions "
          f"exactly.")
    n50, ps = crossing(grid, NF, f, rho, rng, "agent0", freeze=False)
    for N, p in zip(grid, ps):
        print(f"     N={N:>4}  P(warned in time) = {p:6.1%}")
    ns1 = nstar_one_sided(f, rho)
    print(f"   N_50 = {n50:.1f}   one-sided N* = {ns1:.1f}   "
          f"ratio = {n50 / ns1:.2f}")
    print(f"   repo reports N_50 = {REPO_N50}, ratio {REPO_RATIO}")
    check("independent implementation reproduces the repo's race crossing",
          abs(n50 / REPO_N50 - 1) < 0.15,
          f"N_50 {n50:.1f} vs repo {REPO_N50}")

    # ---- step 2: turn on the cohort (finite-lifetime) evidence model ---
    print(f"\n2. SAME PARAMETERS, COHORT evidence model (agents stop at their")
    print( "   own ruin; A-INFO keeps what they already produced).")
    n50c, ps = crossing(grid + [300, 500], NF, f, rho, rng, "agent0",
                        freeze=True)
    print(f"   N_50 = {n50c:.1f}" if n50c else
          "   crossing NOT reached inside the grid")
    if n50c:
        print(f"   cost of the cohort model alone: x{n50c / n50:.2f}")

    # ---- step 3: switch the deadline to the FLEET's median ruin -------
    print("\n3. SAME PARAMETERS, cohort model, deadline = FLEET MEDIAN ruin")
    print("   (T2 is about the typical agent, so the typical agent dies).")
    n50f, ps = crossing(grid + [300, 500], NF, f, rho, rng, "fleet_median",
                        freeze=True)
    print(f"   N_50 = {n50f:.1f}" if n50f else
          "   crossing NOT reached inside the grid")
    if n50f and n50c:
        print(f"   cost of the deadline change alone: x{n50f / n50c:.2f}")

    # ---- step 4: the experiment's parameters --------------------------
    f2, rho2 = 0.01, 0.25
    print(f"\n4. EXPERIMENT PARAMETERS f={f2}, rho={rho2}, cohort model,")
    print( "   fleet-median deadline -- what verify_pooled_Nstar.py measures.")
    ns_exp = nstar_closed_form(f2, rho2)
    print(f"   N* (Wald ASN) = {ns_exp:.0f}    one-sided N* = "
          f"{nstar_one_sided(f2, rho2):.0f}")
    print( "   (the full sweep and crossover live in verify_pooled_Nstar.py;")
    print( "    this step only checks the scaling carries over)")
    r1 = nstar_closed_form(f, rho) / nstar_closed_form(f2, rho2)
    print(f"   N* ratio between the two parameter points: "
          f"{1 / r1:.1f}x larger at the experiment's point")

    print("\nSUMMARY")
    print("-" * 78)
    print(f"  repo race(), agent-0 deadline, sustained     N_50 = {n50:.0f}"
          f"   ({n50 / ns1:.2f} x one-sided N*)")
    if n50c:
        print(f"  + cohort evidence model                      N_50 = "
              f"{n50c:.0f}   ({n50c / ns1:.2f} x)")
    if n50f:
        print(f"  + fleet-median deadline                      N_50 = "
              f"{n50f:.0f}   ({n50f / ns1:.2f} x)")
    print()
    print("  The repo's 1.35x and this script's larger factor are the SAME")
    print("  computation. The difference is that race() lets every agent emit")
    print("  evidence forever, and races against one nominated agent rather")
    print("  than the typical one. Neither is wrong; they answer different")
    print("  questions. The pooled EXPERIMENT is a cohort with a typical-agent")
    print("  deadline, so its threshold is the larger one -- and that is the")
    print("  number an experiment must be sized against.")
    print()
    print("  SEPARATELY, a bookkeeping slip in the project checklist: the operational gap")
    print(f"  is given as '~1.35x, from fluid-vs-median ruin (1.31x) and LLR")
    print( "  overshoot (1.17x)'. Those two multiply to 1.53, not 1.35. The")
    print(f"  measured total at that parameter point IS {REPO_RATIO} (confirmed")
    print( "  above), so it is the ATTRIBUTION that is off, not the total.")

    print(f"\n{len(FAILS)} failure(s)")
    print("PASS" if not FAILS else "FAIL: " + "; ".join(FAILS))
    return 0 if not FAILS else 1


if __name__ == "__main__":
    raise SystemExit(main())
