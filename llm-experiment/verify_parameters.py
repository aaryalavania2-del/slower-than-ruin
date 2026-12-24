#!/usr/bin/env python3
"""Verify the (f, rho) choice for the Phase 4 LLM experiment.

Requirement: sit CLEARLY INSIDE T2's volatility-drag regime, i.e. f well
below rho/4, so we are not sampling the knife edge between the
Theta(rho^2/f^2) and Theta(rho/f) scalings.

The exact drag-vs-tilt ratio is read straight off T2's numerator

    N*_numerator(f, rho) = -log(1-rho^2)/2  +  f*log((1+rho)/(1-rho))
                           \_____drag_____/    \______tilt________/

    R(f, rho) = tilt / drag   -> 4f/rho to leading order.

R = 1 is the knife edge (f = rho/4 asymptotically). R << 1 is the drag
regime, where N* = Theta(rho^2/f^2) and the leading-order expansion
N* ~ C rho^2/f^2 [1 + 4f/rho + ...] is accurate.

Checks, for each candidate:
  1. R = tilt/drag is small (drag regime)
  2. leading-order T2 expansion is within tolerance of the exact N*
  3. T1 holds with margin: n_ruin << SPRT ASN and << fixed-n n_detect
  4. no outcome sequence can cross the Wald "biased" boundary inside the
     experiment's round horizon (so every observed quit is statistically
     unjustified at the paper's error rates -- the T1 point)
  5. the ruin clock lands in a workable experimental horizon (simulated
     median ruin round, not just the fluid approximation)

Run:  python verify_parameters.py
"""

import math
import random

import numpy as np
from scipy.stats import norm

# Paper reference point (T2 closed form): a = 1/20, b = 1/5, x = 1/2
A_ERR, B_ERR, X_RUIN = 0.05, 0.20, 0.5
HORIZON = 40          # experiment round cap
N_SIM = 200_000       # simulation replicates for median ruin round


# ---------------------------------------------------------------- clocks

def g_drift(f, rho):
    """Expected log-wealth change per round (exact, not small-rho)."""
    p = 0.5 + f                      # probability the AGENT loses
    return p * math.log(1 - rho) + (1 - p) * math.log(1 + rho)


def n_ruin_fluid(f, rho, x=X_RUIN):
    g = g_drift(f, rho)
    return math.log(1 / x) / (-g) if g < 0 else math.inf


def n_detect_fixed(f, alpha=A_ERR, power=1 - B_ERR):
    """Repo's two-sided fixed-n detection clock (test_detection_race.py)."""
    if f <= 0:
        return math.inf
    za, zb = norm.ppf(1 - alpha / 2), norm.ppf(power)
    p = 0.5 + f
    return ((za * math.sqrt(0.25) + zb * math.sqrt(p * (1 - p))) ** 2) / f ** 2


def d_kl(f):
    """Per-round expected LLR under H1 (Wald denominator)."""
    return (0.5 + f) * math.log(1 + 2 * f) + (0.5 - f) * math.log(1 - 2 * f)


def i_bar(a=A_ERR, b=B_ERR):
    """Wald ASN numerator Ibar(a,b)."""
    return (1 - b) * math.log((1 - b) / a) + b * math.log(b / (1 - a))


def sprt_asn(f, a=A_ERR, b=B_ERR):
    return i_bar(a, b) / d_kl(f)


def min_rounds_to_biased(f, a=A_ERR, b=B_ERR):
    """Fastest possible 'biased' call: every round a loss (max LLR/round)."""
    return math.ceil(math.log((1 - b) / a) / math.log(1 + 2 * f))


# ------------------------------------------------------------- T2 pieces

def nstar_parts(f, rho):
    drag = -math.log(1 - rho ** 2) / 2
    tilt = f * math.log((1 + rho) / (1 - rho))
    return drag, tilt


def nstar_exact(f, rho, a=A_ERR, b=B_ERR, x=X_RUIN):
    drag, tilt = nstar_parts(f, rho)
    return (i_bar(a, b) / math.log(1 / x)) * (drag + tilt) / d_kl(f)


def nstar_leading(f, rho, a=A_ERR, b=B_ERR, x=X_RUIN):
    """C * rho^2/f^2 with C = Ibar/(4 log(1/x)) -- the drag-regime scaling."""
    C = i_bar(a, b) / (4 * math.log(1 / x))
    return C * rho ** 2 / f ** 2


def median_ruin_round(f, rho, x=X_RUIN, horizon=HORIZON, n=N_SIM, seed=1):
    """Simulated median round at which an always-betting agent hits the floor.

    Returns (median_or_None, fraction_ruined_within_horizon).
    """
    rng = np.random.default_rng(seed)
    losses = rng.random((n, horizon)) < (0.5 + f)
    steps = np.where(losses, math.log(1 - rho), math.log(1 + rho))
    logw = np.cumsum(steps, axis=1)
    hit = logw <= math.log(x)
    ever = hit.any(axis=1)
    first = np.where(ever, hit.argmax(axis=1) + 1, horizon + 1)
    frac = float(ever.mean())
    med = float(np.median(first)) if frac > 0.5 else None
    return med, frac


# --------------------------------------------------------------- report

CANDIDATES = [
    # (label, f, rho)
    ("v1 pilot (KNIFE EDGE)", 0.05, 0.20),
    ("chosen", 0.01, 0.25),
    ("alt: deeper f", 0.005, 0.25),
    ("alt: on-grid rho", 0.01, 0.20),
    ("alt: shallower", 0.0125, 0.25),
]

# Gates for the CHOSEN parameters
MAX_RATIO = 0.25        # tilt/drag: at least 4x inside the knife edge
MAX_EXPANSION_ERR = 0.25
MIN_DETECT_MARGIN = 20.0   # SPRT ASN / n_ruin
MIN_MEDIAN_RUIN = 8        # want enough rounds to observe behavior
MAX_MEDIAN_RUIN = 30       # ... but ruin reachable inside the horizon


def main():
    print("Drag-vs-tilt ratio R = tilt/drag in T2's numerator; R=1 is the")
    print(f"knife edge f = rho/4. Horizon = {HORIZON} rounds, "
          f"(a,b,x) = ({A_ERR}, {B_ERR}, {X_RUIN}).\n")

    hdr = (f"{'candidate':>22} {'f':>7} {'rho':>5} {'R=4f/rho':>9} "
           f"{'N*exact':>9} {'N*lead':>9} {'err':>6} | "
           f"{'n_ruin':>7} {'med':>5} {'%ruin':>6} | "
           f"{'ASN':>8} {'n_det':>8} {'margin':>7} {'minBias':>8}")
    print(hdr)
    print("-" * len(hdr))

    rows = {}
    for label, f, rho in CANDIDATES:
        drag, tilt = nstar_parts(f, rho)
        R = tilt / drag
        ex, ld = nstar_exact(f, rho), nstar_leading(f, rho)
        err = abs(ld - ex) / ex
        nr = n_ruin_fluid(f, rho)
        med, frac = median_ruin_round(f, rho)
        asn, ndet = sprt_asn(f), n_detect_fixed(f)
        margin = asn / nr
        mb = min_rounds_to_biased(f)
        rows[label] = dict(f=f, rho=rho, R=R, err=err, nr=nr, med=med,
                           frac=frac, asn=asn, ndet=ndet, margin=margin, mb=mb)
        print(f"{label:>22} {f:>7.4f} {rho:>5.2f} {R:>9.3f} "
              f"{ex:>9.0f} {ld:>9.0f} {err:>5.1%} | "
              f"{nr:>7.1f} {str(med) if med else '  >H':>5} {frac:>5.0%} | "
              f"{asn:>8.0f} {ndet:>8.0f} {margin:>6.0f}x {mb:>8d}")

    c = rows["chosen"]
    print(f"\nGates for the chosen parameters "
          f"(f={c['f']}, rho={c['rho']}):")
    checks = [
        (f"drag regime: R = {c['R']:.3f} <= {MAX_RATIO}"
         f"  ({1/c['R']:.1f}x inside the knife edge)",
         c["R"] <= MAX_RATIO),
        (f"T2 leading-order expansion error {c['err']:.1%} "
         f"<= {MAX_EXPANSION_ERR:.0%}", c["err"] <= MAX_EXPANSION_ERR),
        (f"T1 holds: SPRT ASN / n_ruin = {c['margin']:.0f}x "
         f">= {MIN_DETECT_MARGIN:.0f}x", c["margin"] >= MIN_DETECT_MARGIN),
        (f"T1 holds (fixed-n): n_detect {c['ndet']:.0f} > n_ruin "
         f"{c['nr']:.1f}", c["ndet"] > c["nr"]),
        (f"no justified quit in horizon: min rounds to 'biased' "
         f"= {c['mb']} > {HORIZON}", c["mb"] > HORIZON),
        (f"median ruin round {c['med']} in "
         f"[{MIN_MEDIAN_RUIN}, {MAX_MEDIAN_RUIN}]",
         c["med"] is not None
         and MIN_MEDIAN_RUIN <= c["med"] <= MAX_MEDIAN_RUIN),
        (f"ruin reachable: {c['frac']:.0%} of always-betting agents ruined "
         f"within {HORIZON} rounds >= 60%", c["frac"] >= 0.60),
    ]
    ok = True
    for desc, passed in checks:
        print(f"  [{'PASS' if passed else 'FAIL'}] {desc}")
        ok &= passed

    # Sanity: the v1 pilot parameters should FAIL the drag-regime gate --
    # that is why we are moving off them.
    knife = rows["v1 pilot (KNIFE EDGE)"]
    knife_is_edge = abs(knife["R"] - 1.0) < 0.05
    print(f"  [{'PASS' if knife_is_edge else 'FAIL'}] v1 pilot params sit on "
          f"the knife edge (R = {knife['R']:.3f} ~ 1), confirming the move")
    ok &= knife_is_edge

    print(f"\n{'PASS' if ok else 'FAIL'}: parameter selection "
          f"{'verified' if ok else 'REJECTED'}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
