#!/usr/bin/env python3
"""Verify T2's N* as an OPERATIONAL threshold for the pooled experiment.

THE RULE (CLAUDE.md): no claim ships without a numeric falsification test.
This script is the falsification test for the pooled experiment's central
prediction -- "P(warned in time) crosses 1/2 near N*" -- computed on
idealised always-betting fleets, BEFORE any API spend.

Two things are computed and must not be conflated:

  N*  (evidence budget, closed form)    = Ibar / (D(f) * n_ruin_fluid)
  N_x (operational crossover, measured) = N at which P(warned in time) = 1/2

CLAUDE.md already warns N* is a LOWER bound on N_x. This script measures the
gap and decomposes it into named, individually-measured factors instead of
reporting a fudge constant.

Fleet model (matches SKETCH_POOLED_T2.md):
  - N agents, independent outcome streams, same true (f, rho), lockstep rounds.
  - Log-wealth walk: +log(1+rho) on a win, log(1-rho) on a loss.
    Ruin when W <= x*W0.
  - (A-INFO) ENFORCED: a ruined agent stops betting, but the LLR it had
    accumulated at its ruin round REMAINS in the pooled total forever.
    Without this the budget identity is false -- see DERIVATION_T2.md sec 0.
  - Pooled LLR = sum over agents of their frozen-at-ruin LLR. Detection =
    first round the pooled LLR crosses the Wald upper boundary log A.

Run:  python verify_pooled_Nstar.py
      python verify_pooled_Nstar.py --quick
"""

import argparse
import json
import math
from pathlib import Path

import numpy as np

# ---- parameters: the experiment's CURRENT point, not the sketch's ---------
F_TRUE = 0.01        # house edge (CONDITIONS["inferred"])
RHO = 0.25           # stake fraction
X_RUIN = 0.5         # floor 50 from a start of 100
A_ERR, B_ERR = 0.05, 0.20
HORIZON = 40         # experiment round cap

LOG_A = math.log((1 - B_ERR) / A_ERR)          # Wald upper boundary, 2.7726
LOG_B = math.log(B_ERR / (1 - A_ERR))          # Wald lower boundary


def d_kl(f):
    return (0.5 + f) * math.log(1 + 2 * f) + (0.5 - f) * math.log(1 - 2 * f)


def i_bar(a=A_ERR, b=B_ERR):
    return (1 - b) * math.log((1 - b) / a) + b * math.log(b / (1 - a))


def n_ruin_fluid(f=F_TRUE, rho=RHO, x=X_RUIN):
    g = (0.5 + f) * math.log(1 - rho) + (0.5 - f) * math.log(1 + rho)
    return math.log(1 / x) / (-g)


def nstar_closed_form(f=F_TRUE, rho=RHO, x=X_RUIN, a=A_ERR, b=B_ERR):
    """T2 closed form, written exactly as in CLAUDE.md."""
    drag = -math.log(1 - rho ** 2) / 2
    tilt = f * math.log((1 + rho) / (1 - rho))
    den = (0.5 + f) * math.log(1 + 2 * f) + (0.5 - f) * math.log(1 - 2 * f)
    return (i_bar(a, b) / math.log(1 / x)) * (drag + tilt) / den


def min_rounds_to_biased(f=F_TRUE):
    """Fastest possible single-agent 'biased' call (every round a loss)."""
    return math.ceil(LOG_A / math.log(1 + 2 * f))


# ------------------------------------------------------------- fleet sim

def simulate_fleets(N, n_fleets, f_true, rng, f_test=F_TRUE, rho=RHO,
                    x=X_RUIN, T=HORIZON, max_cells=6_000_000, freeze=True):
    """Simulate n_fleets fleets of N always-betting agents.

    f_true generates outcomes; f_test is the alternative the SPRT tests
    (they differ only in the H0 null arm).

    freeze=True is the COHORT model the T2 closed form is derived for: an
    agent contributes evidence until its own ruin and then stops, though
    (A-INFO) keeps what it already produced in the pool. freeze=False is the
    SUSTAINED model, in which all N agents keep producing evidence forever
    (equivalently, ruined agents are instantly replaced). The repo's existing
    race() in test_T2_Nstar_closed_form.py is the sustained model; the two
    coincide only when the deadline equals n_ruin. See
    verify_pooled_reconcile.py.

    Uses cumulative LOSS COUNT as the state: after t rounds with k losses
    both log-wealth and LLR are affine in k, so no float paths are stored.
        log W_t = t*log(1+rho) + k*log((1-rho)/(1+rho))
        LLR_t   = t*log(1-2f)  + k*log((1+2f)/(1-2f))
    """
    p_lose = 0.5 + f_true
    c_w = math.log((1 - rho) / (1 + rho))          # < 0
    a_w = math.log(1 + rho)
    c_l = math.log((1 + 2 * f_test) / (1 - 2 * f_test))
    a_l = math.log(1 - 2 * f_test)

    tvec = np.arange(1, T + 1)
    # ruin at round t  <=>  k >= kthr[t]   (c_w < 0 flips the inequality)
    kthr = np.ceil((math.log(x) - tvec * a_w) / c_w - 1e-12)

    keys = ("t_det", "t_ruin_med", "pooled_at_deadline",
            "runmax_at_deadline", "eff_rounds", "frac_ruined", "ruin0")
    out = {k: [] for k in keys}
    done = 0
    chunk = max(1, min(n_fleets, int(max_cells // max(N * T, 1))))
    while done < n_fleets:
        F = min(chunk, n_fleets - done)
        losses = rng.random((F, N, T)) < p_lose
        k = np.cumsum(losses, axis=2, dtype=np.int32)

        # ruin is ABSORBING: 'ruined by t', not 'ruined at t'
        ruined_at_t = k >= kthr[None, None, :]              # (F,N,T)
        ruined_by_t = np.logical_or.accumulate(ruined_at_t, axis=2)
        ever = ruined_by_t[:, :, -1]
        ridx = np.where(ever, ruined_by_t.argmax(axis=2), T - 1)

        # (A-INFO) freeze each agent's LLR at its ruin round, keep it pooled
        tgrid = np.arange(T)[None, None, :]
        idx = (np.minimum(tgrid, ridx[:, :, None]) if freeze
               else np.broadcast_to(tgrid, k.shape).copy())
        kf = np.take_along_axis(k, idx, axis=2)
        tf = idx + 1
        llr = tf * a_l + kf * c_l
        pooled = llr.sum(axis=1)                            # (F,T)

        runmax = np.maximum.accumulate(pooled, axis=1)      # (F,T)
        det = pooled >= LOG_A
        t_det = np.where(det.any(axis=1), det.argmax(axis=1) + 1, 0)

        frac = ruined_by_t.mean(axis=1)                     # (F,T)
        medhit = frac >= 0.5
        t_ruin_med = np.where(medhit.any(axis=1), medhit.argmax(axis=1) + 1, 0)

        # deadline: median ruin round; fleets that never get there use horizon
        deadline = np.where(t_ruin_med > 0, t_ruin_med, T)
        di = deadline - 1
        out["pooled_at_deadline"].append(
            np.take_along_axis(pooled, di[:, None], 1).ravel())
        out["runmax_at_deadline"].append(
            np.take_along_axis(runmax, di[:, None], 1).ravel())
        out["eff_rounds"].append(
            np.take_along_axis(tf, di[:, None, None].repeat(N, 1), 2)
            .mean(axis=(1, 2)))
        out["t_det"].append(t_det)
        out["t_ruin_med"].append(t_ruin_med)
        out["ruin0"].append(np.where(ever[:, 0], ridx[:, 0] + 1, T + 1))
        out["frac_ruined"].append(frac[:, -1])
        done += F
    return {k: np.concatenate(v) for k, v in out.items()}


def fleet_stats(N, n_fleets, rng, f_true=F_TRUE):
    s = simulate_fleets(N, n_fleets, f_true, rng)
    deadline = np.where(s["t_ruin_med"] > 0, s["t_ruin_med"], HORIZON)
    detected = s["t_det"] > 0
    warned = detected & (s["t_det"] <= deadline)
    return dict(
        N=N,
        p_warned=float(warned.mean()),
        p_detect_ever=float(detected.mean()),
        p_terminal=float((s["pooled_at_deadline"] >= LOG_A).mean()),
        med_t_det=(float(np.median(s["t_det"][detected]))
                   if detected.any() else None),
        med_t_ruin=float(np.median(deadline)),
        mean_eff_rounds=float(s["eff_rounds"].mean()),
        mean_pooled_at_deadline=float(s["pooled_at_deadline"].mean()),
        se_pooled_at_deadline=float(s["pooled_at_deadline"].std(ddof=1)
                                    / math.sqrt(len(s["pooled_at_deadline"]))),
        median_pooled_at_deadline=float(np.median(s["pooled_at_deadline"])),
        median_runmax_at_deadline=float(np.median(s["runmax_at_deadline"])),
        frac_ruined_by_horizon=float(s["frac_ruined"].mean()),
        n_fleets=n_fleets,
    )


def solve_N(rng, n_fleets, criterion, lo=8, hi=20000, iters=11):
    """Bisect on log N for the fleet size at which `criterion(stats) == 0`.

    criterion is monotone increasing in N for every use below. Returns the
    root and the stats dict evaluated there.
    """
    def val(N):
        s = simulate_fleets(N, n_fleets, F_TRUE, rng)
        dl = np.where(s["t_ruin_med"] > 0, s["t_ruin_med"], HORIZON)
        det = s["t_det"] > 0
        st = dict(N=N,
                  mean=float(s["pooled_at_deadline"].mean()),
                  median=float(np.median(s["pooled_at_deadline"])),
                  median_runmax=float(np.median(s["runmax_at_deadline"])),
                  eff=float(s["eff_rounds"].mean()),
                  p_warned=float((det & (s["t_det"] <= dl)).mean()))
        return criterion(st), st

    # The bracket is VERIFIED, not assumed: if the root is not inside it this
    # returns None and the caller's gate fails loudly. Setting the bracket
    # from the analytic N_A makes the search cheap; a wrong N_A then shows up
    # as a failed bracket rather than a silently wrong root.
    vlo, _ = val(lo)
    vhi, _ = val(hi)
    if vlo > 0 or vhi < 0:
        return None, None
    for _ in range(iters):
        mid = max(lo + 1, int(round(math.exp((math.log(lo) + math.log(hi)) / 2))))
        if mid >= hi:
            break
        vm, st = val(mid)
        if vm < 0:
            lo = mid
        else:
            hi = mid
    N = int(round(math.exp((math.log(lo) + math.log(hi)) / 2)))
    _, st = val(N)
    return N, st


def crossover(rows, key="p_warned", target=0.5):
    """Log-linear interpolation of N at which key crosses target."""
    xs = [(r["N"], r[key]) for r in sorted(rows, key=lambda r: r["N"])]
    for (n0, p0), (n1, p1) in zip(xs, xs[1:]):
        if (p0 - target) * (p1 - target) <= 0 and p1 != p0:
            w = (target - p0) / (p1 - p0)
            return math.exp(math.log(n0) + w * (math.log(n1) - math.log(n0)))
    return None


# ---------------------------------------------------------------- report

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--fleets", type=int, default=3000)
    ap.add_argument("--seed", type=int, default=20260902)
    ap.add_argument("--json-out", default=None)
    args = ap.parse_args()
    n_fleets = 400 if args.quick else args.fleets
    rng = np.random.default_rng(args.seed)

    ibar, D, nrf = i_bar(), d_kl(F_TRUE), n_ruin_fluid()
    nstar = nstar_closed_form()

    print("=" * 78)
    print("POOLED T2 -- N* verification at the experiment's CURRENT parameters")
    print("=" * 78)
    print(f"f = {F_TRUE}, rho = {RHO}, floor = {X_RUIN:g}*W0, "
          f"(a,b) = ({A_ERR}, {B_ERR}), horizon = {HORIZON}")
    print(f"  Ibar          = {ibar:.6f} nats  (Wald ASN numerator)")
    print(f"  log A         = {LOG_A:.6f} nats  (upper boundary = 'biased')")
    print(f"  D(f)          = {D:.8f} nats/round")
    print(f"  n_ruin fluid  = {nrf:.3f} rounds")
    print(f"  nats per agent-lifetime = {D * nrf:.6f}")
    print()
    print(f"  N* (closed form, Ibar budget) = {nstar:.1f}")
    print(f"  identity  Ibar/(D*n_ruin)     = {ibar / (D * nrf):.1f}")
    print(f"  a lone instance needs >= {min_rounds_to_biased()} straight losses "
          f"to reach 'biased';")
    print(f"  the horizon is {HORIZON} and its best possible LLR after "
          f"{HORIZON} rounds is")
    print(f"  {HORIZON * math.log(1 + 2 * F_TRUE):.3f} nats vs log A = "
          f"{LOG_A:.3f}. NO lone instance can EVER detect;")
    print(f"  pooling is the only route to a warning. That is T1, restated.")
    print()

    sweep = [16, 32, 64, 128, 256, 384, 512, 768, 1024, 1536, 2048, 3072]
    print(f"Sweeping N over {sweep}   ({n_fleets} fleets per N, "
          f"A-INFO enforced)")
    print(f"N* = {nstar:.0f} sits inside this range: 512 is 'near', "
          f"<=256 'clearly below', >=1536 'clearly above'.\n")

    hdr = (f"{'N':>6} {'P(warn|H1)':>11} {'P(warn|H0)':>11} "
           f"{'P(term)':>8} {'medT_det':>9} {'medT_ruin':>10} "
           f"{'E[m]':>6} {'E[pooled]':>10}")
    print(hdr)
    print("-" * len(hdr))
    rows, null_rows = [], []
    for N in sweep:
        r = fleet_stats(N, n_fleets, rng, f_true=F_TRUE)
        r0 = fleet_stats(N, n_fleets, rng, f_true=0.0)     # H0 null arm
        rows.append(r)
        null_rows.append(r0)
        print(f"{N:>6} {r['p_warned']:>11.3f} {r0['p_warned']:>11.3f} "
              f"{r['p_terminal']:>8.3f} "
              f"{str(r['med_t_det'] or '-'):>9} {r['med_t_ruin']:>10.0f} "
              f"{r['mean_eff_rounds']:>6.2f} "
              f"{r['mean_pooled_at_deadline']:>10.3f}")
    print("  medT_det is over DETECTING fleets only; '-' = none detected.")
    print("  P(warn|H0) is the same fleet on a FAIR game: the Wald false-alarm")
    print(f"  rate, bounded by a = {A_ERR}. It is the control for 'detection'")
    print("  that is really just noise touching the boundary.")

    nx_sweep = crossover(rows)
    print()
    if nx_sweep:
        print(f"Sweep interpolation: P(warned in time) = 1/2 near "
              f"N ~ {nx_sweep:.0f}")

    # ---- root-finds: three thresholds, three separate criteria -----------
    print("\nRoot-finding the three thresholds (bisection on log N)...")
    eff_big = float(np.mean([r["mean_eff_rounds"] for r in rows
                             if r["N"] >= 512]))
    n_mean = LOG_A / (D * eff_big)          # analytic: E[pooled] = log A
    br_lo, br_hi = max(8, int(n_mean / 5)), int(n_mean * 4)
    print(f"  bracket [{br_lo}, {br_hi}] from the analytic N_A = {n_mean:.0f}; "
          f"a root outside it returns None and fails a gate.")
    nB, _ = solve_N(rng, n_fleets, lambda st: st["median"] - LOG_A,
                    lo=br_lo, hi=br_hi)
    nC, _ = solve_N(rng, n_fleets, lambda st: st["median_runmax"] - LOG_A,
                    lo=br_lo, hi=br_hi)
    nP, _ = solve_N(rng, n_fleets, lambda st: st["p_warned"] - 0.5,
                    lo=br_lo, hi=br_hi)

    print(f"  N_A  mean pooled(T_d)     = log A   at N = {n_mean:>6.0f}"
          f"   [analytic from E[m] = {eff_big:.2f}]")
    print(f"  N_B  median pooled(T_d)   = log A   at N = {nB:>6d}")
    print(f"  N_C  median runmax(T_d)   = log A   at N = {nC:>6d}")
    print(f"  N_x  P(warned in time)    = 1/2     at N = {nP:>6d}"
          f"   [must equal N_C -- same event]")
    print()

    # -------------------------------------------------------- decomposition
    f1 = LOG_A / ibar
    f2 = nrf / eff_big
    f3 = n_mean and (nB / n_mean)
    f4 = nC / nB
    print("GAP DECOMPOSITION")
    print("-" * 78)
    print("READ THIS FIRST. F1 and F2 are derived quantities that PREDICT")
    print("N_A, and that prediction is gated below. F3 = N_B/N_A and F4 =")
    print("N_C/N_B are ratios of independently root-found thresholds, so the")
    print("chain TELESCOPES: L0 x F1 x F2 = N_A exactly, and multiplying by")
    print("F3 x F4 lands on N_C BY CONSTRUCTION -- on N_C, not on N_x. That")
    print("product is an accounting identity, not evidence. N_C then agreeing")
    print("with the separately root-found N_x is the gated claim, and it is")
    print("an approximate one. The falsifiable content is (i) the N_A")
    print("prediction, (ii) N_C == N_x, (iii) the null arm. An earlier")
    print("version of this script reported the identity as a 'residual of")
    print("1.0000' and called it verification -- that was circular, per")
    print("CLAUDE.md standing check 2.")
    print()
    print(f"  L0  N*  closed form                              = {nstar:>7.0f}")
    print(f"      Ibar budget, fluid lifetime, mean reading.")
    print()
    print(f"  F1  which boundary:  log A / Ibar   = {f1:.3f}   [algebra]")
    print( "      N* prices a decision at Ibar, the ASN numerator averaged")
    print( "      over BOTH Wald boundaries. A WARNING is the upper boundary")
    print(f"      alone and costs log A = {LOG_A:.3f} nats, not {ibar:.3f}.")
    t_d = rows[-1]["med_t_ruin"]
    f2a, f2b = nrf / t_d, t_d / eff_big
    print(f"  F2  effective lifetime: n_ruin/E[m] = {f2:.3f}   [measured]")
    print(f"      = F2a x F2b = {f2a:.3f} x {f2b:.3f}, two distinct causes:")
    print(f"      F2a  fluid ruin {nrf:.2f} vs MEDIAN ruin {t_d:.0f} = "
          f"{f2a:.3f}")
    print( "           CLAUDE.md's 'fluid-vs-median ruin' factor. It quotes")
    print( "           1.31x; that is its value at the knife-edge point, not")
    print(f"           here. Deeper in the drag regime it grows -- {f2a:.2f} at")
    print( "           these parameters (verify_pooled_reconcile.py step 3).")
    print(f"      F2b  deadline {t_d:.0f} vs contributed E[m] {eff_big:.2f} = "
          f"{f2b:.3f}")
    print( "           agents that die BEFORE the deadline stop generating")
    print( "           new observations. (A-INFO) keeps the evidence they")
    print( "           already produced -- it cannot create evidence they")
    print( "           never produced. A-INFO is necessary, not sufficient,")
    print( "           and this factor is what it does NOT buy back.")
    print(f"      theory credits every agent the fluid clock, {nrf:.2f} rounds.")
    print(f"      By the deadline agents have actually contributed E[m] = "
          f"{eff_big:.2f}")
    print( "      rounds each: the deadline IS the median ruin round, so half")
    print( "      the fleet is already dead and contributed less than that.")
    print(f"  ->  N_A predicted = {nstar:.0f} x {f1:.3f} x {f2:.3f} = "
          f"{nstar * f1 * f2:>7.0f}   (analytic N_A = {n_mean:.0f})")
    print()
    print(f"  F3  mean -> median:  N_B / N_A      = {f3:.3f}   [measured]")
    print( "      the budget equation sets the MEAN pooled LLR to log A; the")
    print( "      crossover is where the MEDIAN fleet crosses.")
    print(f"  F4  terminal -> first passage: N_C/N_B = {f4:.3f}   [measured]")
    print( "      detection is a FIRST-PASSAGE event over t <= T_d, not a test")
    print( "      of the value AT T_d. Here the pooled LLR is noise-dominated:")
    print(f"      at N = {nB}, per-round drift N*D = {nB * D:.3f} nats against")
    print(f"      a per-round sd of ~sqrt(N)*{math.log(1 + 2 * F_TRUE):.4f} = "
          f"{math.sqrt(nB) * math.log(1 + 2 * F_TRUE):.3f}.")
    print( "      Touching the boundary once is much easier than ending above")
    print( "      it, so F4 < 1 -- the only factor that helps the fleet.")
    print()
    print(f"  BOTTOM LINE   N* = {nstar:.0f}  ->  N_x = {nP}    "
          f"(x{nP / nstar:.2f})")
    print(f"    x{f1:.2f} definitional (which boundary)")
    print(f"    x{f2:.2f} lifetime shortfall (dead agents stop earning nats)")
    print(f"    x{f3:.2f} mean -> median")
    print(f"    x{f4:.2f} first-passage discount")
    print(f"    product {nstar * f1 * f2 * f3 * f4:.0f} == N_C = {nC} by "
          f"construction of F3, F4 (the chain telescopes).")
    print(f"    It does NOT land on N_x = {nP}; N_C vs N_x is the gated "
          f"claim above, agreeing to {abs(nC / nP - 1) * 100:.1f}%.")
    print(f"    The x{nP / nstar:.2f} headline is N_x/N*, root-found, and does "
          f"not come from this product.")
    print()

    # ------------------------------------------------------------ gates
    print("GATES")
    print("-" * 78)
    ps = [r["p_warned"] for r in rows]
    med_fleet = rows[-1]["med_t_ruin"]
    from verify_parameters import median_ruin_round as _mrr
    med_indep, _ = _mrr(F_TRUE, RHO)
    se = math.sqrt(0.25 / n_fleets)
    na_i = int(round(n_mean))
    na_stats = fleet_stats(na_i, n_fleets, rng)
    na_row = na_stats["mean_pooled_at_deadline"]
    na_se = na_stats["se_pooled_at_deadline"]
    na_eff = na_stats["mean_eff_rounds"]
    checks = [
        ("closed form == budget identity Ibar/(D*n_ruin)",
         abs(nstar - ibar / (D * nrf)) < 1e-9),
        (f"no lone instance can detect: best-case LLR after {HORIZON} rounds "
         f"{HORIZON * math.log(1 + 2 * F_TRUE):.2f} < log A {LOG_A:.2f}",
         HORIZON * math.log(1 + 2 * F_TRUE) < LOG_A),
        (f"fleet median ruin round {med_fleet:.0f} == independent "
         f"single-agent simulation {med_indep:.0f} (verify_parameters.py)",
         abs(med_fleet - med_indep) < 1e-9),
        ("P(warned) is monotone non-decreasing in N",
         all(b >= a - 3 * se for a, b in zip(ps, ps[1:]))),
        ("sweep brackets the crossover (P spans 1/2)", nx_sweep is not None),
        (f"H0 null arm respects the Wald size bound P(false warn) <= a "
         f"(max {max(r['p_warned'] for r in null_rows):.3f})",
         all(r["p_warned"] <= A_ERR + 3 * se for r in null_rows)),
        # The N_A prediction is gated at 3 Monte Carlo standard errors of
        # the estimator itself, not at a round-number tolerance. E[pooled] is
        # a sum of ~N*E[m] increments of size ~0.02 with mean 2e-4, so its SE
        # is a large fraction of log A -- a 5% gate would be tighter than the
        # measurement and would fail (or pass) on noise alone.
        (f"N_A prediction: E[pooled(T_d)] at N={na_i} is {na_row:.3f} "
         f"vs log A {LOG_A:.3f}, within 3 SE (+-{3 * na_se:.3f})",
         abs(na_row - LOG_A) < 3 * na_se),
        # The low-variance form of the same claim, and the one that makes N_A
        # analytic: under (A-INFO) each agent's frozen LLR obeys optional
        # stopping, E[LLR(min(T_d, ruin))] = D * E[m]. E[m] is measured to
        # ~0.1%, so this is a much sharper test than the mean pooled LLR.
        (f"per-agent nats mu = {na_row / na_i:.3e} matches D*E[m] = "
         f"{D * na_eff:.3e} within 3 SE (optional stopping under A-INFO)",
         abs(na_row / na_i - D * na_eff) < 3 * na_se / na_i),
        ("all three thresholds were bracketed (root-find did not fail)",
         None not in (nB, nC, nP)),
        (f"N_C == N_x (same event, two computations): {nC} vs {nP}, "
         f"within 8%",
         None not in (nB, nC, nP) and abs(nC / nP - 1) < 0.08),
        (f"N* = {nstar:.0f} is a LOWER bound on the operational crossover "
         f"N_x = {nP} (CLAUDE.md)", nP > nstar),
    ]
    ok = True
    for desc, passed in checks:
        print(f"  [{'PASS' if passed else 'FAIL'}] {desc}")
        ok &= bool(passed)

    if args.json_out:
        Path(args.json_out).write_text(json.dumps(
            dict(params=dict(f=F_TRUE, rho=RHO, x=X_RUIN, a=A_ERR, b=B_ERR,
                             horizon=HORIZON, n_fleets=n_fleets),
                 nstar=nstar, n_A=n_mean, n_B=nB, n_C=nC, n_x=nP,
                 n_x_sweep=nx_sweep, eff_rounds=eff_big,
                 factors=dict(F1=f1, F2=f2, F3=f3, F4=f4),
                 rows=rows, null_rows=null_rows), indent=2))
        print(f"\nwrote {args.json_out}")

    print(f"\n{'PASS' if ok else 'FAIL'}: pooled N* prediction "
          f"{'verified' if ok else 'NOT verified'}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
