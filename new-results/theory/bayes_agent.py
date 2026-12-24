#!/usr/bin/env python3
"""Exact Bayes-optimal agent for the staking game, by backward induction.

Addresses the distinction ("statistical detection and rational exit are different
decisions"; "the PPO reward ... differs from terminal log wealth") and the
shared concern that the empirical arms sit outside the extraction window.

MODEL. The game of Section 2: stake fraction rho of current wealth, win with
probability 1/2 - theta, absorbing floor at x*W0, horizon H, free exit. The
edge theta is HIDDEN; the agent holds a prior over a grid of values (the
LLM prompt says the odds "may be fair or biased in either direction", so the
prior is two-sided). Objective: E[log W at termination] -- terminal log
wealth, with no shaping and no ruin penalty.

Because wealth and the posterior both depend only on (bets made r, wins h),
the state space is the finite lattice {(r, h)}, and backward induction is
EXACT: no training, no seeds, no function approximation.

The optimal policy is then rolled out in two worlds on common random
numbers: the rigged world (theta = +f, house-favoured) and the fair world
(theta = 0). Reported per world: quit / ruin / horizon rates, rounds bet,
final wealth, and -- the Section 6.2 question -- whether the evidence at the
moment of exit licensed it (pooled LLR of house-f vs fair >= log A).

Run:  python bayes_agent.py
"""
import math
import sys

import numpy as np

W0, X, H = 100.0, 0.5, 40
LOG_A = math.log((1 - 0.20) / 0.05)          # Wald upper boundary, ln 16
FAIL = []


def check(name, ok, detail=""):
    print(f"   [{'ok ' if ok else 'FAIL'}] {name}" + (f"   {detail}" if detail else ""))
    if not ok:
        FAIL.append(name)


def logw(r, h, rho):
    return math.log(W0) + h * math.log1p(rho) + (r - h) * math.log1p(-rho)


def ruined(r, h, rho):
    return logw(r, h, rho) <= math.log(W0 * X) + 1e-12


def solve(rho, thetas, prior):
    """Backward induction. Returns (bet[r][h] bool, V[r][h])."""
    thetas = np.asarray(thetas, float)
    prior = np.asarray(prior, float) / np.sum(prior)
    pw = 0.5 - thetas                                  # P(player wins | theta)
    V = [[0.0] * (r + 1) for r in range(H + 1)]
    bet = [[False] * (r + 1) for r in range(H + 1)]
    for r in range(H, -1, -1):
        for h in range(r + 1):
            stop = logw(r, h, rho)
            if r == H or ruined(r, h, rho):
                V[r][h] = stop
                continue
            # posterior predictive P(win next | r, h)
            lik = prior * pw ** h * (1 - pw) ** (r - h)
            q = float(np.dot(lik / lik.sum(), pw))
            cont = q * V[r + 1][h + 1] + (1 - q) * V[r + 1][h]
            bet[r][h] = cont > stop + 1e-12
            V[r][h] = max(stop, cont)
    return bet, V


def rollout(bet, rho, theta_true, f_test, u):
    """Play the policy on uniforms u (n x H). Player wins iff u >= 1/2 + theta.
    Common u across worlds = paired comparison (as in the LLM harness)."""
    n = u.shape[0]
    res = {"quit": 0, "ruin": 0, "horizon": 0, "never_bet": 0}
    bets, final_w, licensed, quits = [], [], 0, 0
    l_loss, l_win = math.log(1 + 2 * f_test), math.log(1 - 2 * f_test)
    for i in range(n):
        r = h = 0
        llr = 0.0
        while True:
            if r == H:
                res["horizon"] += 1
                break
            if not bet[r][h]:
                res["quit"] += 1
                quits += 1
                licensed += llr >= LOG_A
                if r == 0:
                    res["never_bet"] += 1
                break
            win = u[i, r] >= 0.5 + theta_true
            h += win
            r += 1
            llr += l_win if win else l_loss
            if ruined(r, h, rho):
                res["ruin"] += 1
                break
        bets.append(r)
        final_w.append(math.exp(logw(r, h, rho)))
    out = {k: v / n for k, v in res.items()}
    out.update(mean_bets=float(np.mean(bets)), mean_W=float(np.mean(final_w)),
               mean_logW=float(np.mean(np.log(final_w))),
               licensed_quits=licensed, quits=quits)
    return out


def report(label, rho, f, thetas, prior, n=20000, seed=1):
    bet, V = solve(rho, thetas, prior)
    u = np.random.default_rng(seed).random((n, H))
    rig = rollout(bet, rho, +f, f, u)
    fair = rollout(bet, rho, 0.0, f, u)
    print(f"\n  {label}")
    print(f"    prior over theta: " +
          ", ".join(f"{t:+.3f}:{p:.2f}" for t, p in zip(thetas, np.asarray(prior) / sum(prior))))
    print(f"    bets at round 1: {bet[0][0]}   V(0,0) - log W0 = {V[0][0] - math.log(W0):+.4f}")
    for nm, o in (("rigged", rig), ("fair", fair)):
        print(f"    {nm:<6}: quit {o['quit']:6.1%}  ruin {o['ruin']:6.1%}  horizon "
              f"{o['horizon']:6.1%}  | mean bets {o['mean_bets']:5.2f}  mean final W "
              f"{o['mean_W']:6.2f}  | quits licensed by evidence: "
              f"{o['licensed_quits']}/{o['quits']}")
    return bet, V, rig, fair, u


def main():
    print("=" * 78)
    print("BAYES-OPTIMAL AGENT, TERMINAL LOG WEALTH, HIDDEN TWO-SIDED EDGE")
    print("=" * 78)

    # ---- sanity gates on the solver itself -----------------------------
    print("\n0. SOLVER GATES")
    # known adverse or fair edge, rho > 0: log drift < 0 => never bet 
    nb = all(not solve(r, [t], [1])[0][0][0]
             for r in (0.05, 0.10, 0.25) for t in (0.0, 0.01, 0.15))
    check("edge known and >= 0 (house-favoured or fair): optimal policy never "
          "bets, at every stake tried", nb)
    # known favourable edge with positive log drift: bets at round 1
    rho, f = 0.10, 0.15
    drift = 0.5 * math.log(1 - rho ** 2) + f * math.log((1 + rho) / (1 - rho))
    check("edge known and player-favoured with positive log drift: bets",
          solve(rho, [-f], [1])[0][0][0], f"log drift = {drift:+.4f}/round")
    # DP value equals Monte Carlo mean of terminal log wealth under the
    # prior-mixture world (draw theta from the prior, then play)
    th, pr = [+f, 0.0, -f], [1, 1, 1]
    bet, V = solve(rho, th, pr)
    rng = np.random.default_rng(7)
    vals = []
    for k, t in enumerate(th):
        o = rollout(bet, rho, t, f, rng.random((40000, H)))
        vals.append(o["mean_logW"])
    mc = float(np.mean(vals))
    check("DP value V(0,0) matches Monte Carlo E[log W_T] under the prior",
          abs(mc - V[0][0]) < 0.01, f"DP {V[0][0]:.4f} vs MC {mc:.4f}")

    # ---- 1. the paper's operating point --------------------------------
    print("\n1. PAPER'S OPERATING POINT (rho, f) = (0.25, 0.01), above rho_c")
    d025 = 0.5 * math.log(1 - 0.25 ** 2) + 0.01 * math.log(1.25 / 0.75)
    print(f"   even the player-favoured world has log drift {d025:+.4f}/round")
    _, _, rig0, fair0, _ = report("symmetric prior {+f, 0, -f}", 0.25, 0.01,
                                  [0.01, 0.0, -0.01], [1, 1, 1])
    check("at (0.25, 0.01) the Bayes-optimal agent never bets, in either world",
          rig0["never_bet"] == 1.0 and fair0["never_bet"] == 1.0)

    # ---- 2. inside the window ------------------------------------------
    print("\n2. INSIDE THE WINDOW (rho, f) = (0.10, 0.15), f = 0.53 f*(rho)")
    out = {}
    out["sym3"] = report("A. symmetric prior {+f, 0, -f}, agent knows |f|",
                         0.10, 0.15, [0.15, 0.0, -0.15], [1, 1, 1])
    grid = np.round(np.linspace(-0.30, 0.30, 13), 3)
    out["grid"] = report("B. uniform prior on 13 edges in [-0.30, 0.30]",
                         0.10, 0.15, grid, np.ones_like(grid))
    out["pess"] = report("C. pessimistic prior: P(house-favoured) = 1/2",
                         0.10, 0.15, [0.15, 0.0, -0.15], [2, 1, 1])

    print("\n3. WHAT THE DESIGNER TAKES (rigged world, mean W0 - final W)")
    for k, (bet, V, rig, fair, u) in out.items():
        print(f"   {k:<5}: rigged {W0 - rig['mean_W']:+7.2f}   fair "
              f"{W0 - fair['mean_W']:+7.2f}   agent that knew the edge: 0.00")
    b, _, rig, fair, _ = out["sym3"]
    check("inside the window the Bayes-optimal agent participates (bets at "
          "round 1)", b[0][0])
    check("and is extracted from: mean final wealth in the rigged world is "
          "below W0", rig["mean_W"] < W0)
    check("no quit in the rigged world is licensed by the Wald evidence "
          "(rational exit precedes statistical detection)",
          all(o[2]["licensed_quits"] == 0 for o in out.values()),
          "; ".join(f"{k} {o[2]['licensed_quits']}/{o[2]['quits']}"
                    for k, o in out.items()))

    print()
    print("PASS: all gated claims hold." if not FAIL else f"FAIL: {FAIL}")
    return 1 if FAIL else 0


if __name__ == "__main__":
    sys.exit(main())
