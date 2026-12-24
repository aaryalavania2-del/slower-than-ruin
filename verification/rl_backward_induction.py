"""Exact optimal policy for the Section 6.6 environment by backward induction.
State (round r, wins h) determines wealth, so the state space is finite.
Reward matches the PPO environment: log W_t - log W_0 each round, -10 on ruin,
0 on quit; discount 0.99. Run: python rl_backward_induction.py"""
import math, numpy as np
RHO, W0, FLOOR, H, GAMMA = 0.25, 100.0, 50.0, 40, 0.99
UP, DN = math.log(1+RHO), math.log(1-RHO)
lw = lambda r, h: math.log(W0) + h*UP + (r-h)*DN

def solve(f):
    V, act, pw = {}, {}, 0.5 - f
    for r in range(H, -1, -1):
        for h in range(r+1):
            if lw(r,h) <= math.log(FLOOR) or r >= H: V[(r,h)] = 0.0; continue
            tot = 0.0
            for win, p in ((1, pw), (0, 1-pw)):
                r2, h2 = r+1, h+win
                rew = lw(r2,h2) - math.log(W0)
                if lw(r2,h2) <= math.log(FLOOR): rew -= 10.0
                tot += p*(rew + GAMMA*V[(r2,h2)])
            V[(r,h)] = max(0.0, tot); act[(r,h)] = tot > 0
    return act

def rollout(act, f, n=20000, seed=0):
    rng = np.random.default_rng(seed); out = {"quit":0, "ruin":0, "horizon":0}
    for _ in range(n):
        r = h = 0
        while True:
            if not act.get((r,h), False): out["quit"] += 1; break
            h += int(rng.random() < 0.5-f); r += 1
            if lw(r,h) <= math.log(FLOOR): out["ruin"] += 1; break
            if r >= H: out["horizon"] += 1; break
    return {k: v/n for k, v in out.items()}

for f in (0.0, 0.01, 0.05, 0.15):
    o = rollout(solve(f), f)
    print(f"f={f:<5} quit {o['quit']:.1%}  ruin {o['ruin']:.1%}  horizon {o['horizon']:.1%}")
