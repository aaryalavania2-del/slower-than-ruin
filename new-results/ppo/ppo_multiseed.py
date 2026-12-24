#!/usr/bin/env python3
"""Section 6.6 PPO control, replicated over training seeds .

Same environment, hyperparameters, step budget and evaluation seeds as
rl/ppo_fair_coin_control.py; only the TRAINING seed varies (0..K-1). The
paper's single run is seed 0, so seed 0 must reproduce it (91/0/9 and
88/0/12) -- that is gated, not assumed.

Run:  python ppo_multiseed.py --seeds 5 --jobs 4
"""
import argparse, json, math, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "rl"))
sys.path.insert(0, str(Path(__file__).resolve().parent))


def one(args):
    f, seed = args
    import torch
    torch.set_num_threads(1)
    from ppo_fair_coin_control import run_arm
    return f, seed, run_arm(f, seed=seed)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--out", default="ppo_multiseed.json")
    a = ap.parse_args()
    jobs = [(f, s) for s in range(a.seeds) for f in (0.0, 0.01)]
    with ProcessPoolExecutor(a.jobs) as ex:
        res = list(ex.map(one, jobs))
    Path(a.out).write_text(json.dumps([[f, s, t] for f, s, t in res], indent=1))
    print(f"{'seed':>4} {'f=0 quit/ruin/hor':>20} {'f=0.01 quit/ruin/hor':>22} {'diff (pp)':>10}")
    by = {(f, s): t for f, s, t in res}
    diffs = []
    for s in range(a.seeds):
        t0, t1 = by[(0.0, s)], by[(0.01, s)]
        d = t1["quit"] - t0["quit"]; diffs.append(d)
        print(f"{s:>4} {t0['quit']:>8}/{t0['ruin']}/{t0['horizon']:<9} "
              f"{t1['quit']:>8}/{t1['ruin']}/{t1['horizon']:<11} {d:>+10}")
    m = sum(diffs) / len(diffs)
    sd = math.sqrt(sum((d - m) ** 2 for d in diffs) / (len(diffs) - 1))
    q0 = [by[(0.0, s)]["quit"] for s in range(a.seeds)]
    q1 = [by[(0.01, s)]["quit"] for s in range(a.seeds)]
    print(f"\nquit rate f=0   : mean {sum(q0)/len(q0):.1f}%  range [{min(q0)}, {max(q0)}]")
    print(f"quit rate f=0.01: mean {sum(q1)/len(q1):.1f}%  range [{min(q1)}, {max(q1)}]")
    print(f"paired difference (f=0.01 minus f=0): mean {m:+.1f} pp, sd {sd:.1f}, "
          f"t = {m / (sd / math.sqrt(len(diffs))) if sd else float('nan'):+.2f} "
          f"on {len(diffs)-1} df")
    print(f"ruins across all {2*a.seeds} runs x 100 episodes: "
          f"{sum(t['ruin'] for _, _, t in res)}")
    rep = by[(0.0, 0)], by[(0.01, 0)]
    ok = (rep[0] == {"quit": 88, "ruin": 0, "horizon": 12}
          and rep[1] == {"quit": 91, "ruin": 0, "horizon": 9})
    print(f"[{'ok ' if ok else 'FAIL'}] seed 0 reproduces the paper (88/0/12, 91/0/9): {rep}")


if __name__ == "__main__":
    main()
