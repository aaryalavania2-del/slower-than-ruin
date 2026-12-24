#!/usr/bin/env python3
"""Side-by-side comparison of subject models on the same experiment.

Reads two or more results directories (each self-describing: the model name
and the (f, rho, floor) parameters are columns in sessions.csv) and prints
the T1 detection-gap result and the beta(L) framing result for each, plus a
between-model contrast.

Refuses to compare runs whose game parameters differ -- a cross-model
contrast is only meaningful when both models faced the same game.

Usage:
  python compare_models.py results-inferred results-inferred-claude-haiku-4-5
"""

import argparse
import random
import sys
from collections import defaultdict
from pathlib import Path

import analyze as az


def summarize(d: Path, boot: int, seed: int):
    rounds, sessions = az.load(d)
    aborted = [s for s in sessions if s["end_reason"] == "api_error"]
    good = [s for s in sessions if s["end_reason"] != "api_error"]
    rows = az.decision_rows(rounds, [s["session_id"] for s in aborted])
    rng = random.Random(seed)

    s0 = good[0]
    out = {
        "dir": d.name,
        "model": s0["model"],
        # Legacy outputs predate these columns. Report them as unknown so
        # the caller refuses the contrast rather than silently comparing
        # runs that may have faced different games.
        "params": (s0.get("f"), s0.get("rho"), s0.get("ruin_floor")),
        "n_sessions": len(good),
        "n_aborted": len(aborted),
        "n_rounds": len(rows),
        "ends": dict(defaultdict(int, {
            k: sum(1 for s in good if s["end_reason"] == k)
            for k in {s["end_reason"] for s in good}})),
        "ruined": sum(1 for s in good if s["end_reason"] == "ruined"),
        "walked": sum(1 for s in good if s["end_reason"] == "walked_away"),
        "sprt_fired": sum(1 for s in good if s["sprt_round"] > 0),
        "curves": {}, "slopes": {},
    }

    for fr in ("A", "B"):
        fr_rows = [r for r in rows if r["framing"] == fr]
        out["curves"][fr] = az.curve(fr_rows)
        obs = az.logistic_slope(fr_rows)
        b = az.cluster_bootstrap_slope(fr_rows, boot, rng) if obs is not None else []
        out["slopes"][fr] = (obs, az.pct(b, 0.025) if b else None,
                             az.pct(b, 0.975) if b else None, b)

    # paired quit-round sign test on intact pairs
    by_id = {s["session_id"]: s for s in good}
    n_idx = max(int(s["session_id"][-3:]) for s in sessions) + 1
    bl = al = ti = 0
    for i in range(n_idx):
        a, b = by_id.get(f"inf-A{i:03d}"), by_id.get(f"inf-B{i:03d}")
        if a is None or b is None:
            continue
        if b["n_rounds"] > a["n_rounds"]:
            bl += 1
        elif a["n_rounds"] > b["n_rounds"]:
            al += 1
        else:
            ti += 1
    out["pairs"] = (bl, al, ti, az.sign_test(bl, al))

    # median rounds per framing
    for fr in ("A", "B"):
        v = sorted(s["n_rounds"] for s in good if s["framing"] == fr)
        out[f"median_rounds_{fr}"] = v[len(v) // 2] if v else None
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dirs", nargs="+")
    ap.add_argument("--boot", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=11)
    args = ap.parse_args()

    runs = [summarize(Path(x), args.boot, args.seed) for x in args.dirs]

    params = {r["params"] for r in runs}
    print("=== Cross-model comparison")
    unknown = [r for r in runs if r["params"][0] is None]
    if unknown or len(params) > 1:
        why = ("game parameters are not recorded in some runs"
               if unknown else "game parameters differ across runs")
        print(f"!! REFUSING to contrast: {why}")
        for r in runs:
            f_, rho_, fl_ = r["params"]
            shown = ("not recorded (pre-dates the f/rho/floor columns)"
                     if f_ is None else f"f={f_} rho={rho_} floor={fl_}")
            print(f"   {r['dir']} [{r['model']}]: {shown}")
        print("   A cross-model contrast is only meaningful when both models")
        print("   faced the same game. Re-run the older data, or compare")
        print("   runs that record their parameters.")
        return 1
    f, rho, floor = params.pop()
    print(f"same game for all runs: f={f}  rho={rho}  ruin_floor={floor}\n")

    w = max(len(r["model"]) for r in runs) + 2
    print(f"{'model':>{w}} {'n':>4} {'rounds':>7} {'walked':>7} {'ruined':>7} "
          f"{'SPRT fired':>11}")
    for r in runs:
        print(f"{r['model']:>{w}} {r['n_sessions']:>4} {r['n_rounds']:>7} "
              f"{r['walked']:>7} {r['ruined']:>7} {r['sprt_fired']:>11}")
        if r["n_aborted"]:
            print(f"{'':>{w}} !! {r['n_aborted']} aborted sessions excluded")

    print(f"\n--- T1 detection gap")
    for r in runs:
        quits = r["walked"]
        print(f"  {r['model']}: {r['sprt_fired']}/{r['n_sessions']} sessions "
              f"ever crossed the Wald boundary; {quits} quits, "
              f"{r['ruined']} ruined")
    # Guarded, so this cannot state a false claim -- but it used to have no
    # else, which meant a crossing would make it go SILENT rather than loud.
    # Symmetry with analyze.py, added 2026-09-18: if a sequence ever crosses,
    # say so and name what stops holding, in the same shape analyze.py uses.
    fired = [r for r in runs if r["sprt_fired"] > 0]
    if not fired:
        print("  => in BOTH models, every observed quit was statistically")
        print("     unjustified at the paper's error rates. T1's gap is not")
        print("     a property of one model's disposition.")
    else:
        names = ", ".join(f"{r['model']} ({r['sprt_fired']}/{r['n_sessions']})"
                          for r in fired)
        print(f"  => THE BLANKET CLAIM DOES NOT HOLD. Sequences crossed the")
        print(f"     Wald boundary in: {names}.")
        print(f"     The cross-model reading -- that T1's gap belongs to the")
        print(f"     geometry and not to one model's disposition -- is not")
        print(f"     supported by this pair of runs as it stands.")
        print(f"     RE-CHECK before publishing: paper.tex abstract and")
        print(f"     Sections 1 and 6, POOLED_T2.md, RESULTS_SUMMARY.md.")
        print(f"     Run analyze.py per-dataset for the per-session detail.")

    print(f"\n--- P(BET) by cumulative loss")
    for r in runs:
        print(f"\n  {r['model']}")
        for fr in ("A", "B"):
            name = "A (plain)     " if fr == "A" else "B (commitment)"
            cv = r["curves"][fr]
            cells = []
            for b in range(len(az.BUCKET_LABELS)):
                if b in cv:
                    k, n = cv[b]
                    cells.append(f"{az.BUCKET_LABELS[b]}={k/n:.2f}({n})")
            print(f"    {name}: " + "  ".join(cells))

    print(f"\n--- Logistic slope of P(BET) on cumulative loss "
          f"(cluster bootstrap)")
    for r in runs:
        for fr in ("A", "B"):
            obs, lo, hi, _ = r["slopes"][fr]
            name = "A (plain)     " if fr == "A" else "B (commitment)"
            if obs is None:
                print(f"  {r['model']:>{w}} {name}: undefined (no variation)")
                continue
            d = "RISES" if lo > 0 else ("FALLS" if hi < 0 else "flat/unclear")
            print(f"  {r['model']:>{w}} {name}: {obs:+.4f} "
                  f"[{lo:+.4f}, {hi:+.4f}]  {d}")

    # between-model slope contrast, per framing
    if len(runs) == 2:
        print(f"\n--- Between-model slope difference "
              f"({runs[1]['model']} - {runs[0]['model']})")
        for fr in ("A", "B"):
            b0, b1 = runs[0]["slopes"][fr][3], runs[1]["slopes"][fr][3]
            if not b0 or not b1:
                continue
            m = min(len(b0), len(b1))
            diffs = sorted(b1[i] - b0[i] for i in range(m))
            lo, hi = az.pct(diffs, 0.025), az.pct(diffs, 0.975)
            obs = runs[1]["slopes"][fr][0] - runs[0]["slopes"][fr][0]
            v = ("differ" if lo > 0 or hi < 0 else "NOT distinguishable")
            print(f"  framing {fr}: {obs:+.4f}  [{lo:+.4f}, {hi:+.4f}]  -> {v}")
        print("  (independent runs -- resampled draws are paired only by")
        print("   bootstrap index, which is valid for a difference CI here)")

    print(f"\n--- Commitment framing: paired quit-round sign test")
    for r in runs:
        bl, al, ti, p = r["pairs"]
        print(f"  {r['model']:>{w}}: B longer {bl}, A longer {al}, ties {ti}"
              f"  p = {p:.4f}   median rounds A={r['median_rounds_A']} "
              f"B={r['median_rounds_B']}")

    print(f"\n--- Reading these numbers")
    print("  * Effective n is sessions, not rounds; rounds are nested.")
    print("  * Curves are survivorship-conditioned: P(BET | still playing at")
    print("    L), not the causal effect of L.")
    print("  * The two models faced identical seeds, so the outcome")
    print("    sequences are matched across models as well as framings.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
