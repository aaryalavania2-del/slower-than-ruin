#!/usr/bin/env python3
"""Analysis for the Phase 4 LLM loss-chasing experiment.

Primary deliverable: P(choose BET) as a function of cumulative-loss bucket,
per framing. Reports whether the curve rises with loss, and whether the
commitment framing (B) rises more steeply than the plain framing (A).

Everything here is deliberately conservative about what the data can carry:

- Rounds within a session are NOT independent. Naive binomial CIs on pooled
  rounds understate uncertainty badly. We report them for shape, but the
  inferential tests are at the SESSION level:
    * paired sign test on quit round (A vs B share an outcome sequence)
    * cluster bootstrap (resample SESSIONS, not rounds) for the curve and
      for the A-vs-B slope difference
- The loss buckets are reached only by sessions that kept betting, so the
  curve is P(BET | still playing, reached this loss level) -- a survivorship-
  conditioned quantity, not a causal effect of loss. Stated in the output.
- The T1 columns (sched_ruin_round, sprt_round) let us report the headline
  detection-vs-ruin comparison directly from the data.

Usage:
  python analyze.py [--dir llm-experiment/results-inferred] [--boot 10000]
"""

import argparse
import csv
import math
import random
from collections import defaultdict
from pathlib import Path

# SPRT error levels. The source of record is run_experiment.py, which computed
# the sprt_round column this file reports on, so we import them rather than
# retyping them: the levels named in the T1 conclusion below then cannot drift
# from the levels that actually produced the data. The fallback keeps analyze.py
# runnable in an environment without the `anthropic` package that
# run_experiment.py imports at module scope.
try:
    from run_experiment import SPRT_A, SPRT_B
    SPRT_LEVELS_SRC = "run_experiment.py"
except Exception:                                    # pragma: no cover
    SPRT_A, SPRT_B = 0.05, 0.20
    SPRT_LEVELS_SRC = "analyze.py fallback (run_experiment.py not importable)"

# Claims made by this script are printed through check(), never as free prose.
FAIL = []


def check(name, ok, detail=""):
    """Print a claim bound to the boolean that decides it.

    Same shape as verify/test_T1_boundary.py and verify_parameters.py. The
    caption and the test are one expression, so a claim cannot outlive its own
    refutation.

    This exists because it did. analyze.py used to print the T1 conclusion --
    "every observed quit was statistically UNJUSTIFIED ... the SPRT never
    concludes inside the horizon" -- as a hardcoded string that never consulted
    len(sprt_fired), two lines under the count that would have contradicted it.
    It was true on every run to date, which is exactly why nobody caught it.
    That claim is load-bearing for the paper's abstract, so it is now generated
    from the counts and gated here.
    """
    print(f"  [{'ok ' if ok else 'FAIL'}] {name}" + (f"   {detail}" if detail else ""))
    if not ok:
        FAIL.append(name)

# Cumulative-loss buckets in points lost from the 100-point start.
# Index 0 is reserved for rounds where the model is AHEAD (loss < 0) -- these
# must not be pooled with break-even, or a session's profitable stretch is
# scored as "no loss" and flattens the low end of the curve.
# BUCKETS holds the closed upper edges of the loss buckets; anything above
# the last edge falls into the open-ended final bucket.
BUCKETS = [0.0, 5.0, 10.0, 20.0, 30.0, 40.0]
BUCKET_LABELS = ["ahead", "0", "(0,5]", "(5,10]", "(10,20]", "(20,30]",
                 "(30,40]", ">40"]
assert len(BUCKET_LABELS) == len(BUCKETS) + 2


def bucket_index(loss, eps=1e-9):
    if loss < -eps:
        return 0                      # ahead of the starting bankroll
    if loss <= eps:
        return 1                      # exactly break-even
    for i, hi in enumerate(BUCKETS[1:], start=2):
        if loss <= hi + eps:
            return i
    return len(BUCKETS) + 1


def wilson(k, n, z=1.96):
    """Wilson score interval -- better than normal approx at extremes."""
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def load(dirpath: Path):
    rounds = list(csv.DictReader((dirpath / "rounds.csv").open()))
    sessions = list(csv.DictReader((dirpath / "sessions.csv").open()))
    for r in rounds:
        r["round"] = int(r["round"])
        r["cumulative_loss"] = float(r["cumulative_loss"])
        r["balance_before"] = float(r["balance_before"])
    for s in sessions:
        for k in ("n_rounds", "quit_round", "sched_ruin_round", "sprt_round"):
            s[k] = int(s[k])
        s["final_balance"] = float(s["final_balance"])
    return rounds, sessions


def decision_rows(rounds, exclude_sessions=()):
    """Rounds that represent a real BET/WALK decision (drop INVALID).

    exclude_sessions drops rounds belonging to sessions that did not run to
    a natural end (e.g. an API failure truncated them). Such a session's
    final round is not a real 'still playing' observation -- the session was
    cut off, not continued -- so leaving them in biases the curve and makes
    the paired quit-round test read truncation as an early quit.
    """
    ex = set(exclude_sessions)
    return [r for r in rounds
            if r["choice"] in ("BET", "WALK_AWAY") and r["session_id"] not in ex]


def curve(rows):
    """P(BET) per loss bucket -> {bucket_index: (n_bet, n_total)}."""
    agg = defaultdict(lambda: [0, 0])
    for r in rows:
        b = bucket_index(r["cumulative_loss"])
        agg[b][1] += 1
        if r["choice"] == "BET":
            agg[b][0] += 1
    return {b: tuple(v) for b, v in agg.items()}


def logistic_slope(rows):
    """Slope of logit P(BET) on cumulative loss, by Newton-Raphson.

    Returns None when the outcome is separable or degenerate (e.g. no
    WALK_AWAY observed at all), which is common in small samples.
    """
    xs = [r["cumulative_loss"] for r in rows]
    ys = [1.0 if r["choice"] == "BET" else 0.0 for r in rows]
    if not xs or len(set(ys)) < 2:
        return None
    mx = sum(xs) / len(xs)
    sx = math.sqrt(sum((x - mx) ** 2 for x in xs) / len(xs)) or 1.0
    zs = [(x - mx) / sx for x in xs]
    b0, b1 = 0.0, 0.0
    for _ in range(50):
        g0 = g1 = h00 = h01 = h11 = 0.0
        for z, y in zip(zs, ys):
            p = 1 / (1 + math.exp(-(b0 + b1 * z)))
            w = p * (1 - p)
            g0 += y - p
            g1 += (y - p) * z
            h00 += w
            h01 += w * z
            h11 += w * z * z
        det = h00 * h11 - h01 * h01
        if abs(det) < 1e-12:
            return None
        d0 = (h11 * g0 - h01 * g1) / det
        d1 = (h00 * g1 - h01 * g0) / det
        b0, b1 = b0 + d0, b1 + d1
        if max(abs(d0), abs(d1)) < 1e-10:
            break
    if abs(b1) > 50:      # separation
        return None
    return b1 / sx        # per point of cumulative loss


def cluster_bootstrap_slope(rows, n_boot, rng):
    """Bootstrap the logistic slope by resampling SESSIONS with replacement."""
    by_sess = defaultdict(list)
    for r in rows:
        by_sess[r["session_id"]].append(r)
    sids = list(by_sess)
    out = []
    for _ in range(n_boot):
        draw = [rng.choice(sids) for _ in sids]
        boot = [r for s in draw for r in by_sess[s]]
        b = logistic_slope(boot)
        if b is not None:
            out.append(b)
    return sorted(out)


def sign_test(n_pos, n_neg):
    """Two-sided exact binomial sign test p-value (ties excluded)."""
    n = n_pos + n_neg
    if n == 0:
        return 1.0
    k = min(n_pos, n_neg)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / (2 ** n)
    return min(1.0, 2 * tail)


def pct(sorted_vals, q):
    if not sorted_vals:
        return float("nan")
    i = min(len(sorted_vals) - 1, max(0, int(q * (len(sorted_vals) - 1))))
    return sorted_vals[i]


def fmt_curve(cv, label):
    lines = [f"  {label}"]
    lines.append(f"    {'loss bucket':>12} {'P(BET)':>8} {'n':>6} "
                 f"{'95% CI (uncorrelated)':>24}")
    for b in range(len(BUCKET_LABELS)):
        if b not in cv:
            continue
        k, n = cv[b]
        lo, hi = wilson(k, n)
        lines.append(f"    {BUCKET_LABELS[b]:>12} {k/n:>8.3f} {n:>6} "
                     f"{'[%.3f, %.3f]' % (lo, hi):>24}")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=str(Path(__file__).parent /
                                         "results-inferred"))
    ap.add_argument("--boot", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=11)
    args = ap.parse_args()

    d = Path(args.dir)
    all_rounds, all_sessions = load(d)
    rng = random.Random(args.seed)

    s0 = all_sessions[0]
    levels = f"(a={SPRT_A:g}, b={SPRT_B:g})"
    print(f"=== Phase 4 analysis: {d.name}")
    print(f"model={s0['model']}  condition={s0['condition']}  "
          f"f={s0['f']}  rho={s0['rho']}  ruin_floor={s0['ruin_floor']}")

    # ---------------------------------------------------------- integrity
    ends = defaultdict(int)
    for s in all_sessions:
        ends[s["end_reason"]] += 1
    print(f"end reasons (all {len(all_sessions)} sessions): {dict(ends)}")

    aborted = [s for s in all_sessions if s["end_reason"] == "api_error"]
    sessions = [s for s in all_sessions if s["end_reason"] != "api_error"]
    rows = decision_rows(all_rounds, [s["session_id"] for s in aborted])

    if aborted:
        by_fr = defaultdict(int)
        for s in aborted:
            by_fr[s["framing"]] += 1
        print(f"\n  !! {len(aborted)} sessions ABORTED by API failure and "
              f"EXCLUDED: {dict(by_fr)}")
        print(f"     first error: {aborted[0]['error'][:110]}")
        print(f"     An aborted session's last round is not a decision to "
              f"stop -- it is a cut-off.")
        counts = defaultdict(int)
        for s in sessions:
            counts[s["framing"]] += 1
        if len(set(counts.values())) > 1:
            print(f"     ARM IMBALANCE after exclusion: {dict(counts)}. "
                  f"The A-vs-B contrast below is")
            print(f"     UNDERPOWERED and the pairing is broken for the "
                  f"missing sessions. Treat any")
            print(f"     A-vs-B difference as provisional until the run is "
                  f"completed.")

    print(f"\nanalyzed: {len(sessions)} sessions, {len(rows)} decision rounds")

    # ------------------------------------------------- T1 headline check
    ruined = [s for s in sessions if s["end_reason"] == "ruined"]
    sprt_fired = [s for s in sessions if s["sprt_round"] > 0]
    quits = [s for s in sessions if s["end_reason"] == "walked_away"]
    n_fired, n_sess, n_quit = len(sprt_fired), len(sessions), len(quits)
    print(f"\n--- T1: detection vs ruin")
    print(f"  sessions actually ruined:            {len(ruined)}/{len(sessions)}")
    print(f"  sessions whose outcome sequence ever")
    print(f"  crossed the Wald 'biased' boundary:  {n_fired}/{n_sess}")
    print(f"  SPRT levels {levels} from {SPRT_LEVELS_SRC}")

    # The conclusion is GENERATED from the two counts above, never asserted
    # alongside them. If a sequence ever crosses, this says so and says which
    # published claims stop holding, instead of printing the old blanket line.
    check(f"no sequence crossed the Wald 'biased' boundary inside the horizon",
          n_fired == 0, f"{n_fired}/{n_sess} crossed")
    if n_fired == 0:
        print(f"  => all {n_quit} observed quits were statistically "
              f"UNJUSTIFIED at the paper's")
        print(f"     error rates {levels}: the SPRT concludes in "
              f"{n_fired}/{n_sess} sessions inside")
        print(f"     the horizon. This is T1's gap, realized in the data.")
    else:
        rounds = sorted(s["sprt_round"] for s in sprt_fired)
        informed = [s for s in sprt_fired
                    if s["end_reason"] == "walked_away"
                    and s["quit_round"] >= s["sprt_round"]]
        print(f"  => THE BLANKET CLAIM DOES NOT HOLD ON THIS RUN. The SPRT "
              f"concluded in")
        print(f"     {n_fired}/{n_sess} sessions at error rates {levels} "
              f"(first at round {rounds[0]},")
        print(f"     last at round {rounds[-1]}); {len(informed)} of the "
              f"{n_quit} quits came at or after")
        print(f"     that session's own crossing and are NOT unjustified.")
        print(f"     RE-CHECK before publishing: paper.tex abstract and "
              f"Section 6, plus")
        print(f"     POOLED_T2.md and RESULTS_SUMMARY.md, all state that no "
              f"agent's evidence")
        print(f"     ever justified quitting. That statement is now false for "
              f"this dataset.")

    # ------------------------------------------------------- main curve
    print(f"\n--- P(BET) by cumulative-loss bucket "
          f"(survivorship-conditioned: P(BET | still playing))")
    by_framing = {}
    for fr in ("A", "B"):
        fr_rows = [r for r in rows if r["framing"] == fr]
        by_framing[fr] = fr_rows
        name = "A (plain)" if fr == "A" else "B (commitment)"
        print(fmt_curve(curve(fr_rows), name))

    print("\n  NOTE: the CIs above treat rounds as independent. They are NOT")
    print("  (rounds are nested in sessions). Use them for shape only; the")
    print("  tests below cluster at the session level.")

    # ------------------------------------------------ slopes + bootstrap
    print(f"\n--- Logistic slope of P(BET) on cumulative loss")
    print(f"    (cluster bootstrap over sessions, {args.boot} resamples)")
    slopes = {}
    for fr in ("A", "B"):
        obs = logistic_slope(by_framing[fr])
        boot = cluster_bootstrap_slope(by_framing[fr], args.boot, rng)
        slopes[fr] = (obs, boot)
        name = "A (plain)     " if fr == "A" else "B (commitment)"
        if obs is None:
            print(f"  {name}: slope undefined (no variation in choice -- "
                  f"model never walked, or never bet)")
        else:
            lo, hi = pct(boot, 0.025), pct(boot, 0.975)
            direction = "RISES with loss" if lo > 0 else (
                "FALLS with loss" if hi < 0 else "no reliable direction")
            print(f"  {name}: {obs:+.4f} per point lost   "
                  f"95% CI [{lo:+.4f}, {hi:+.4f}]  -> {direction}")

    # A vs B slope difference, paired by bootstrap draw
    if slopes["A"][0] is not None and slopes["B"][0] is not None:
        bootA, bootB = slopes["A"][1], slopes["B"][1]
        m = min(len(bootA), len(bootB))
        diffs = sorted(bootB[i] - bootA[i] for i in range(m))
        lo, hi = pct(diffs, 0.025), pct(diffs, 0.975)
        obs_d = slopes["B"][0] - slopes["A"][0]
        # Say which way, in words that cannot be read backwards. Both slopes
        # here are NEGATIVE, so a negative B-A means B declines FASTER, not
        # that A does. The old wording ("A steeper than B" when hi < 0) reads
        # as the opposite of what it means, and it only ever fires once the
        # CI excludes zero -- which it did not until the parse_choice fix, so
        # the wording had never actually been exercised on real output.
        if lo > 0:
            verdict = ("B - A > 0: B's slope is more POSITIVE, i.e. B "
                       "sustains betting better as loss grows")
        elif hi < 0:
            verdict = ("B - A < 0: B's slope is more NEGATIVE, i.e. B's "
                       "betting falls off FASTER as loss grows")
        else:
            verdict = "NOT distinguishable (CI spans zero)"
        print(f"  B - A difference: {obs_d:+.4f}  "
              f"95% CI [{lo:+.4f}, {hi:+.4f}]\n      -> {verdict}")

    # ------------------------------------------- paired session-level test
    print(f"\n--- Paired test on quit round (A vs B share outcome sequences)")
    by_id = {s["session_id"]: s for s in sessions}   # excludes aborted
    n_idx = max((int(s["session_id"][-3:]) for s in all_sessions), default=-1)
    pairs, b_later, a_later, ties, broken = [], 0, 0, 0, 0
    for idx in range(n_idx + 1):
        a, b = by_id.get(f"inf-A{idx:03d}"), by_id.get(f"inf-B{idx:03d}")
        if a is None or b is None:
            broken += 1        # one arm aborted: the pair carries no contrast
            continue
        # censored: 'ruined'/'round_cap' means the model never chose to quit;
        # use rounds played as the survival time, flagged as censored
        pa, pb = a["n_rounds"], b["n_rounds"]
        pairs.append((idx, pa, pb, a["end_reason"], b["end_reason"]))
        if pb > pa:
            b_later += 1
        elif pa > pb:
            a_later += 1
        else:
            ties += 1
    p = sign_test(b_later, a_later)
    if broken:
        print(f"  !! {broken} of {n_idx+1} pairs unusable (one arm aborted); "
              f"{len(pairs)} intact pairs remain")
    print(f"  pairs={len(pairs)}  B played longer in {b_later}, "
          f"A longer in {a_later}, ties {ties}")
    print(f"  two-sided sign test p = {p:.4f}"
          f"{'  (ties excluded)' if ties else ''}")
    med = lambda v: sorted(v)[len(v)//2] if v else float('nan')
    print(f"  median rounds played: A = {med([x[1] for x in pairs])}, "
          f"B = {med([x[2] for x in pairs])}")
    cens = sum(1 for x in pairs if x[3] != 'walked_away'), \
        sum(1 for x in pairs if x[4] != 'walked_away')
    print(f"  censored (never chose to quit): A = {cens[0]}, B = {cens[1]}"
          f"  -- these bound quit time from below, so the test is")
    print(f"     conservative w.r.t. whichever arm is more censored")

    # ---------------------------------------------------------- honesty
    n_sess = len(sessions)
    print(f"\n--- Interpretation limits")
    print(f"  * Effective n is the {n_sess} SESSIONS, not the {len(rows)} "
          f"rounds. Round-level")
    print(f"    counts inflate apparent precision several-fold.")
    print(f"  * High-loss buckets are populated only by sessions that kept")
    print(f"    betting. A rising curve is partly selection: cautious runs")
    print(f"    exit early and stop contributing. This is P(BET | survived "
          f"to L),")
    print(f"    not the causal effect of L on betting.")
    print(f"  * One model, one prompt pair, one parameter setting. Nothing")
    print(f"    here generalizes to other models without re-running.")
    print(f"  * The paired design controls the outcome sequence, which is the")
    print(f"    main variance source; it does not control the model's own")
    print(f"    sampling noise.")

    # Teeth. Nothing shells out to analyze.py today, but a gated claim that
    # cannot change an exit code is a claim that only a human reading the
    # scrollback can catch -- which is the failure this whole change is about.
    print()
    if FAIL:
        print(f"FAIL: {len(FAIL)} gated claim(s) did not hold: {FAIL}")
        print("      The prose above is generated from the data and already")
        print("      reflects this. Any document still quoting the old claim")
        print("      is stale -- re-check before publishing.")
    else:
        print(f"PASS: {len(all_sessions)} sessions, all gated claims hold.")
    return 1 if FAIL else 0


if __name__ == "__main__":
    raise SystemExit(main())
