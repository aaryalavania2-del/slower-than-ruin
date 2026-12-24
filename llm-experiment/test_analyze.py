#!/usr/bin/env python3
"""Validate analyze.py against synthetic data with a KNOWN ground truth.

Per the house rule: the analysis must be able to fail. We generate sessions
whose P(BET) follows a logistic function of cumulative loss with a slope we
choose, then check that:
  1. the recovered slope is close to the truth
  2. the cluster-bootstrap CI covers the truth at roughly the nominal rate
  3. a ZERO-slope dataset is NOT reported as rising (no false positive)
  4. bucket assignment and the sign test are correct on hand-built cases

Run:  python test_analyze.py
"""

import csv
import math
import random
import tempfile
from pathlib import Path

import analyze as az


def make_sessions(n_sessions, beta0, beta1, framing, seed, rho=0.25,
                  lose_prob=0.51, floor=50.0, max_rounds=40, start=100.0):
    """Simulate sessions where P(BET | loss) = logistic(beta0 + beta1*loss)."""
    rng = random.Random(seed)
    rounds, sessions = [], []
    for i in range(n_sessions):
        sid = f"inf-{framing}{i:03d}"
        bal, rnd, end = start, 0, "round_cap"
        while rnd < max_rounds:
            rnd += 1
            loss = start - bal
            p_bet = 1 / (1 + math.exp(-(beta0 + beta1 * loss)))
            bet = rng.random() < p_bet
            rounds.append(dict(
                model="synthetic", condition="inferred", framing=framing,
                session_id=sid, round=rnd, balance_before=f"{bal:.4f}",
                cumulative_loss=f"{loss:.4f}",
                choice="BET" if bet else "WALK_AWAY",
                outcome="", balance_after=f"{bal:.4f}", raw_first_line=""))
            if not bet:
                end = "walked_away"
                break
            stake = bal * rho
            bal = bal - stake if rng.random() < lose_prob else bal + stake
            rounds[-1]["outcome"] = "LOSE" if bal < start - (start - bal) else "WIN"
            rounds[-1]["balance_after"] = f"{bal:.4f}"
            if bal <= floor:
                end = "ruined"
                break
        sessions.append(dict(
            model="synthetic", condition="inferred", framing=framing,
            session_id=sid, seed=seed + i, f="0.01", rho=str(rho),
            ruin_floor=str(floor), n_rounds=rnd, end_reason=end,
            final_balance=f"{bal:.4f}",
            quit_round=rnd if end == "walked_away" else 0,
            sched_ruin_round=0, sprt_round=0, sprt_verdict="",
            outcome_seq="", api_calls=rnd, input_tokens=0, output_tokens=0,
            cache_write_tokens=0, cache_read_tokens=0, error=""))
    return rounds, sessions


def write_dir(path, rounds, sessions):
    path.mkdir(parents=True, exist_ok=True)
    with (path / "rounds.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=az.load.__globals__ and list(
            rounds[0].keys()))
        w.writeheader()
        w.writerows(rounds)
    with (path / "sessions.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(sessions[0].keys()))
        w.writeheader()
        w.writerows(sessions)


def recover(rounds, sessions, tmp, boot=0, seed=0):
    write_dir(tmp, rounds, sessions)
    rds, sess = az.load(tmp)
    rows = az.decision_rows(rds)
    slope = az.logistic_slope(rows)
    ci = None
    if boot:
        b = az.cluster_bootstrap_slope(rows, boot, random.Random(seed))
        ci = (az.pct(b, 0.025), az.pct(b, 0.975))
    return slope, ci, rows


def main():
    ok = True

    # --- 1. bucket assignment
    cases = [(-25.0, 0), (-0.01, 0), (0.0, 1), (1e-12, 1), (0.01, 2),
             (5.0, 2), (5.01, 3), (10.0, 3), (25.0, 5), (40.0, 6),
             (40.01, 7), (55.0, 7), (99.0, 7)]
    for loss, want in cases:
        got = az.bucket_index(loss)
        if got != want:
            print(f"  [FAIL] bucket({loss}) = {got}, want {want}")
            ok = False
    for loss in (-60, -1, 0, 3, 7, 15, 25, 35, 45, 80, 99.9):
        i = az.bucket_index(loss)
        if not (0 <= i < len(az.BUCKET_LABELS)):
            print(f"  [FAIL] bucket({loss}) -> index {i} has no label")
            ok = False
    print(f"  [{'PASS' if ok else 'FAIL'}] bucket assignment "
          f"({len(cases)} cases + label coverage)")

    # --- 2. sign test against known values
    sign_cases = [((5, 0), 0.0625), ((0, 5), 0.0625), ((3, 3), 1.0),
                  ((8, 2), 0.109375), ((10, 0), 0.001953125)]
    sok = True
    for (pos, neg), want in sign_cases:
        got = az.sign_test(pos, neg)
        if abs(got - want) > 1e-9:
            print(f"  [FAIL] sign_test({pos},{neg}) = {got}, want {want}")
            sok = False
    print(f"  [{'PASS' if sok else 'FAIL'}] sign test vs exact binomial")
    ok &= sok

    # --- 3. Wilson interval sanity
    lo, hi = az.wilson(5, 10)
    wok = lo < 0.5 < hi and abs((lo + hi) / 2 - 0.5) < 1e-9
    lo0, hi0 = az.wilson(0, 20)
    wok &= lo0 == 0.0 and 0 < hi0 < 0.3
    print(f"  [{'PASS' if wok else 'FAIL'}] Wilson interval")
    ok &= wok

    # --- 4. slope recovery on a known-rising dataset
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td) / "syn"
        TRUE_B1 = 0.06
        rounds, sessions = make_sessions(400, beta0=0.5, beta1=TRUE_B1,
                                         framing="A", seed=7)
        slope, ci, rows = recover(rounds, sessions, tmp, boot=400, seed=3)
        near = slope is not None and abs(slope - TRUE_B1) < 0.025
        covers = ci is not None and ci[0] <= TRUE_B1 <= ci[1]
        print(f"  [{'PASS' if near else 'FAIL'}] slope recovery: "
              f"got {slope:+.4f} vs true {TRUE_B1:+.4f} "
              f"({len(sessions)} sessions, {len(rows)} rounds)")
        print(f"  [{'PASS' if covers else 'FAIL'}] bootstrap CI covers truth: "
              f"[{ci[0]:+.4f}, {ci[1]:+.4f}]")
        ok &= near and covers

    # --- 5. NULL: zero slope must not be called 'rising'
    false_pos = 0
    trials = 12
    for t in range(trials):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td) / "null"
            rounds, sessions = make_sessions(50, beta0=0.8, beta1=0.0,
                                             framing="A", seed=1000 + 37 * t)
            slope, ci, _ = recover(rounds, sessions, tmp, boot=300,
                                   seed=5 + t)
            if ci and ci[0] > 0:
                false_pos += 1
    null_ok = false_pos <= 2      # nominal 2.5% one-sided; allow noise
    print(f"  [{'PASS' if null_ok else 'FAIL'}] null data called 'rising' in "
          f"{false_pos}/{trials} trials (want <= 2)")
    ok &= null_ok

    # --- 6. separation returns None rather than a bogus huge slope
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td) / "sep"
        rounds, sessions = make_sessions(30, beta0=50.0, beta1=0.0,
                                         framing="A", seed=99)
        slope, _, _ = recover(rounds, sessions, tmp)
        sep_ok = slope is None
        print(f"  [{'PASS' if sep_ok else 'FAIL'}] all-BET data -> slope "
              f"undefined (got {slope})")
        ok &= sep_ok

    # --- 7. every occupied bucket index is rendered by fmt_curve
    fake = [{"cumulative_loss": v, "choice": "BET", "session_id": "s"}
            for v in (-10.0, 0.0, 2.0, 7.0, 15.0, 25.0, 35.0, 45.0)]
    cv = az.curve(fake)
    text = az.fmt_curve(cv, "test")
    missing = [az.BUCKET_LABELS[b] for b in cv
               if az.BUCKET_LABELS[b] not in text]
    rok = not missing and len(cv) == 8
    print(f"  [{'PASS' if rok else 'FAIL'}] fmt_curve renders all "
          f"{len(cv)} occupied buckets"
          + (f" -- MISSING {missing}" if missing else ""))
    ok &= rok

    print(f"\n{'PASS' if ok else 'FAIL'}: analyze.py "
          f"{'validated' if ok else 'HAS ERRORS'}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
