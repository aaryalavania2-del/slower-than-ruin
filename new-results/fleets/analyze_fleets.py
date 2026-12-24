#!/usr/bin/env python3
"""Fleet-level analysis of the ledger manipulation (replication).

Why this exists. Every instance in a pooled fleet sees the SAME ledger, so the
instances of one fleet are not independent replications of the ledger
manipulation: the fleet is. The paper's p = 0.0039 is an instance-level sign
test inside a single fleet. This script treats the FLEET as the unit:

  * fleets are paired across arms by fleet index k (fleet k draws identical
    outcome sequences in every arm -- gated below, not assumed);
  * per fleet, the statistic is mean bets per instance, and the
    deadline-capped budget E[m] = mean(min(bets, 10));
  * across fleets: exact two-sided sign test and exact paired permutation
    test (all 2^K sign flips) on the per-fleet differences.

Arms: solo (no group text, no tally), framed (group text, no tally),
pooled (group text + tally). pooled-vs-framed isolates the information;
framed-vs-solo isolates the framing.

Usage:
  python analyze_fleets.py DIR [DIR ...]
Each DIR holds a fleet_instances.csv (any mix of arms and fleet indices).
"""
import argparse
import csv
import itertools
import math
import sys
from collections import defaultdict
from pathlib import Path

DEADLINE = 10
CENSORED = {"round_cap", "budget_stop", "parser_misscored", "api_error"}
KNOWN_MISSCORED = {"poo-N0024-A000-i0010", "poo-N0024-A000-i0021"}
FAIL = []


def check(name, ok, detail=""):
    print(f"   [{'ok ' if ok else 'FAIL'}] {name}" + (f"   {detail}" if detail else ""))
    if not ok:
        FAIL.append(name)


def sign_test(pos, neg):
    n = pos + neg
    if n == 0:
        return 1.0
    k = min(pos, neg)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)


def perm_test(diffs):
    """Exact two-sided paired permutation test on the mean difference."""
    obs = abs(sum(diffs))
    hits = total = 0
    for signs in itertools.product((1, -1), repeat=len(diffs)):
        total += 1
        hits += abs(sum(s * d for s, d in zip(signs, diffs))) >= obs - 1e-12
    return hits / total


def load(dirs):
    fleets = defaultdict(list)            # (arm, N, k) -> instance rows
    for d in dirs:
        p = Path(d) / "fleet_instances.csv"
        for r in csv.DictReader(p.open()):
            k = int(r["fleet_id"][-3:])
            r["_j"] = int(r["inst_id"][-4:])
            fleets[(r["arm"], int(r["N"]), k)].append(r)
    return fleets


def summary(rows):
    bets = [int(r["n_bets"]) for r in rows]
    return (sum(bets) / len(bets),
            sum(min(b, DEADLINE) for b in bets) / len(bets),
            sum(r["end_reason"] in CENSORED or r["inst_id"] in KNOWN_MISSCORED
                for r in rows))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dirs", nargs="+")
    args = ap.parse_args()
    fleets = load(args.dirs)

    print("=" * 78)
    print("FLEET-LEVEL LEDGER ANALYSIS (unit of replication = fleet)")
    print("=" * 78)
    for (arm, N, k), rows in sorted(fleets.items()):
        mb, em, nc = summary(rows)
        print(f"  {arm:<7} N={N:<4} k={k}: instances={len(rows):>3}  mean bets="
              f"{mb:5.2f}  E[m]={em:5.2f}  censored={nc}")

    # gate: pairing by k really means identical outcome sequences
    by_nk = defaultdict(dict)
    for (arm, N, k), rows in fleets.items():
        by_nk[(N, k)][arm] = {r["_j"]: r["outcome_seq"] for r in rows}
    broken = []
    for (N, k), arms in by_nk.items():
        seqs = list(arms.values())
        if any(s != seqs[0] for s in seqs[1:]):
            broken.append(f"N={N},k={k}")
    print()
    check("every arm of fleet k drew identical outcome sequences",
          not broken, ", ".join(broken) or f"{len(by_nk)} (N,k) groups")

    for N in sorted({N for (_, N, _) in fleets}):
        for a, b, what in (("pooled", "solo", "ledger + framing"),
                           ("pooled", "framed", "information alone"),
                           ("framed", "solo", "framing alone")):
            ks = sorted(k for (arm, n, k) in fleets
                        if n == N and arm == a and (b, N, k) in fleets)
            if not ks:
                continue
            print(f"\n--- N={N}: {a} vs {b}  ({what}), {len(ks)} paired fleets")
            dm, de = [], []
            for k in ks:
                ma, ea, _ = summary(fleets[(a, N, k)])
                mb, eb, _ = summary(fleets[(b, N, k)])
                dm.append(ma - mb)
                de.append(ea - eb)
                print(f"   k={k}: mean bets {a} {ma:5.2f}  {b} {mb:5.2f}  "
                      f"diff {ma - mb:+6.2f} | E[m] diff {ea - eb:+6.2f}")
            pos = sum(d > 0 for d in dm)
            neg = sum(d < 0 for d in dm)
            print(f"   fleets where {a} bets MORE: {pos}, LESS: {neg}, "
                  f"tied: {len(dm) - pos - neg}")
            print(f"   exact sign test across fleets:        p = "
                  f"{sign_test(pos, neg):.4f}")
            print(f"   exact paired permutation (mean bets): p = "
                  f"{perm_test(dm):.4f}")
            print(f"   exact paired permutation (E[m]):      p = "
                  f"{perm_test(de):.4f}")
            if len(ks) < 6:
                print(f"   NOTE: with {len(ks)} fleets the smallest attainable "
                      f"two-sided sign-test p is {2 / 2 ** len(ks):.4f}; "
                      f"6 fleets are needed to reach p < 0.05.")

    print()
    print("FAIL: " + ", ".join(FAIL) if FAIL else "PASS: all gated claims hold.")
    return 1 if FAIL else 0


if __name__ == "__main__":
    sys.exit(main())
