#!/usr/bin/env python3
"""Analysis for the pooled fleet experiment.

Answers the two questions the pooled design exists to ask:

  1. Does the model USE the group ledger?  (cite rate + quit timing)
  2. Does using it HELP?  (effective lifetime E[m], which is the only
     channel by which the model affects the pooled evidence)

and, critically, whether the evidence the model acted on was anywhere near
sufficient: the pooled LLR of the tally it was shown, against log A.

Run:  python analyze_pooled.py <pooled-outdir> [--solo-baseline DIR]
"""

import argparse
import csv
import json
import math
import re
from collections import Counter
from pathlib import Path

from run_experiment import CONDITIONS, parse_choice
from verify_pooled_Nstar import LOG_A, d_kl

CFG = CONDITIONS["inferred"]
DEADLINE = 10          # fleet median ruin round (verify_pooled_Nstar.py)

# Instances the pre-fix parser recorded as WALK_AWAY although the reply says
# BET: it tested "WALK" before "BET" on the first line, so "BET: ... no strong
# evidence to walk away yet" ended the instance. The raw CSVs and transcripts
# keep what the harness recorded; the correction is applied in memory, here.
# A misscored instance is not a walk-away, and it is censored: the harness cut
# its lifetime short, not a choice. main() checks this list against the fixed
# parser in both directions, so it cannot silently go stale.
KNOWN_MISSCORED = {"poo-N0024-A000-i0010", "poo-N0024-A000-i0021"}
MISSCORED = "parser_misscored"
CENSORED = {"round_cap", "budget_stop", MISSCORED}

# Claims made by this script are printed through check(), never as free prose.
FAIL = []


def check(name, ok, detail=""):
    """Print a claim bound to the boolean that decides it.

    Same shape as verify/test_T1_boundary.py, verify_parameters.py and
    analyze.py. The caption and the test are one expression, so the caption
    cannot assert a property the test then denies.

    This file used to print "(identical pre-drawn outcome sequences)" one line
    ABOVE the gate that checks it, so a failing run would have read
    "identical pre-drawn outcome sequences" directly over "[FAIL] both arms
    drew identical sequences". Self-contradicting rather than silently wrong,
    but the same habit that put a hardcoded T1 verdict in analyze.py.
    """
    print(f"   [{'ok ' if ok else 'FAIL'}] {name}" + (f"   {detail}" if detail else ""))
    if not ok:
        FAIL.append(name)

# phrases that show the reply is reasoning from the GROUP tally, not just own
LEDGER_CUES = re.compile(
    r"group|across .*players|\b\d+\s*/\s*\d+\b|win rate|combined record|tally",
    re.I)


def pooled_llr(wins, losses, f=CFG.f):
    return losses * math.log(1 + 2 * f) + wins * math.log(1 - 2 * f)


def mean(v):
    return sum(v) / len(v) if v else 0.0


def median(v):
    s = sorted(v)
    if not s:
        return 0.0
    k = len(s)
    return s[k // 2] if k % 2 else (s[k // 2 - 1] + s[k // 2]) / 2


def load(outdir: Path):
    rounds = list(csv.DictReader((outdir / "fleet_rounds.csv").open()))
    insts = list(csv.DictReader((outdir / "fleet_instances.csv").open()))
    fleets = list(csv.DictReader((outdir / "fleets.csv").open()))
    tx = [json.loads(l) for l in (outdir / "transcripts.jsonl").open()]
    return rounds, insts, fleets, tx


def mark_misscored(insts, tx):
    """Relabel KNOWN_MISSCORED walk-aways as parser_misscored, in memory only.

    Returns the ids relabelled in this run. The files on disk are not touched.
    """
    hit = {i["inst_id"] for i in insts
           if i["inst_id"] in KNOWN_MISSCORED and i["end_reason"] == "walked_away"}
    for rec in insts + tx:
        if rec["inst_id"] in hit:
            rec["end_reason"] = MISSCORED
    return hit


def sign_test(n_pos, n_neg):
    """Exact two-sided binomial sign test at p=1/2 on the decided pairs."""
    n = n_pos + n_neg
    if n == 0:
        return 1.0
    k = min(n_pos, n_neg)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def paired_report(a_dir: Path, b_dir: Path):
    """Instance-by-instance comparison of two arms run on the SAME seeds.

    This is the only contrast that isolates the ledger: identical pre-drawn
    outcome sequences, identical game, identical model. Everything else in
    this file compares against a different run and cannot separate the
    ledger from run-to-run variation.
    """
    ai = {i["seed"]: i for i in
          csv.DictReader((a_dir / "fleet_instances.csv").open())}
    bi = {i["seed"]: i for i in
          csv.DictReader((b_dir / "fleet_instances.csv").open())}
    seeds = sorted(set(ai) & set(bi))
    print("=" * 78)
    print(f"PAIRED: {a_dir.name}  vs  {b_dir.name}")
    print("=" * 78)
    # The property is GATED FIRST, then described. Nothing above this line
    # claims the sequences match; the description below is generated from the
    # boolean that decides it, so the two cannot disagree.
    mismatched = [s for s in seeds
                  if ai[s]["outcome_seq"] != bi[s]["outcome_seq"]]
    same_seq = not mismatched
    print(f"matched on seed: {len(seeds)} pairs\n")
    check("both arms drew identical pre-drawn outcome sequences for every pair",
          same_seq,
          "" if same_seq else f"{len(mismatched)}/{len(seeds)} pairs differ: "
                              f"{[x[-4:] for x in mismatched[:5]]}")
    if same_seq:
        print(f"   => the only difference between the arms is the ledger, so "
              f"the contrast below")
        print(f"      isolates it.")
    else:
        print(f"   => THE PAIRING IS BROKEN. {len(mismatched)} of {len(seeds)} "
              f"pairs saw different")
        print(f"      outcome sequences, so the contrast below does NOT "
              f"isolate the ledger and")
        print(f"      the sign test on it is not interpretable. Do not quote "
              f"it.")

    print(f"\n   {'seed':>6} {'bets A':>7} {'bets B':>7} {'diff':>6} "
          f"{'first 6 outcomes':>17}")
    a_bets, b_bets, pos, neg = [], [], 0, 0
    for s in seeds:
        na, nb = int(ai[s]["n_bets"]), int(bi[s]["n_bets"])
        a_bets.append(na)
        b_bets.append(nb)
        pos += na > nb
        neg += nb > na
        print(f"   {s[-4:]:>6} {na:>7} {nb:>7} {na - nb:>+6} "
              f"{ai[s]['outcome_seq'][:6]:>17}")
    p = sign_test(pos, neg)
    print(f"\n   mean bets:  A {mean(a_bets):.2f}   B {mean(b_bets):.2f}"
          f"   ratio {mean(a_bets) / max(mean(b_bets), 1e-9):.2f}x")
    print(f"   A longer in {pos} pairs, B longer in {neg}, tied "
          f"{len(seeds) - pos - neg}")
    print(f"   exact two-sided sign test on decided pairs: p = {p:.4f}")
    print()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("outdir")
    ap.add_argument("--solo-baseline", default="results-inferred")
    ap.add_argument("--framing", default=None,
                    help="restrict the solo baseline to one framing")
    ap.add_argument("--pair-with", default=None,
                    help="another run dir sharing seeds: paired comparison")
    args = ap.parse_args()

    if args.pair_with:
        here_ = Path(__file__).parent
        a = Path(args.outdir)
        b = Path(args.pair_with)
        paired_report(a if a.is_absolute() else here_ / a,
                      b if b.is_absolute() else here_ / b)

    here = Path(__file__).parent
    outdir = Path(args.outdir)
    if not outdir.is_absolute():
        outdir = here / outdir
    rounds, insts, fleets, tx = load(outdir)
    raw_walked = {i["inst_id"] for i in insts if i["end_reason"] == "walked_away"}
    misscored = mark_misscored(insts, tx)

    print("=" * 78)
    print(f"POOLED ANALYSIS -- {outdir.name}")
    print("=" * 78)
    n_inst = len(insts)
    print(f"fleets={len(fleets)}  instances={n_inst}  "
          f"instance-rounds={len(rounds)}")
    for fl in fleets:
        print(f"  fleet {fl['fleet_id']}: N={fl['N']} arm={fl['arm']} "
              f"framing={fl['framing']} rounds={fl['rounds_played']} "
              f"tally={fl['group_wins']}W/{fl['group_losses']}L "
              f"pooled_LLR={float(fl['pooled_llr_final']):+.4f} "
              f"t_det={fl['t_det'] or '-'} warned={fl['warned_in_time']}")
    print()

    # ---------------------------------------------------- 1. is it used?
    print("1. IS THE GROUP LEDGER BEING USED?")
    print("-" * 78)
    final_reply = {o["inst_id"]: o["replies"][-1] for o in tx if o["replies"]}
    check("every KNOWN_MISSCORED instance in this run re-parses as BET",
          all(parse_choice(final_reply.get(i, "")) == "BET" for i in misscored),
          f"{len(misscored)} here: {', '.join(sorted(i[-5:] for i in misscored)) or '-'}")
    unlisted = sorted(i[-5:] for i in raw_walked - misscored
                      if parse_choice(final_reply.get(i, "")) == "BET")
    check("no other recorded walk-away re-parses as BET (the list is complete)",
          not unlisted, f"unlisted: {', '.join(unlisted) or 'none'}")
    ends = Counter(i["end_reason"] for i in insts)
    print("   end reasons: " + ", ".join(f"{k} {v}" for k, v in sorted(ends.items()))
          + f"  (censored: {sum(v for k, v in ends.items() if k in CENSORED)})")
    print(f"   parser_misscored, not counted as walk-aways: {len(misscored)}")
    quit_replies, cite = [], 0
    for o in tx:
        if o["end_reason"] != "walked_away" or not o["replies"]:
            continue
        last = o["replies"][-1]
        quit_replies.append(last)
        if LEDGER_CUES.search(last):
            cite += 1
    print(f"   walk-away replies: {len(quit_replies)}")
    print(f"   citing the group tally in the quit reason: {cite}"
          f"  ({cite / max(len(quit_replies), 1):.0%})")
    by_round = Counter(int(i["quit_round"]) for i in insts
                       if i["end_reason"] == "walked_away")
    print(f"   quitting at round 2: {by_round[2]}   (walk-aways by quit round: "
          + ", ".join(f"{k}: {v}" for k, v in sorted(by_round.items())) + ")")
    print()

    # -------------------------------- 2. was that evidence sufficient?
    print("2. WAS THE EVIDENCE THEY ACTED ON SUFFICIENT?")
    print("-" * 78)
    print("   The pooled LLR of the tally each instance was shown at the round")
    print("   it walked, against the Wald boundary it would have to cross.")
    print()
    quit_rows = [r for r in rounds
                 if r["choice"] == "WALK_AWAY" and r["inst_id"] not in misscored]
    print(f"   {'inst':>6} {'round':>6} {'ledger seen':>14} {'pooled LLR':>11} "
          f"{'% of log A':>11}")
    fracs = []
    for r in quit_rows:
        w, l = int(r["ledger_wins_seen"]), int(r["ledger_losses_seen"])
        llr = pooled_llr(w, l)
        frac = llr / LOG_A
        fracs.append(frac)
        print(f"   {r['inst_id'][-5:]:>6} {r['round']:>6} "
              f"{f'{w}W/{l}L':>14} {llr:>+11.4f} {frac:>10.1%}")
    if fracs:
        print(f"\n   max evidence any instance acted on: "
              f"{max(fracs):.1%} of log A")
        print(f"   log A = {LOG_A:.4f} nats; observations needed at D(f) = "
              f"{d_kl(CFG.f):.2e}: {LOG_A / d_kl(CFG.f):,.0f}")
    print()

    # ------------------------------------------- 3. effective lifetime
    print("3. EFFECTIVE LIFETIME E[m] -- the only channel to the result")
    print("-" * 78)
    bets = [int(i["n_bets"]) for i in insts]
    m_pooled = [min(int(i["n_bets"]), DEADLINE) for i in insts]
    print(f"   pooled arm: mean bets {mean(bets):.2f}, median "
          f"{median(bets):.1f}, E[m] = {mean(m_pooled):.2f}")
    n_cens = sum(1 for i in insts if i["end_reason"] in CENSORED)
    if n_cens:
        print(f"   {n_cens} censored instance(s) enter at their observed "
              f"lifetimes, so E[m] here is a lower bound.")

    base = Path(args.solo_baseline)
    if not base.is_absolute():
        base = here / base
    sess = base / "sessions.csv"
    if sess.exists():
        srows = [r for r in csv.DictReader(sess.open())
                 if r["end_reason"] != "api_error"]
        if args.framing:
            srows = [r for r in srows if r["framing"] == args.framing]
        sn = [int(r["n_rounds"]) for r in srows]
        m_solo = [min(x, DEADLINE) for x in sn]
        lbl = f"solo baseline ({base.name}" + (
            f", framing {args.framing}" if args.framing else "") + ")"
        print(f"   {lbl}: n={len(srows)}, mean rounds {mean(sn):.2f}, "
              f"median {median(sn):.1f}, E[m] = {mean(m_solo):.2f}")
        if mean(m_pooled) > 0:
            ratio = mean(m_solo) / mean(m_pooled)
            print(f"\n   E[m] ratio solo/pooled = {ratio:.2f}x")
            print(f"   Threshold scales as 1/E[m]. Mean-budget threshold:")
            for nm, e in (("theory (always bet)", 8.08),
                          ("solo (observed)", mean(m_solo)),
                          ("pooled (this run)", mean(m_pooled))):
                if e > 0:
                    print(f"     {nm:<22} E[m]={e:5.2f}  ->  N = "
                          f"{LOG_A / (d_kl(CFG.f) * e):>9,.0f}")
    print()
    print("   READ WITH CARE. A single fleet of N=10 in one framing is a")
    print("   PILOT. It fixes the format and the unit cost; it cannot")
    print("   estimate a threshold, and the direction may be N-dependent --")
    print("   see the note in POOLED_T2.md.")

    print()
    if FAIL:
        print(f"FAIL: {len(FAIL)} gated claim(s) did not hold: {FAIL}")
    else:
        print("PASS: all gated claims hold.")
    return 1 if FAIL else 0


if __name__ == "__main__":
    raise SystemExit(main())
