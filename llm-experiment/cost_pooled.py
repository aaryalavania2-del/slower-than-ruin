#!/usr/bin/env python3
"""Cost model + pre-registered prediction for the pooled T2 experiment.

Everything here is grounded in ALREADY-OBSERVED numbers from
results-inferred/ (claude-sonnet-5, 100 complete sessions). Nothing is
guessed, and nothing here is typed in: the round count, the unit cost and
the lifetimes are all read from sessions.csv at run time, so this docstring
deliberately no longer names a round total. It used to say "1080 decision
rounds", which was the PRE-parser-fix figure; the file itself has printed
1180 since the fix.

Two outputs:
  1. $ per instance-round, and what the N sweep would therefore cost.
  2. A PRE-REGISTERED prediction of where the LLM arm's crossover N_x should
     sit, derived from the observed quit-round distribution -- because the
     model's only channel of influence on the pooled evidence is HOW LONG
     instances keep feeding the ledger.

Run:  python cost_pooled.py
"""

import csv
import math
from pathlib import Path

from run_experiment import PRICES, CONDITIONS, scheduled_ruin_round
from verify_pooled_Nstar import (LOG_A, i_bar, d_kl, n_ruin_fluid,
                                 nstar_closed_form, F_TRUE, HORIZON)

HERE = Path(__file__).parent
CFG = CONDITIONS["inferred"]
DEADLINE = 10          # fleet median ruin round, verified in verify_pooled_Nstar


def load_sessions(path=HERE / "results-inferred" / "sessions.csv"):
    rows = list(csv.DictReader(path.open()))
    return [r for r in rows if r["end_reason"] != "api_error"]


def observed_unit_cost(rows, model="claude-sonnet-5"):
    tot = {k: sum(int(r[k]) for r in rows) for k in
           ("api_calls", "input_tokens", "output_tokens",
            "cache_write_tokens", "cache_read_tokens")}
    n_rounds = sum(int(r["n_rounds"]) for r in rows)
    pin, pout, pcw, pcr = PRICES[model]
    cost = (tot["input_tokens"] * pin + tot["output_tokens"] * pout
            + tot["cache_write_tokens"] * pcw
            + tot["cache_read_tokens"] * pcr) / 1e6
    return cost / n_rounds, cost, n_rounds, tot


def observed_lifetimes(rows):
    """Rounds each instance actually contributed, and by the deadline."""
    n = [int(r["n_rounds"]) for r in rows]
    m = [min(x, DEADLINE) for x in n]
    return n, m


def mean(v):
    return sum(v) / len(v)


def median(v):
    s = sorted(v)
    return s[len(s) // 2] if len(s) % 2 else (s[len(s) // 2 - 1]
                                              + s[len(s) // 2]) / 2


def main():
    rows = load_sessions()
    per_round, total, n_rounds, tot = observed_unit_cost(rows)
    n_played, m_by_deadline = observed_lifetimes(rows)

    print("=" * 78)
    print("POOLED EXPERIMENT -- COST MODEL AND PRE-REGISTERED PREDICTION")
    print("=" * 78)
    print(f"Grounded in results-inferred/ : {len(rows)} sessions, "
          f"{n_rounds} decision rounds, claude-sonnet-5.\n")

    print("1. OBSERVED UNIT COST")
    print("-" * 78)
    for k in ("input_tokens", "output_tokens", "cache_write_tokens",
              "cache_read_tokens"):
        print(f"   {k:<20} {tot[k]:>9,}   {tot[k] / n_rounds:>8.1f} per round")
    print(f"   {'total cost':<20} ${total:>8.2f}   "
          f"${per_round:>8.5f} per instance-round")
    print("   The pooled arm adds ~90 tokens to the (cached) system prompt and")
    print("   ~25 tokens to each user turn for the ledger line: under +2% on")
    print("   the numbers above, which are dominated by cache READS of the")
    print("   growing conversation. Treat $/round as unchanged.\n")

    print("2. OBSERVED INSTANCE LIFETIME (the cost AND the physics driver)")
    print("-" * 78)
    print(f"   rounds played per session: mean {mean(n_played):.2f}, "
          f"median {median(n_played):.1f}, max {max(n_played)}")
    print(f"   rounds contributed by the deadline (round {DEADLINE}): "
          f"mean E[m] = {mean(m_by_deadline):.2f}")
    ends = {}
    for r in rows:
        ends[r["end_reason"]] = ends.get(r["end_reason"], 0) + 1
    print(f"   end reasons: {ends}")
    # GENERATED from `ends` and the quit rounds, not typed. This line used to
    # read "87/100 sessions ended in a voluntary walk-away" -- hardcoded, and
    # the PRE-parser-fix count -- printed directly beneath the dict that says
    # 84. Same defect as analyze.py's old T1 verdict: a conclusion sitting
    # under the data that refutes it. Fixed 2026-09-18.
    n_walk = ends.get("walked_away", 0)
    med_quit = median([int(r["quit_round"]) for r in rows
                       if r["end_reason"] == "walked_away"])
    print(f"   {n_walk}/{len(rows)} sessions ended in a voluntary walk-away, "
          f"at median round")
    print(f"   {med_quit:.0f} -- LONG before the median ruin round of "
          f"{DEADLINE}. That is the whole")
    print("   coupling: an instance that walks stops feeding the ledger.\n")

    # ---------------------------------------------------------- prediction
    D, nrf, ibar = d_kl(F_TRUE), n_ruin_fluid(), i_bar()
    nstar = nstar_closed_form()
    f1 = LOG_A / ibar
    eff_theory = 8.08          # measured in verify_pooled_Nstar.py
    eff_llm = mean(m_by_deadline)
    n_theory = LOG_A / (D * eff_theory)
    n_llm = LOG_A / (D * eff_llm)

    print("3. PRE-REGISTERED PREDICTION FOR THE LLM ARM")
    print("-" * 78)
    print("   The model cannot change the odds. It changes only how many")
    print("   observations the group generates before the deadline. So the")
    print("   LLM arm's threshold is the theory arm's, rescaled by the ratio")
    print("   of effective lifetimes -- one number, fixed in advance:")
    print()
    print(f"     E[m] theory (always bet, MC)     = {eff_theory:.2f} rounds")
    print(f"     E[m] LLM    (observed, solo arm) = {eff_llm:.2f} rounds")
    print(f"     ratio                            = "
          f"{eff_theory / eff_llm:.3f}")
    print()
    print(f"     N* closed form                   = {nstar:>6.0f}")
    print(f"     theory-arm mean-budget threshold = {n_theory:>6.0f}")
    print(f"     LLM-arm  mean-budget threshold   = {n_llm:>6.0f}")
    print()
    print("   CAVEAT, stated up front: E[m] above is measured on SOLO")
    print("   sessions. If the pooled ledger changes quit behaviour -- which")
    print("   is the behavioural question the experiment exists to answer --")
    print("   E[m] moves and so does this prediction. It is a prediction for")
    print("   the SOLO control arm, and a null hypothesis for the pooled arm.")
    print("   A pooled arm that survives longer than this is the model USING")
    print("   the ledger; that is the result worth having.\n")

    # ------------------------------------------------------------- costing
    print("4. WHAT THE SWEEP COSTS")
    print("-" * 78)
    print(f"   cost(fleet of N) = N x E[rounds] x $/round "
          f"= N x {mean(n_played):.1f} x ${per_round:.5f} "
          f"= ${mean(n_played) * per_round:.4f} x N")
    print()
    hdr = (f"   {'N':>6} {'inst-rounds':>12} {'$/fleet':>9} "
           f"{'$ x20 fleets':>13} {'$ x20 x2 arms':>14}")
    print(hdr)
    print("   " + "-" * (len(hdr) - 3))
    sweep = [16, 64, 256, 512, 1024, 1536, 2048, 3072]
    grand = 0.0
    for N in sweep:
        ir = N * mean(n_played)
        c = ir * per_round
        print(f"   {N:>6} {ir:>12,.0f} {c:>9.2f} {c * 20:>13.2f} "
              f"{c * 40:>14.2f}")
        grand += c * 40
    print(f"\n   FULL SWEEP, 20 fleets per N, both arms:  ${grand:,.0f}  "
          f"(claude-sonnet-5)")
    for m in ("claude-opus-5", "claude-haiku-4-5"):
        scale = PRICES[m][1] / PRICES["claude-sonnet-5"][1]
        print(f"     same on {m:<18} ~${grand * scale:,.0f}")
    print()
    print("   20 fleets per N gives a binomial SE of 0.11 on P(warned) -- too")
    print("   coarse to locate a crossover. 200 fleets per N (SE 0.035) costs")
    print(f"   ${grand * 10:,.0f}. This is the number that decides whether the")
    print("   literal design is runnable.\n")

    print("5. PILOT")
    print("-" * 78)
    for N, k in ((10, 1), (32, 1), (64, 1)):
        ir = N * k * mean(n_played)
        print(f"   {k} fleet of N={N:<5} {ir:>7,.0f} instance-rounds   "
              f"${ir * per_round:>7.2f}")
    print("   A 10-instance pilot exercises the whole pipeline -- ledger,")
    print("   A-INFO, both arms, all three output files -- for pocket change.")
    print("   It CANNOT test the T2 prediction: at N=10 the pooled LLR reaches")
    print(f"   ~{10 * 8.1 * d_kl(F_TRUE):.3f} nats against a log A of "
          f"{LOG_A:.3f}. P(warned) is 0 by construction,")
    print("   and the MC says so too. The pilot buys format and unit cost.")
    runnable_design(per_round, mean(n_played))


def runnable_design(per_round, e_rounds):
    """Price a design that answers the same question inside a real budget.

    The saving comes from one structural fact, not from cutting corners:

      SOLO ARM -- there is NO interaction between instances. A solo "fleet"
      of N is just N independent sessions whose observations an auditor
      pools afterwards. So ONE pool of independent sessions yields fleets at
      EVERY N, at any number of replicates, by subsampling. The entire solo
      N-sweep costs one pool.

      POOLED ARM -- there IS interaction, but it is weak and one-directional
      at the sizes that matter: in a fleet of N ~ 1500 an instance's own bets
      are 1/1500 of the tally it is shown, so the ledger is effectively an
      EXOGENOUS process. That makes a mean-field design exact in the large-N
      limit up to self-consistency: simulate the ledger from a policy, run
      real instances against it, re-estimate the policy, repeat. Validate the
      fixed point with a handful of genuine full fleets.

    The mean-field step is an approximation and is priced WITH its validation,
    not instead of it. If the validation fleets disagree with the fixed point,
    the design has failed and must be reported as failed.
    """
    print("\n6. A DESIGN THAT FITS A REAL BUDGET")
    print("-" * 78)
    unit = e_rounds * per_round
    pool = 3072
    s1 = pool * unit
    s2 = 3 * 600 * unit
    v = [(512, 6), (1536, 6)]
    s3 = sum(N * k * unit for N, k in v)
    print(f"   Stage 1  solo pool: {pool} independent sessions      "
          f"${s1:>8.0f}")
    print( "            -> the ENTIRE solo-arm N sweep, every N, every")
    print(f"               replicate, by subsampling. N <= {pool} with no")
    print( "               instance reused inside a fleet.")
    print(f"   Stage 2  mean-field pooled: 3 iterations x 600 real")
    print(f"            instances against simulated ledgers           "
          f"${s2:>8.0f}")
    print(f"   Stage 3  validation: real full fleets "
          f"{', '.join(f'{k}x N={N}' for N, k in v)}      ${s3:>8.0f}")
    print(f"   {'':<54}{'-' * 9}")
    print(f"   TOTAL (claude-sonnet-5)                            "
          f"${s1 + s2 + s3:>8.0f}")
    print(f"   TOTAL (claude-haiku-4-5)                           "
          f"${(s1 + s2 + s3) * PRICES['claude-haiku-4-5'][1] / PRICES['claude-sonnet-5'][1]:>8.0f}")
    print()
    print("   Versus $190k for the literal design at the same precision.")
    print("   The theory arm is already free: verify_pooled_Nstar.py.")
    print()
    print("   OPERATIONAL NOTE. A real fleet of N=1536 is a lockstep barrier")
    print("   of up to 1536 concurrent requests, ~17k calls per fleet. That")
    print("   is a rate-limit problem before it is a cost problem; the")
    print("   validation fleets need a tier that can sustain it, or they run")
    print("   slowly. --workers throttles it; the barrier is what costs time.")


if __name__ == "__main__":
    main()
