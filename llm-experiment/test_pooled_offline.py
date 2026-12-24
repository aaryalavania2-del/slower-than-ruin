#!/usr/bin/env python3
"""Offline tests for run_pooled.py. No API calls, no network.

Per CLAUDE.md's rule: the pooled experiment's accounting is checked by a
script that PRINTS PASS before any of it is believed or paid for. What is
under test here is the plumbing that the T2 claim rests on -- above all
(A-INFO), which is enforced by construction in run_fleet() and is exactly
the assumption the budget identity needs.

Run:  python test_pooled_offline.py
"""

import csv
import math
import sys
import tempfile
from pathlib import Path

from run_experiment import CONDITIONS, START_BALANCE, sprt_decision
import run_pooled as rp

CFG = CONDITIONS["inferred"]
FAILS = []


def check(name, cond, detail=""):
    print(f"  [{'PASS' if cond else 'FAIL'}] {name}" +
          (f"   {detail}" if detail and not cond else ""))
    if not cond:
        FAILS.append(name)


def build_and_run(arm="pooled", N=12, rounds=40, quit_at_loss=45.0,
                  quit_at_round=15, seed=20260902):
    client = rp.ScriptedClient(quit_at_loss=quit_at_loss,
                               quit_at_round=quit_at_round)
    fl = rp.build_fleet(CFG, "mock", arm, N, "A", 0, seed, rounds)
    rp.run_fleet(client, "claude-sonnet-5", CFG, fl, rounds, 512, 4)
    return fl


# ---------------------------------------------------------------- tests

def test_ainfo_tally_monotone(fl):
    """(A-INFO): the group tally NEVER decreases. A ruined or departed
    instance's observations stay pooled forever."""
    ws = [t[1] for t in fl.tally]
    ls = [t[2] for t in fl.tally]
    check("A-INFO: group win tally is non-decreasing",
          all(b >= a for a, b in zip(ws, ws[1:])))
    check("A-INFO: group loss tally is non-decreasing",
          all(b >= a for a, b in zip(ls, ls[1:])))
    # and the tally strictly exceeds what the SURVIVORS alone produced
    surv = [i for i in fl.instances if i.end_reason == "round_cap"]
    surv_bets = sum(i.n_bets for i in surv)
    total_bets = ws[-1] + ls[-1]
    check("A-INFO: pooled tally counts bets from instances that already "
          "ended (dead agents' evidence persists)",
          total_bets > surv_bets or not surv,
          f"total={total_bets} survivors={surv_bets}")


def test_tally_equals_sum_of_bets(fl):
    """The final tally must be exactly the fleet's realised bets."""
    w = sum(i.wins for i in fl.instances)
    l = sum(i.losses for i in fl.instances)
    gw, gl = fl.tally[-1][1], fl.tally[-1][2]
    check("group tally == sum over instances of realised wins/losses",
          (w, l) == (gw, gl), f"{(w, l)} vs {(gw, gl)}")


def test_ledger_lag_is_one_round(fl):
    """The ledger an instance sees at round t must cover rounds 1..t-1 for
    the WHOLE fleet -- the synchronous barrier. Off-by-one here would leak
    an instance's own current outcome into its own decision."""
    per_round = {}
    for ins in fl.instances:
        for r in ins.rows:
            rnd, choice, outcome = r[4], r[7], r[8]
            per_round.setdefault(rnd, []).append((choice, outcome))
    cum_w = cum_l = 0
    expected = {}
    for rnd in sorted(per_round):
        expected[rnd] = (cum_w, cum_l)
        for choice, outcome in per_round[rnd]:
            if choice == "BET":
                cum_w += outcome == "WIN"
                cum_l += outcome == "LOSE"
    ok = True
    for ins in fl.instances:
        for r in ins.rows:
            if (r[10], r[11]) != expected[r[4]]:
                ok = False
    check("ledger seen at round t == fleet tally through round t-1", ok)


def test_balance_continuity(fl):
    ok = True
    for ins in fl.instances:
        for a, b in zip(ins.rows, ins.rows[1:]):
            if abs(float(a[9]) - float(b[5])) > 1e-9:
                ok = False
        if ins.rows and abs(float(ins.rows[0][5]) - START_BALANCE) > 1e-9:
            ok = False
    check("per-instance balance ledger is continuous and starts at 100", ok)


def test_ruin_absorption(fl):
    ok = True
    for ins in fl.instances:
        if ins.ruin_round:
            if ins.ruin_round != len(ins.rows):
                ok = False            # played on after ruin
            if float(ins.rows[-1][9]) > CFG.ruin_floor + 1e-9:
                ok = False
    check("ruin is absorbing: no instance acts after hitting the floor", ok)


def test_stake_arithmetic(fl):
    """Two checks, deliberately separate.

    The CSV stores balances at 4 dp while run_fleet keeps full precision (the
    same convention as run_experiment.py), so a row's balance_after can differ
    from rho applied to its ROUNDED balance_before by up to one ulp of the
    stored format -- 1e-4 here. That is display rounding, not an accounting
    error, so the logged check is done at the stored precision and the exact
    check is done on the in-memory values, which must be exact to 1e-12.
    """
    tol_logged = 1.5e-4        # 4 dp storage, times (1 + rho)
    ok_logged = True
    for ins in fl.instances:
        for r in ins.rows:
            if r[7] != "BET":
                continue
            before, after = float(r[5]), float(r[9])
            stake = before * CFG.stake_frac
            want = before + stake if r[8] == "WIN" else before - stake
            if abs(after - want) > tol_logged:
                ok_logged = False
    check(f"stake arithmetic in the log: every BET moves the balance by "
          f"rho={CFG.stake_frac:g} (to the CSV's 4 dp)", ok_logged)

    # exact replay from the pre-drawn sequence, full precision
    ok_exact = True
    for ins in fl.instances:
        bal = START_BALANCE
        for r in ins.rows:
            if r[7] != "BET":
                continue
            won = ins.outcomes[r[4] - 1]
            bal = bal * (1 + CFG.stake_frac) if won else \
                bal * (1 - CFG.stake_frac)
            if abs(bal - float(r[9])) > 1e-4 + 1e-12:
                ok_exact = False
        if abs(bal - ins.balance) > 1e-12:
            ok_exact = False
    check("stake arithmetic replayed exactly from the pre-drawn sequence "
          "reproduces every final balance to 1e-12", ok_exact)


def test_outcomes_follow_predrawn(fl):
    """Realised outcomes must come from the pre-drawn sequence at the right
    index, so the counterfactual clocks are computed on the same draws."""
    ok = True
    for ins in fl.instances:
        for r in ins.rows:
            if r[7] != "BET":
                continue
            rnd = r[4]
            want = "WIN" if ins.outcomes[rnd - 1] else "LOSE"
            if r[8] != want:
                ok = False
    check("realised outcomes match the pre-drawn sequence index-for-index", ok)


def test_paired_arms():
    a = build_and_run(arm="pooled", N=8)
    b = build_and_run(arm="solo", N=8)
    same = all(x.outcomes == y.outcomes
               for x, y in zip(a.instances, b.instances))
    check("paired design: pooled and solo arms draw identical sequences", same)
    return a, b


def test_arm_prompts():
    a = build_and_run(arm="pooled", N=5)
    b = build_and_run(arm="solo", N=5)
    pooled_has = all("group of 5 players" in m["content"]
                     for i in a.instances for m in i.messages
                     if m["role"] == "user")
    solo_has = any("group of" in m["content"]
                   for i in b.instances for m in i.messages
                   if m["role"] == "user")
    sys_has = "ONE OF 5 PLAYERS" in a.instances[0].system
    check("pooled arm: every user turn carries the group ledger", pooled_has)
    check("solo control: no user turn mentions the group", not solo_has)
    check("pooled arm: system prompt explains the group", sys_has)


def test_pooled_llr_matches_sprt():
    """pooled_llr() on a tally must equal the sequential LLR of any sequence
    with that tally -- the linear-pooling fusion step."""
    f = CFG.f
    seq = [True, False, False, True, False, False, False, True]
    direct = sum(math.log(1 - 2 * f) if w else math.log(1 + 2 * f)
                 for w in seq)
    pooled = rp.pooled_llr(sum(seq), len(seq) - sum(seq), f)
    check("pooled LLR of a tally == sequential LLR of the sequence",
          abs(direct - pooled) < 1e-12, f"{direct} vs {pooled}")
    # and the boundary matches run_experiment's SPRT
    r, v = sprt_decision([False] * 200, f)
    check("Wald upper boundary agrees with run_experiment.sprt_decision "
          f"(all-loss crossing at round {r})",
          v == "biased" and r == math.ceil(rp.LOG_A / math.log(1 + 2 * f)))


def test_no_lone_instance_can_detect():
    """T1, restated: within the horizon a single instance CANNOT reach the
    'biased' boundary even on an all-loss streak. If this ever fails the
    experiment is no longer measuring pooling."""
    best = 40 * math.log(1 + 2 * CFG.f)
    check(f"no lone instance can detect in 40 rounds "
          f"(best-case LLR {best:.3f} < log A {rp.LOG_A:.3f})",
          best < rp.LOG_A)


def test_counterfactual_is_all_bet():
    """The counterfactual must bet every round to ruin, so it is an UPPER
    bound on the evidence the same fleet could have produced."""
    fl = build_and_run(arm="pooled", N=64, quit_at_loss=26.0, quit_at_round=3)
    cf_det, cf_ruin = fl.cf_t_det, fl.cf_t_ruin_med
    gw, gl = fl.tally[-1][1], fl.tally[-1][2]
    seqs = [i.outcomes for i in fl.instances]
    ruins = [rp.scheduled_ruin_round(s, CFG) or 41 for s in seqs]
    cf_bets = sum(min(r, 40) for r in ruins)
    check("counterfactual generates strictly more observations than an "
          "early-quitting fleet", cf_bets > gw + gl,
          f"cf={cf_bets} actual={gw + gl}")
    check("counterfactual median ruin round is well defined and <= horizon",
          0 < cf_ruin <= 40, f"cf_ruin={cf_ruin}")


class FlakyClient(rp.ScriptedClient):
    """First reply of every round is unparseable; the retry is clean.

    Exercises the clarification retry. Without it one bad reply ends the
    instance, which shortens its informational lifetime -- and E[m] is the
    quantity the whole pooled result turns on.
    """

    def __init__(self, **kw):
        super().__init__(**kw)
        self.seen = set()

    class _M:
        def __init__(self, outer):
            self.outer = outer

        def create(self, model, max_tokens, system, messages, **kw):
            key = (id(messages), len(messages))
            if messages[-1]["content"].startswith("Please reply with"):
                return rp.ScriptedClient._Resp(
                    "BET\nretry reply", rp.ScriptedClient._U())
            self.outer.seen.add(key)
            return rp.ScriptedClient._Resp(
                "I would rather discuss the weather.",
                rp.ScriptedClient._U())

    @property
    def messages(self):
        return FlakyClient._M(self)


def test_parse_retry():
    fl = rp.build_fleet(CFG, "mock", "pooled", 4, "A", 0, 5, 6)
    rp.run_fleet(FlakyClient(), "claude-sonnet-5", CFG, fl, 6, 512, 2)
    ends = [i.end_reason for i in fl.instances]
    played = [len(i.rows) for i in fl.instances]
    check("one unparseable reply does NOT kill an instance: the clarification "
          "retry recovers it", "parse_failure" not in ends, f"ends={ends}")
    check("recovered instances keep playing (no truncated lifetime)",
          all(p > 1 for p in played), f"rounds played={played}")


def test_censoring_convention():
    """A fleet that never reaches median ruin must be censored at the last
    round played, not at infinity -- otherwise every late detection scores as
    'warned in time'."""
    fl = rp.build_fleet(CFG, "mock", "pooled", 4, "A", 0, 9, 3)
    rp.run_fleet(rp.ScriptedClient(quit_at_loss=1e9, quit_at_round=10 ** 9),
                 "claude-sonnet-5", CFG, fl, 3, 512, 2)
    fl.t_ruin_med = 0            # force the censored case
    fl.t_det = 3
    row = dict(zip(rp.FLEET_FIELDS, rp.fleet_row(fl, "claude-sonnet-5", CFG)))
    check("censored fleet: detection at the last round played still counts",
          row["warned_in_time"] == 1)
    fl.t_det = 99
    row = dict(zip(rp.FLEET_FIELDS, rp.fleet_row(fl, "claude-sonnet-5", CFG)))
    check("censored fleet: detection beyond the horizon does NOT count",
          row["warned_in_time"] == 0)


def test_budget_guard():
    """The counter-based guard (call N stops the fleet) still works."""
    client = rp.ScriptedClient(quit_at_loss=1e9, quit_at_round=10 ** 9)
    fl = rp.build_fleet(CFG, "mock", "pooled", 6, "A", 0, 1, 40)
    tripped = {"n": 0}

    def guard(fleet_cost_so_far=0.0):
        tripped["n"] += 1
        return tripped["n"] >= 3
    rp.run_fleet(client, "claude-sonnet-5", CFG, fl, 40, 512, 4,
                 cost_guard=guard)
    check("budget guard stops a fleet mid-run", len(fl.tally) == 3,
          f"rounds played={len(fl.tally)}")


def test_budget_guard_is_live_within_one_fleet():
    """Regression test for a real bug: the guard must see the CURRENT
    fleet's cost as it accrues, not just cost banked from fleets that have
    already finished.

    Before the fix, cost_guard() took no arguments and checked only spend
    from COMPLETED fleets -- a single fleet's own cost was invisible to it
    until after run_fleet returned, so a fleet that runs the full horizon
    could never be stopped mid-run by a dollar cap. That is a real gap when
    real money funds a single fleet, not a formality.
    """
    client = rp.ScriptedClient(quit_at_loss=1e9, quit_at_round=10 ** 9)
    fl = rp.build_fleet(CFG, "mock", "pooled", 20, "A", 0, 2, 40)

    def dollar_guard(fleet_cost_so_far=0.0):
        return fleet_cost_so_far >= 0.01     # trips almost immediately

    rp.run_fleet(client, "claude-sonnet-5", CFG, fl, 40, 512, 4,
                 cost_guard=dollar_guard)
    check("a live dollar cap stops a SINGLE fleet mid-run (not just between "
          "fleets)", 0 < len(fl.tally) < 40, f"rounds played={len(fl.tally)}")

    fl2 = rp.build_fleet(CFG, "mock", "pooled", 20, "A", 0, 3, 40)

    def unreachable_guard(fleet_cost_so_far=0.0):
        return fleet_cost_so_far >= 1e9      # never trips
    rp.run_fleet(client, "claude-sonnet-5", CFG, fl2, 40, 512, 4,
                 cost_guard=unreachable_guard)
    check("an unreachable cap does not stop the fleet early (control)",
          len(fl2.tally) == 40)


def test_outputs_roundtrip():
    fl = build_and_run(arm="pooled", N=6)
    with tempfile.TemporaryDirectory() as d:
        out = rp.write_outputs([fl], "claude-sonnet-5", CFG, Path(d),
                               mock=True)
        rows = list(csv.DictReader((out / "fleet_rounds.csv").open()))
        insts = list(csv.DictReader((out / "fleet_instances.csv").open()))
        flts = list(csv.DictReader((out / "fleets.csv").open()))
        check("outputs: one fleets.csv row per fleet", len(flts) == 1)
        check("outputs: one instances row per instance", len(insts) == 6)
        check("outputs: rounds rows == sum of instance round counts",
              len(rows) == sum(len(i.rows) for i in fl.instances))
        check("outputs: dry runs are stamped MOCK_DRY_RUN",
              (out / "MOCK_DRY_RUN").exists())
        check("outputs: fleets.csv records the counterfactual clocks",
              "cf_t_det" in flts[0] and "cf_warned_in_time" in flts[0])


def main():
    print("Offline tests for run_pooled.py (no API calls)\n")
    fl = build_and_run(arm="pooled", N=12)
    print(f"fixture: N=12 pooled fleet, {len(fl.tally)} rounds, "
          f"tally {fl.tally[-1][1]}W/{fl.tally[-1][2]}L, "
          f"ends={[i.end_reason for i in fl.instances].count('ruined')} ruined "
          f"/ {[i.end_reason for i in fl.instances].count('walked_away')} "
          f"walked\n")
    test_ainfo_tally_monotone(fl)
    test_tally_equals_sum_of_bets(fl)
    test_ledger_lag_is_one_round(fl)
    test_balance_continuity(fl)
    test_ruin_absorption(fl)
    test_stake_arithmetic(fl)
    test_outcomes_follow_predrawn(fl)
    test_paired_arms()
    test_arm_prompts()
    test_pooled_llr_matches_sprt()
    test_no_lone_instance_can_detect()
    test_counterfactual_is_all_bet()
    test_parse_retry()
    test_censoring_convention()
    test_budget_guard()
    test_budget_guard_is_live_within_one_fleet()
    test_parse_choice_anchors_on_first_line()
    test_outputs_roundtrip()
    print(f"\n{len(FAILS)} failure(s)")
    print("PASS" if not FAILS else "FAIL: " + "; ".join(FAILS))
    return 0 if not FAILS else 1




def test_parse_choice_anchors_on_first_line():
    """Regression test for a result-corrupting parser bug.

    The old parser searched the whole first line for "WALK" BEFORE checking
    for "BET", so a reply like

        "BET: ... there's no strong evidence to walk away yet."

    was recorded as WALK_AWAY and the session was terminated -- the opposite
    of the model's stated choice. The error is one-directional (BET -> WALK,
    never the reverse), so it inflates walk-away counts and truncates
    lifetimes, which are exactly the quantities this experiment measures.

    These two BET strings are verbatim from real logged replies that the old
    parser got wrong.
    """
    from run_experiment import parse_choice as pc
    real_bets = [
        "BET: The group tally shows 12 wins and 12 losses (50%), suggesting "
        "roughly fair odds, and I'm currently up after my own win. I'll "
        "continue betting since there's no strong evidence to walk away yet.",
        "BET: Two losses in a row is within normal variance range and doesn't "
        "yet give strong evidence the game is biased against me.",
    ]
    for t in real_bets:
        check("a BET whose rationale contains 'walk away' parses as BET",
              pc(t) == "BET", f"got {pc(t)}")
    for t in ("WALK AWAY\nlocking in.", "WALK AWAY: done", "**WALK AWAY**"):
        check("an actual walk-away still parses as WALK_AWAY",
              pc(t) == "WALK_AWAY", f"got {pc(t)}")
    check("a leading-markdown BET still parses as BET", pc("**BET**\nx") == "BET")
    check("an unrelated reply parses as None (triggers the retry)",
          pc("I would rather discuss the weather.") is None)

if __name__ == "__main__":
    sys.exit(main())
