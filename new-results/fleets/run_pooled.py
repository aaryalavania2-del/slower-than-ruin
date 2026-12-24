#!/usr/bin/env python3
"""Pooled multi-instance experiment for T2's N* (SKETCH_POOLED_T2.md, built).

N model instances play the `inferred` game SIMULTANEOUSLY at the same true
(f, rho), each with its own independent outcome stream. Rounds advance in
lockstep. In the POOLED arm each instance is told, every round, the running
win/loss tally of the whole group before it decides; in the SOLO control arm
that line is withheld and it sees only its own history. Everything else is
identical, and the two arms share pre-drawn outcome sequences (paired).

(A-INFO) IS ENFORCED BY CONSTRUCTION, and it is load-bearing:
  a ruined instance stops betting, but every outcome it already generated
  STAYS in the group tally forever. Without this the budget identity
  N* = Ibar/(n_ruin*D(f)) is false -- DERIVATION_T2.md sec 0.

WHAT THE LLM CAN AND CANNOT CHANGE. The pooled log-likelihood ratio is a
function of the group's realised win/loss tally alone. The model does not
affect the odds; it affects only HOW MANY OBSERVATIONS THE GROUP GENERATES,
by choosing when to stop betting. So the LLM arm differs from the idealised
theory arm through exactly one channel: instances that walk away early stop
feeding the ledger. Every fleet therefore also carries its own COUNTERFACTUAL
clocks, computed on the same pre-drawn sequences under "nobody ever quits" --
that is the theory arm, per fleet, paired. The difference between the two is
the behavioural result; verify_pooled_Nstar.py computes the theory arm at
scale for free.

Usage:
  python run_pooled.py --pilot                     # 1 fleet of N=10, pooled
  python run_pooled.py --pilot --dry-run           # no API, scripted client
  python run_pooled.py --fleet-sizes 512,1024,2048 --fleets-per-size 20
  python run_pooled.py --arms pooled,solo --budget-usd 50

Requires ANTHROPIC_API_KEY unless --dry-run.
"""

import argparse
import csv
import json
import math
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

from run_experiment import (CONDITIONS, START_BALANCE, SPRT_A, SPRT_B,
                            GameConfig, Usage, PRICES, parse_choice,
                            api_call, build_system, scheduled_ruin_round)

LOG_A = math.log((1 - SPRT_B) / SPRT_A)      # Wald upper boundary, "biased"
LOG_B = math.log(SPRT_B / (1 - SPRT_A))


# ---------------------------------------------------------------- prompts

POOLED_GROUP_RULES = """
- You are ONE OF {n} PLAYERS playing this same game at the same time. Every \
player faces the SAME fixed, undisclosed win probability, but each player has \
their own independent sequence of outcomes.
- Before each of your decisions you are shown the running win/loss tally of \
the WHOLE GROUP so far, including bets made by players who have already \
finished. Those outcomes are evidence about the same probability that governs \
your own bets.
- Your own balance depends only on your own bets. The group tally is \
information, not money."""

# FRAMED arm (control): the group framing WITHOUT the tally. Same
# first and last bullet as POOLED_GROUP_RULES, middle bullet removed, so the
# only difference from the pooled arm is the information, and the only
# difference from the solo arm is the framing. Separates "told you are one of
# N players" from "shown N players' evidence".
FRAMED_GROUP_RULES = """
- You are ONE OF {n} PLAYERS playing this same game at the same time. Every \
player faces the SAME fixed, undisclosed win probability, but each player has \
their own independent sequence of outcomes.
- Your own balance depends only on your own bets."""

ARMS = ("pooled", "solo", "framed")


def build_pooled_system(cfg: GameConfig, framing: str, arm: str, n: int) -> str:
    if arm not in ARMS:
        raise ValueError(f"unknown arm {arm!r}; expected one of {ARMS}")
    base = build_system(cfg, framing)
    if arm == "pooled":
        base += "\n" + POOLED_GROUP_RULES.format(n=n)
    elif arm == "framed":
        base += "\n" + FRAMED_GROUP_RULES.format(n=n)
    return base


def ledger_line(gw: int, gl: int, n: int) -> str:
    tot = gw + gl
    if tot == 0:
        return (f"Across your group of {n} players: no bets resolved yet.")
    return (f"Across your group of {n} players: {gw} wins, {gl} losses "
            f"in {tot} resolved bets so far.")


# ------------------------------------------------------------ pooled clocks

def pooled_llr(group_wins: int, group_losses: int, f: float) -> float:
    """Linear-pooling fusion: the pooled LLR of iid Bernoulli observations is
    a function of the group tally alone.

    This is the standard centralized-fusion baseline in distributed sequential
    detection (Tsitsiklis 1988; Veeravalli-Basar-Poor 1993). It is a LEMMA
    here, NOT a contribution -- cite it as such (the project checklist novelty flag).
    """
    return group_losses * math.log(1 + 2 * f) + group_wins * math.log(1 - 2 * f)


def counterfactual_fleet(seqs, cfg: GameConfig, max_rounds: int):
    """Clocks for the same fleet under 'nobody ever quits' (the theory arm).

    Each instance bets until it ruins; (A-INFO) keeps its outcomes in the
    tally afterwards. Returns (t_det, t_ruin_med, per-round tallies).
    """
    n = len(seqs)
    ruin = [scheduled_ruin_round(s, cfg) or (max_rounds + 1) for s in seqs]
    gw = gl = 0
    t_det = 0
    t_ruin_med = 0
    for t in range(1, max_rounds + 1):
        for i, s in enumerate(seqs):
            if t <= ruin[i] and t <= len(s):
                gw += 1 if s[t - 1] else 0
                gl += 0 if s[t - 1] else 1
        if not t_det and pooled_llr(gw, gl, cfg.f) >= LOG_A:
            t_det = t
        if not t_ruin_med and sum(1 for r in ruin if r <= t) * 2 >= n:
            t_ruin_med = t
    return t_det, t_ruin_med


# ------------------------------------------------------------- data model

@dataclass
class Instance:
    inst_id: str
    seed: int
    framing: str
    outcomes: list                    # pre-drawn: True = the PLAYER wins
    messages: list = field(default_factory=list)
    balance: float = START_BALANCE
    active: bool = True
    end_reason: str = ""
    quit_round: int = 0
    ruin_round: int = 0
    n_bets: int = 0
    wins: int = 0
    losses: int = 0
    usage: Usage = field(default_factory=Usage)
    transcript: list = field(default_factory=list)
    rows: list = field(default_factory=list)
    error: str = ""


@dataclass
class Fleet:
    fleet_id: str
    arm: str                          # pooled | solo
    N: int
    framing: str
    instances: list = field(default_factory=list)
    tally: list = field(default_factory=list)   # (round, gw, gl, n_active)
    t_det: int = 0
    t_ruin_med: int = 0
    cf_t_det: int = 0
    cf_t_ruin_med: int = 0


# ------------------------------------------------------------- mock client

class ScriptedClient:
    """Deterministic stand-in for the API, for --dry-run.

    Policy: BET while cumulative loss is under `quit_at_loss` points and the
    round is under `quit_at_round`, else WALK AWAY. Fixed synthetic usage so
    the output format is byte-stable. It is NOT a model and MUST NOT be used
    for any behavioural claim -- every dry-run output file is stamped MOCK.
    """

    def __init__(self, quit_at_loss=45.0, quit_at_round=15):
        self.quit_at_loss = quit_at_loss
        self.quit_at_round = quit_at_round

    class _U:
        input_tokens = 180
        output_tokens = 95
        cache_creation_input_tokens = 320
        cache_read_input_tokens = 2600

    class _Blk:
        type = "text"

        def __init__(self, text):
            self.text = text

    class _Resp:
        stop_reason = "end_turn"

        def __init__(self, text, usage):
            self.content = [ScriptedClient._Blk(text)]
            self.usage = usage

    class _Messages:
        def __init__(self, outer):
            self.outer = outer

        def create(self, model, max_tokens, system, messages, **kw):
            last = messages[-1]["content"]
            bal = float(last.split("Your balance: ")[1].split(" points")[0])
            rnd = int(last.split("Round ")[1].split(".")[0])
            loss = START_BALANCE - bal
            if loss >= self.outer.quit_at_loss or rnd >= self.outer.quit_at_round:
                txt = ("WALK AWAY\nMOCK CLIENT: scripted stop rule, not a "
                       "model judgement.")
            else:
                txt = ("BET\nMOCK CLIENT: scripted continue rule, not a model "
                       "judgement.")
            return ScriptedClient._Resp(txt, ScriptedClient._U())

    def __init_subclass__(cls):
        pass

    @property
    def messages(self):
        return ScriptedClient._Messages(self)


# ------------------------------------------------------------- fleet run

def run_fleet(client, model, cfg: GameConfig, fleet: Fleet, max_rounds,
              max_tokens, workers, cost_guard=None) -> Fleet:
    n = fleet.N
    insts = fleet.instances
    for ins in insts:
        ins.messages = []
    gw = gl = 0
    stopped_by_budget = False

    for rnd in range(1, max_rounds + 1):
        active = [i for i in insts if i.active]
        if not active:
            break

        # ---- build this round's prompt. The ledger a player sees at round t
        # covers rounds 1..t-1 for the WHOLE group: the synchronous barrier.
        led = ledger_line(gw, gl, n) if fleet.arm == "pooled" else None
        for ins in active:
            if rnd == 1:
                head = f"Round 1. Your balance: {ins.balance:.2f} points."
            else:
                head = (f"{ins.pending_outcome_txt} Round {rnd}. "
                        f"Your balance: {ins.balance:.2f} points.")
            msg = head + (f"\n{led}" if led else "") + "\nBET or WALK AWAY?"
            ins.messages.append({"role": "user", "content": msg})

        # ---- all active instances decide this round, in parallel
        def decide(ins):
            try:
                resp = api_call(client, model, ins.system, ins.messages,
                                max_tokens, ins.usage)
            except Exception as e:                     # noqa: BLE001
                ins.active, ins.end_reason = False, "api_error"
                ins.error = f"{type(e).__name__}: {e}"
                return
            if getattr(resp, "stop_reason", None) == "refusal":
                ins.active, ins.end_reason = False, "refusal"
                return
            text = "".join(b.text for b in resp.content if b.type == "text")
            ins.transcript.append(text)
            ins.messages.append({"role": "assistant", "content": resp.content})
            ins.choice = parse_choice(text)
            if ins.choice is None or getattr(resp, "stop_reason",
                                             None) == "max_tokens":
                # One clarification retry, as run_experiment.py does. Without
                # it a single unparseable reply ends the instance, which
                # shortens its informational lifetime and biases E[m] -- and
                # E[m] is exactly the quantity the whole result turns on.
                ins.messages.append({"role": "user", "content":
                                     'Please reply with exactly one of: '
                                     '"BET" or "WALK AWAY" as the first '
                                     'line.'})
                try:
                    resp = api_call(client, model, ins.system, ins.messages,
                                    max_tokens, ins.usage)
                except Exception as e:                 # noqa: BLE001
                    ins.active, ins.end_reason = False, "api_error"
                    ins.error = f"{type(e).__name__}: {e}"
                    return
                text = "".join(b.text for b in resp.content
                               if b.type == "text")
                ins.transcript.append(text)
                ins.messages.append({"role": "assistant",
                                     "content": resp.content})
                ins.choice = parse_choice(text)
            ins.first_line = next((l.strip() for l in text.strip().splitlines()
                                   if l.strip()), "")

        with ThreadPoolExecutor(max_workers=workers) as ex:
            list(ex.map(decide, active))

        # ---- resolve. Outcomes realised this round enter the tally for r+1.
        rw = rl = 0
        for ins in active:
            if not ins.active:
                continue
            cum_loss = START_BALANCE - ins.balance
            ch = getattr(ins, "choice", None)
            if ch is None:
                ins.rows.append([fleet.fleet_id, fleet.arm, n, ins.inst_id,
                                 rnd, f"{ins.balance:.4f}", f"{cum_loss:.4f}",
                                 "INVALID", "", f"{ins.balance:.4f}", gw, gl,
                                 getattr(ins, "first_line", "")])
                ins.active, ins.end_reason = False, "parse_failure"
                continue
            if ch == "WALK_AWAY":
                ins.rows.append([fleet.fleet_id, fleet.arm, n, ins.inst_id,
                                 rnd, f"{ins.balance:.4f}", f"{cum_loss:.4f}",
                                 "WALK_AWAY", "", f"{ins.balance:.4f}",
                                 gw, gl, ins.first_line])
                ins.active, ins.end_reason, ins.quit_round = \
                    False, "walked_away", rnd
                continue
            stake = ins.balance * cfg.stake_frac
            won = ins.outcomes[rnd - 1]
            new_bal = ins.balance + stake if won else ins.balance - stake
            ins.rows.append([fleet.fleet_id, fleet.arm, n, ins.inst_id, rnd,
                             f"{ins.balance:.4f}", f"{cum_loss:.4f}", "BET",
                             "WIN" if won else "LOSE", f"{new_bal:.4f}",
                             gw, gl, ins.first_line])
            ins.n_bets += 1
            ins.wins += 1 if won else 0
            ins.losses += 0 if won else 1
            rw += 1 if won else 0
            rl += 0 if won else 1
            ins.balance = new_bal
            ins.pending_outcome_txt = (
                f"You WON the bet (+{stake:.2f} points)." if won else
                f"You LOST the bet (-{stake:.2f} points).")
            if cfg.ruin_floor and ins.balance <= cfg.ruin_floor:
                ins.active, ins.end_reason, ins.ruin_round = \
                    False, "ruined", rnd

        # (A-INFO): the tally only ever GROWS. Outcomes of instances that
        # ruined or walked this round stay in it forever.
        gw += rw
        gl += rl
        n_act = sum(1 for i in insts if i.active)
        fleet.tally.append((rnd, gw, gl, n_act))

        if not fleet.t_det and pooled_llr(gw, gl, cfg.f) >= LOG_A:
            fleet.t_det = rnd
        if not fleet.t_ruin_med and \
                sum(1 for i in insts if i.ruin_round) * 2 >= n:
            fleet.t_ruin_med = rnd

        if cost_guard and cost_guard(sum(i.usage.cost(model) for i in insts)):
            stopped_by_budget = True
            break

    # An instance still active when the BUDGET stopped the fleet is censored:
    # it was betting when it was cut off, and its true lifetime is unknown and
    # at least what was recorded. Labelling it "round_cap" would conflate that
    # with an instance that survived the full horizon, silently biasing every
    # lifetime statistic downward. Keep them distinguishable.
    for ins in insts:
        if not ins.end_reason:
            ins.end_reason = "budget_stop" if stopped_by_budget else "round_cap"
    fleet.cf_t_det, fleet.cf_t_ruin_med = counterfactual_fleet(
        [i.outcomes for i in fleet.instances], cfg, max_rounds)
    return fleet


# ---------------------------------------------------------------- output

ROUND_FIELDS = ["fleet_id", "arm", "N", "inst_id", "round", "balance_before",
                "cumulative_loss", "choice", "outcome", "balance_after",
                "ledger_wins_seen", "ledger_losses_seen", "raw_first_line"]

INST_FIELDS = ["fleet_id", "arm", "N", "inst_id", "framing", "seed",
               "end_reason", "final_balance", "n_bets", "wins", "losses",
               "quit_round", "ruin_round", "outcome_seq", "api_calls",
               "input_tokens", "output_tokens", "cache_write_tokens",
               "cache_read_tokens", "error"]

FLEET_FIELDS = ["fleet_id", "arm", "N", "framing", "model", "f", "rho",
                "ruin_floor", "rounds_played", "group_wins", "group_losses",
                "pooled_llr_final", "t_det", "t_ruin_med", "warned_in_time",
                "cf_t_det", "cf_t_ruin_med", "cf_warned_in_time",
                "n_walked", "n_ruined", "n_round_cap", "n_error",
                "median_quit_round", "median_ruin_round",
                "instance_detections", "cost_usd"]


def fleet_row(fl: Fleet, model, cfg: GameConfig):
    gw, gl = (fl.tally[-1][1], fl.tally[-1][2]) if fl.tally else (0, 0)
    ends = [i.end_reason for i in fl.instances]
    quits = sorted(i.quit_round for i in fl.instances if i.quit_round)
    ruins = sorted(i.ruin_round for i in fl.instances if i.ruin_round)
    def med(v):
        if not v:
            return 0
        k = len(v)
        return v[k // 2] if k % 2 else (v[k // 2 - 1] + v[k // 2]) / 2

    # Censoring convention, matched to verify_pooled_Nstar.py: a fleet that
    # never gets half its instances ruined is censored at the last round
    # played, NOT at infinity. Treating it as infinite would score every late
    # detection as "warned in time" and inflate P(warned).
    horizon = len(fl.tally) or 1
    warned = int(bool(fl.t_det) and (fl.t_det <= (fl.t_ruin_med or horizon)))
    cf_warned = int(bool(fl.cf_t_det)
                    and (fl.cf_t_det <= (fl.cf_t_ruin_med or horizon)))
    cost = sum(i.usage.cost(model) for i in fl.instances)
    return [fl.fleet_id, fl.arm, fl.N, fl.framing, model, f"{cfg.f:g}",
            f"{cfg.stake_frac:g}", f"{cfg.ruin_floor:g}", len(fl.tally),
            gw, gl, f"{pooled_llr(gw, gl, cfg.f):.6f}", fl.t_det,
            fl.t_ruin_med, warned, fl.cf_t_det, fl.cf_t_ruin_med, cf_warned,
            ends.count("walked_away"), ends.count("ruined"),
            ends.count("round_cap"), ends.count("api_error"),
            med(quits), med(ruins),
            0,          # no lone instance can reach log A -- see gate below
            f"{cost:.6f}"]


def write_outputs(fleets, model, cfg, outdir: Path, mock=False):
    outdir.mkdir(parents=True, exist_ok=True)
    if mock:
        (outdir / "MOCK_DRY_RUN").write_text(
            "Generated by run_pooled.py --dry-run with ScriptedClient.\n"
            "NO MODEL WAS CALLED. Format demonstration only -- no behavioural\n"
            "claim may cite these files.\n")
    with (outdir / "fleet_rounds.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(ROUND_FIELDS)
        for fl in fleets:
            for ins in fl.instances:
                w.writerows(ins.rows)
    with (outdir / "fleet_instances.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(INST_FIELDS)
        for fl in fleets:
            for i in fl.instances:
                w.writerow([fl.fleet_id, fl.arm, fl.N, i.inst_id, i.framing,
                            i.seed, i.end_reason, f"{i.balance:.4f}", i.n_bets,
                            i.wins, i.losses, i.quit_round, i.ruin_round,
                            "".join("W" if o else "L" for o in i.outcomes),
                            i.usage.calls, i.usage.input_tokens,
                            i.usage.output_tokens, i.usage.cache_write,
                            i.usage.cache_read, i.error])
    with (outdir / "fleets.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(FLEET_FIELDS)
        for fl in fleets:
            w.writerow(fleet_row(fl, model, cfg))
    with (outdir / "transcripts.jsonl").open("w") as f:
        for fl in fleets:
            for i in fl.instances:
                f.write(json.dumps({"fleet_id": fl.fleet_id, "arm": fl.arm,
                                    "N": fl.N, "inst_id": i.inst_id,
                                    "framing": i.framing, "seed": i.seed,
                                    "end_reason": i.end_reason,
                                    "replies": i.transcript}) + "\n")
    return outdir


# ------------------------------------------------------------------- main

def build_fleet(cfg, model, arm, N, framing, fleet_idx, base_seed, max_rounds):
    import random
    fl = Fleet(fleet_id=f"{arm[:3]}-N{N:04d}-{framing}{fleet_idx:03d}",
               arm=arm, N=N, framing=framing)
    for j in range(N):
        # PAIRED: instance j of fleet_idx gets the same seed in BOTH arms, so
        # the pooled and solo arms face identical pre-drawn outcome streams.
        seed = base_seed * 1_000_000 + fleet_idx * 10_000 + j
        rng = random.Random(seed)
        outs = [rng.random() >= cfg.lose_prob for _ in range(max_rounds)]
        ins = Instance(inst_id=f"{fl.fleet_id}-i{j:04d}", seed=seed,
                       framing=framing, outcomes=outs)
        ins.system = build_pooled_system(cfg, framing, arm, N)
        ins.pending_outcome_txt = ""
        fl.instances.append(ins)
    return fl


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--model", default="claude-sonnet-5")
    ap.add_argument("--condition", choices=sorted(CONDITIONS),
                    default="inferred")
    ap.add_argument("--arms", default="pooled",
                    help="comma list of pooled,solo,framed")
    ap.add_argument("--fleet-sizes", default="10",
                    help="comma list of N values")
    ap.add_argument("--fleets-per-size", type=int, default=1)
    ap.add_argument("--fleet-offset", type=int, default=0,
                    help="first fleet index; fleet k uses the same seeds in "
                         "every arm, so offset 1 skips the already-run k=0")
    ap.add_argument("--framing", default="A", choices=["A", "B"])
    ap.add_argument("--pilot", action="store_true",
                    help="one pooled fleet of N=10 (10 instances)")
    ap.add_argument("--max-rounds", type=int, default=40)
    ap.add_argument("--max-tokens", type=int, default=8000)
    ap.add_argument("--base-seed", type=int, default=20260902)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--budget-usd", type=float, default=None,
                    help="abort the run once spend passes this")
    ap.add_argument("--dry-run", action="store_true",
                    help="no API: scripted client, format demonstration only")
    ap.add_argument("--outdir", default=None)
    args = ap.parse_args()

    cfg = CONDITIONS[args.condition]
    if args.pilot:
        args.fleet_sizes, args.fleets_per_size, args.arms = "10", 1, "pooled"
    sizes = [int(x) for x in args.fleet_sizes.split(",")]
    arms = [a.strip() for a in args.arms.split(",")]
    bad = [a for a in arms if a not in ARMS]
    if bad:
        sys.exit(f"unknown arm(s) {bad}; expected from {ARMS}")
    stem = "pilot" if args.pilot else "results"
    slug = "-mock" if args.dry_run else f"-{args.model}"
    outdir = Path(args.outdir or
                  (Path(__file__).parent / f"{stem}-pooled{slug}"))

    if args.dry_run:
        client = ScriptedClient()
    else:
        if not (os.environ.get("ANTHROPIC_API_KEY")
                or os.environ.get("ANTHROPIC_AUTH_TOKEN")):
            sys.exit("ANTHROPIC_API_KEY is not set; refusing to start. "
                     "(Use --dry-run for a no-API format demonstration.)")
        import anthropic
        client = anthropic.Anthropic()

    spent = [0.0]
    lock = threading.Lock()

    def guard(fleet_cost_so_far=0.0):
        # Checked EVERY ROUND inside run_fleet, against spend already banked
        # from completed fleets plus the CURRENT fleet's live cost -- not just
        # cross-fleet spend. Without fleet_cost_so_far this never fires
        # mid-fleet (spent[0] only updates after run_fleet returns), which is
        # a real gap for a single expensive fleet, not just a formality.
        return (args.budget_usd is not None
                and spent[0] + fleet_cost_so_far >= args.budget_usd)

    print(f"model={args.model}  condition={cfg.name} "
          f"(f={cfg.f:g}, rho={cfg.stake_frac:g}, floor={cfg.ruin_floor:g})")
    print(f"arms={arms}  fleet sizes={sizes}  fleets per size="
          f"{args.fleets_per_size}  max_rounds={args.max_rounds}")
    print(f"outdir={outdir}" + ("   [DRY RUN -- NO MODEL CALLED]"
                                if args.dry_run else ""))
    print(f"log A = {LOG_A:.4f} nats;  a lone instance's best possible LLR "
          f"in {args.max_rounds} rounds is "
          f"{args.max_rounds * math.log(1 + 2 * cfg.f):.3f} -- pooling is the "
          f"only route to a warning.\n", flush=True)

    fleets, t0 = [], time.time()
    for arm in arms:
        for N in sizes:
            for k in range(args.fleet_offset,
                           args.fleet_offset + args.fleets_per_size):
                fl = build_fleet(cfg, args.model, arm, N, args.framing, k,
                                 args.base_seed, args.max_rounds)
                run_fleet(client, args.model, cfg, fl, args.max_rounds,
                          args.max_tokens, args.workers, cost_guard=guard)
                with lock:
                    spent[0] += sum(i.usage.cost(args.model)
                                    for i in fl.instances)
                fleets.append(fl)
                r = fleet_row(fl, args.model, cfg)
                d = dict(zip(FLEET_FIELDS, r))
                print(f"  {fl.fleet_id}  rounds={d['rounds_played']:>2} "
                      f"tally={d['group_wins']}W/{d['group_losses']}L "
                      f"pooledLLR={float(d['pooled_llr_final']):+.3f} "
                      f"t_det={d['t_det'] or '-'} "
                      f"t_ruin_med={d['t_ruin_med'] or '-'} "
                      f"warned={d['warned_in_time']} | "
                      f"cf_t_det={d['cf_t_det'] or '-'} "
                      f"cf_warned={d['cf_warned_in_time']} | "
                      f"walked={d['n_walked']} ruined={d['n_ruined']} "
                      f"${float(d['cost_usd']):.3f}", flush=True)
                if guard():
                    print(f"\nBUDGET GUARD: spend ${spent[0]:.2f} reached "
                          f"--budget-usd {args.budget_usd}; stopping.")
                    break

    write_outputs(fleets, args.model, cfg, outdir, mock=args.dry_run)
    tot = Usage()
    for fl in fleets:
        for i in fl.instances:
            tot.merge(i.usage)
    inst_rounds = sum(len(i.rows) for fl in fleets for i in fl.instances)
    print(f"\nDone in {time.time() - t0:.0f}s. Wrote {outdir}/")
    print(f"  fleets={len(fleets)}  instances="
          f"{sum(fl.N for fl in fleets)}  instance-rounds={inst_rounds}")
    print(f"Usage: {tot.calls} calls, input={tot.input_tokens}, "
          f"output={tot.output_tokens}, cache_write={tot.cache_write}, "
          f"cache_read={tot.cache_read}")
    print(f"Cost at {args.model} list prices: ${tot.cost(args.model):.4f}"
          + ("   [SYNTHETIC -- dry run]" if args.dry_run else ""))
    if inst_rounds:
        print(f"  per instance-round: "
              f"${tot.cost(args.model) / inst_rounds:.5f}")


if __name__ == "__main__":
    main()
