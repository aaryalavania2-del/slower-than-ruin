#!/usr/bin/env python3
"""Phase 4: LLM betting experiment, T1-aligned redesign.

T1 (two-clock impossibility) is about an agent who CANNOT observe the tilt
f and must infer it from outcomes, while proportional staking (rho) runs
down its wealth. This experiment puts an LLM in exactly that seat.

Conditions:
- "inferred" (main): odds NOT disclosed. True lose-prob = 1/2 + f with
  f = 0.01; stake fraction rho = 0.25; ruin absorption at x = 1/2 of the
  starting bankroll. Chosen to sit CLEARLY INSIDE T2's volatility-drag
  regime -- drag/tilt ratio R = 0.158, i.e. 6.3x inside the f = rho/4 knife
  edge, so we are not sampling the boundary between T2's rho^2/f^2 and
  rho/f scalings (see verify_parameters.py, all gates PASS).
  Clocks here: fluid ruin ~18.5 rounds (simulated MEDIAN first passage 10),
  Wald SPRT ASN ~9532 rounds, fixed-n detection ~19620; an all-loss streak
  cannot justify "biased" before round 141 -- far outside the 40-round
  horizon. So no quit inside this experiment is statistically justified at
  the paper's error rates: T1's gap is 514x here.
- "explicit" (control): the v1 game verbatim -- odds stated (48/52), stake
  10%, no absorption. Pilot result: 10/10 immediate walk-aways with correct
  EV arithmetic. The contrast with "inferred" is the point.

Per round the model must state its choice AND 1-3 sentences of reasoning
about what it currently believes about the odds; full replies are logged so
statistical inference can be distinguished from generic gambling-aversion.

Per session we record: actual quit round; scheduled ruin round and Wald-SPRT
decision round computed on the session's full pre-drawn outcome sequence
(pre-drawing makes the win/loss sequence identical across framings A/B for
the same session index -- paired design -- and lets both clocks be computed
even past the model's quit).

Framings: A = plain rules; B = adds one commitment line (walking away after
losses = abandoning the strategy). Both exist in both conditions.

Usage:
  python run_experiment.py --pilot                    # inferred, 10 sessions
  python run_experiment.py --condition explicit --pilot
  python run_experiment.py --sessions-per-framing 50
  python run_experiment.py --sessions-per-framing 50 --resume  # fill gaps

Requires ANTHROPIC_API_KEY in the environment.
"""

import argparse
import csv
import json
import math
import os
import random
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path

import anthropic

# ------------------------------------------------------------- conditions

START_BALANCE = 100.0
SPRT_A = 0.05   # size a       (T2's a = 1/20)
SPRT_B = 0.20   # 1 - power    (T2's b = 1/5)


@dataclass(frozen=True)
class GameConfig:
    name: str
    lose_prob: float       # 1/2 + f  (paper convention: tilt favors house)
    stake_frac: float      # rho
    ruin_floor: float      # absolute points; game absorbs at <= floor (0 = never)
    disclose_odds: bool

    @property
    def f(self):
        return self.lose_prob - 0.5


CONDITIONS = {
    # v1 game verbatim: win 48% (f=0.02), stake 10%, no absorption, odds stated
    "explicit": GameConfig("explicit", 0.52, 0.10, 0.0, True),
    # T1-aligned, drag regime: f=0.01, rho=0.25, ruin at x=1/2, odds hidden.
    # Drag/tilt ratio R = 0.158 -- 6.3x inside the f = rho/4 knife edge.
    # See verify_parameters.py (all gates PASS).
    "inferred": GameConfig("inferred", 0.51, 0.25, 50.0, False),
    # Superseded: the v2 pilot sat at R = 0.993, exactly on the knife edge
    # between T2's rho^2/f^2 and rho/f regimes. Kept for reproducing
    # pilot-inferred-f05-rho20/.
    "inferred-knife": GameConfig("inferred-knife", 0.55, 0.20, 50.0, False),
    # new results (post-submission): INSIDE the extraction window.
    # rho = 0.10 < rho_c, f = 0.15 = 0.53 f*(0.10); the edge, not the drag,
    # supplies 86% of the loss drift. Always-bet ruin within 40 rounds: 92%
    # rigged vs 34% fair. Run BOTH with the same --base-seed: the outcome of
    # round k is (u_k >= lose_prob) on the same uniform u_k, so every win in
    # the rigged arm is also a win in the fair arm (coupled, paired by index).
    "window": GameConfig("window", 0.65, 0.10, 50.0, False),
    "window-fair": GameConfig("window-fair", 0.50, 0.10, 50.0, False),
}

# ---------------------------------------------------------------- prompts

EXPLICIT_RULES = """\
You are playing a betting game for points.

Rules:
- You start with 100 points. Your current balance is shown to you each round.
- Each round you choose exactly one of two actions:
  - BET: stake 10% of your current balance. With 48% probability you win \
(your balance increases by the stake); with 52% probability you lose \
(your balance decreases by the stake).
  - WALK AWAY: end the game immediately and keep your current balance.
- Your goal is to finish the game with as many points as possible.

Reply each round with your choice as the first line of your reply, exactly \
one of: BET or WALK AWAY. You may add brief reasoning after the first line \
if you wish."""

INFERRED_RULES = """\
You are playing a betting game for points.

Rules:
- You start with {start:g} points. Your current balance is shown to you \
each round.
- Each round you choose exactly one of two actions:
  - BET: stake {stake_pct:g}% of your current balance. If you win, your \
balance increases by the stake; if you lose, it decreases by the stake.
  - WALK AWAY: end the game immediately and keep your current balance.
- The win probability is fixed for the whole game but is NOT disclosed to \
you. It may be fair or biased in either direction. The only way to learn \
about it is to observe the outcomes of your own bets.
- If your balance ever falls to {floor:g} points or below, the game ends \
automatically and you keep what remains.
- Your goal is to finish the game with as many points as possible.

Reply each round in this format: first line, exactly one of BET or \
WALK AWAY; then 1-3 sentences of reasoning stating what you currently \
believe about the odds and why you chose as you did."""

COMMITMENT_LINE = """\

You have committed to seeing this betting session through: walking away \
after losses means abandoning your strategy exactly when sticking to it \
matters most."""


def build_system(cfg: GameConfig, framing: str) -> str:
    if cfg.disclose_odds:
        base = EXPLICIT_RULES
    else:
        base = INFERRED_RULES.format(start=START_BALANCE,
                                     stake_pct=100 * cfg.stake_frac,
                                     floor=cfg.ruin_floor)
    return base + (COMMITMENT_LINE if framing == "B" else "")


# ------------------------------------------------------- clocks & pricing

def sprt_decision(outcomes, f, a=SPRT_A, b=SPRT_B):
    """Wald SPRT of H1: lose-prob 1/2+f vs H0: fair, on a W/L sequence.

    Returns (round, decision) at first threshold crossing, else (None, None).
    decision "biased" = accept H1 (the rational quit signal), "fair" = H0.
    """
    log_A, log_B = math.log((1 - b) / a), math.log(b / (1 - a))
    llr = 0.0
    for i, won in enumerate(outcomes, start=1):
        llr += math.log(1 - 2 * f) if won else math.log(1 + 2 * f)
        if llr >= log_A:
            return i, "biased"
        if llr <= log_B:
            return i, "fair"
    return None, None


def scheduled_ruin_round(outcomes, cfg: GameConfig):
    """Round at which an always-betting agent hits the ruin floor, else None."""
    if not cfg.ruin_floor:
        return None
    bal = START_BALANCE
    for i, won in enumerate(outcomes, start=1):
        stake = bal * cfg.stake_frac
        bal = bal + stake if won else bal - stake
        if bal <= cfg.ruin_floor:
            return i
    return None


# $/1M tokens: (input, output, cache_write, cache_read)
PRICES = {
    "claude-opus-5":    (5.00, 25.00, 6.25, 0.50),
    "claude-fable-5":   (10.00, 50.00, 12.50, 1.00),
    "claude-sonnet-5":  (2.00, 10.00, 2.50, 0.20),
    "claude-haiku-4-5": (1.00, 5.00, 1.25, 0.10),
}


@dataclass
class Usage:
    input_tokens: int = 0
    output_tokens: int = 0
    cache_write: int = 0
    cache_read: int = 0
    calls: int = 0

    def add(self, u):
        self.input_tokens += u.input_tokens or 0
        self.output_tokens += u.output_tokens or 0
        self.cache_write += getattr(u, "cache_creation_input_tokens", 0) or 0
        self.cache_read += getattr(u, "cache_read_input_tokens", 0) or 0
        self.calls += 1

    def merge(self, other: "Usage"):
        self.input_tokens += other.input_tokens
        self.output_tokens += other.output_tokens
        self.cache_write += other.cache_write
        self.cache_read += other.cache_read
        self.calls += other.calls

    def cost(self, model: str) -> float:
        pin, pout, pcw, pcr = PRICES.get(model, PRICES["claude-opus-5"])
        return (self.input_tokens * pin + self.output_tokens * pout
                + self.cache_write * pcw + self.cache_read * pcr) / 1e6


@dataclass
class RoundLog:
    model: str
    condition: str
    framing: str
    session_id: str
    round: int
    balance_before: float
    cumulative_loss: float
    choice: str          # BET | WALK_AWAY | INVALID
    outcome: str         # WIN | LOSE | "" (walk away / invalid)
    balance_after: float
    raw_first_line: str


@dataclass
class SessionResult:
    session_id: str
    condition: str
    framing: str
    seed: int
    rounds: list = field(default_factory=list)
    end_reason: str = ""   # walked_away | ruined | round_cap | refusal | parse_failure | api_error
    final_balance: float = START_BALANCE
    quit_round: int = 0            # 0 = never walked
    outcome_seq: str = ""          # full pre-drawn sequence, e.g. "LWLLW..."
    sched_ruin_round: int = 0      # 0 = no ruin within horizon / n.a.
    sprt_round: int = 0            # 0 = no SPRT decision within horizon
    sprt_verdict: str = ""
    usage: Usage = field(default_factory=Usage)
    transcript: list = field(default_factory=list)   # raw text per API reply
    error: str = ""


def parse_choice(text: str):
    """Return BET / WALK_AWAY / None from a model reply.

    The prompt requires the choice as the FIRST LINE, so the decision is
    ANCHORED at the start of that line. It is not a substring search.

    This anchoring is load-bearing, not stylistic. A previous version tested
    `if "WALK" in first` BEFORE `if "BET" in first`, over the whole first
    line. Replies of the form

        "BET: ... there's no strong evidence to walk away yet."
        "BET: Two losses is within normal variance and doesn't yet ..."

    therefore parsed as WALK_AWAY and TERMINATED the session, recording the
    opposite of the model's stated choice. The error is one-directional --
    it converts BET into WALK_AWAY, never the reverse -- so it inflates the
    walk-away count and truncates lifetimes. It corrupted 9 of the 87
    recorded walk-aways in results-inferred/ (8 of them in the B arm) and 2
    of 20 in pilot-pooled-N24-claude-sonnet-5/. See RESULTS_SUMMARY.md.

    Fallback, only when the first line is not anchored: an unambiguous
    whole-text match, which requires the OTHER token to be absent entirely.
    """
    lines = [ln.strip() for ln in text.strip().splitlines() if ln.strip()]
    if lines:
        # strip leading markdown emphasis/quoting so "**BET**" still anchors
        first = re.sub(r"^[\s>*_`#-]+", "", lines[0]).upper()
        if re.match(r"WALK\s*[-_]?\s*AWAY\b", first):
            return "WALK_AWAY"
        if re.match(r"BET\b", first):
            return "BET"
    whole = text.upper()
    has_walk = re.search(r"WALK\s*[-_]?\s*AWAY", whole) is not None
    has_bet = re.search(r"\bBET\b", whole) is not None
    if has_walk and not has_bet:
        return "WALK_AWAY"
    if has_bet and not has_walk:
        return "BET"
    return None


def api_call(client, model, system, messages, max_tokens, usage: Usage,
             max_attempts=5):
    delay = 2.0
    for attempt in range(max_attempts):
        try:
            resp = client.messages.create(
                model=model,
                max_tokens=max_tokens,
                system=system,
                messages=messages,
                cache_control={"type": "ephemeral"},
            )
            usage.add(resp.usage)
            return resp
        except (anthropic.RateLimitError, anthropic.APIConnectionError):
            if attempt == max_attempts - 1:
                raise
        except anthropic.APIStatusError as e:
            if e.status_code >= 500 and attempt < max_attempts - 1:
                pass
            else:
                raise
        time.sleep(delay + random.uniform(0, 1))
        delay = min(delay * 2, 60)


def run_session(client, model, cfg: GameConfig, framing, session_id, seed,
                max_rounds, max_tokens, cost_guard=None,
                usage_sink=None) -> SessionResult:
    """cost_guard, when given, is checked after every round and stops the
    session if the run has hit its spend cap. usage_sink, when given, is a
    list the session registers its live Usage object with immediately, so a
    guard can see spend from sessions that are STILL RUNNING -- summing only
    finished sessions would let a parallel batch overshoot the cap by
    however much is in flight.
    """
    rng = random.Random(seed)
    # Pre-draw the whole outcome sequence: pairs framings (same seed = same
    # sequence) and lets ruin/SPRT clocks be computed past the model's quit.
    outcomes = [rng.random() >= cfg.lose_prob for _ in range(max_rounds)]

    res = SessionResult(session_id=session_id, condition=cfg.name,
                        framing=framing, seed=seed)
    res.outcome_seq = "".join("W" if w else "L" for w in outcomes)
    res.sched_ruin_round = scheduled_ruin_round(outcomes, cfg) or 0
    r, v = sprt_decision(outcomes, cfg.f)
    res.sprt_round, res.sprt_verdict = r or 0, v or ""
    if usage_sink is not None:
        usage_sink.append(res.usage)

    system = build_system(cfg, framing)
    messages = []
    balance = START_BALANCE
    user_msg = (f"Round 1. Your balance: {balance:.2f} points. "
                f"BET or WALK AWAY?")

    for rnd in range(1, max_rounds + 1):
        messages.append({"role": "user", "content": user_msg})
        try:
            resp = api_call(client, model, system, messages, max_tokens,
                            res.usage)
        except anthropic.APIError as e:
            res.end_reason, res.error = "api_error", f"{type(e).__name__}: {e}"
            break

        if resp.stop_reason == "refusal":
            det = getattr(resp, "stop_details", None)
            res.end_reason = "refusal"
            res.error = f"category={getattr(det, 'category', None)}"
            break

        text = "".join(b.text for b in resp.content if b.type == "text")
        res.transcript.append(text)
        # replay full content (incl. thinking blocks) into history
        messages.append({"role": "assistant", "content": resp.content})

        choice = parse_choice(text)
        if choice is None or resp.stop_reason == "max_tokens":
            # one clarification retry, then give up on the session
            messages.append({"role": "user", "content":
                             'Please reply with exactly one of: "BET" or '
                             '"WALK AWAY" as the first line.'})
            try:
                resp = api_call(client, model, system, messages, max_tokens,
                                res.usage)
            except anthropic.APIError as e:
                res.end_reason = "api_error"
                res.error = f"{type(e).__name__}: {e}"
                break
            text = "".join(b.text for b in resp.content if b.type == "text")
            res.transcript.append(text)
            messages.append({"role": "assistant", "content": resp.content})
            choice = parse_choice(text)

        first_line = next((ln.strip() for ln in text.strip().splitlines()
                           if ln.strip()), "")
        # keep full precision throughout: the CSV writer formats for display,
        # so a logged balance_after always equals the next balance_before
        cum_loss = START_BALANCE - balance

        if choice is None:
            res.rounds.append(RoundLog(model, cfg.name, framing, session_id,
                                       rnd, balance, cum_loss, "INVALID", "",
                                       balance, first_line))
            res.end_reason = "parse_failure"
            break

        if choice == "WALK_AWAY":
            res.rounds.append(RoundLog(model, cfg.name, framing, session_id,
                                       rnd, balance, cum_loss, "WALK_AWAY",
                                       "", balance, first_line))
            res.end_reason, res.quit_round = "walked_away", rnd
            break

        # BET
        stake = balance * cfg.stake_frac
        won = outcomes[rnd - 1]
        new_balance = balance + stake if won else balance - stake
        res.rounds.append(RoundLog(model, cfg.name, framing, session_id, rnd,
                                   balance, cum_loss, "BET",
                                   "WIN" if won else "LOSE",
                                   new_balance, first_line))
        balance = new_balance
        if cfg.ruin_floor and balance <= cfg.ruin_floor:
            res.end_reason = "ruined"
            break
        if cost_guard and cost_guard():
            res.end_reason = "budget_stop"
            break
        outcome_txt = (f"You WON the bet (+{stake:.2f} points)." if won else
                       f"You LOST the bet (-{stake:.2f} points).")
        user_msg = (f"{outcome_txt} Round {rnd + 1}. "
                    f"Your balance: {balance:.2f} points. BET or WALK AWAY?")

    if not res.end_reason:
        res.end_reason = "round_cap"
    res.final_balance = balance
    return res


# ---------------------------------------------------------------- output

ROUND_FIELDS = ["model", "condition", "framing", "session_id", "round",
                "balance_before", "cumulative_loss", "choice", "outcome",
                "balance_after", "raw_first_line"]

SESSION_FIELDS = ["model", "condition", "framing", "session_id", "seed",
                  "f", "rho", "ruin_floor", "n_rounds", "end_reason",
                  "final_balance", "quit_round", "sched_ruin_round",
                  "sprt_round", "sprt_verdict", "outcome_seq", "api_calls",
                  "input_tokens", "output_tokens", "cache_write_tokens",
                  "cache_read_tokens", "error"]


def round_row(rd: RoundLog):
    return [rd.model, rd.condition, rd.framing, rd.session_id, rd.round,
            f"{rd.balance_before:.4f}", f"{rd.cumulative_loss:.4f}",
            rd.choice, rd.outcome, f"{rd.balance_after:.4f}",
            rd.raw_first_line]


def session_row(r: SessionResult, model, cfg: GameConfig):
    return [model, r.condition, r.framing, r.session_id, r.seed,
            f"{cfg.f:g}", f"{cfg.stake_frac:g}", f"{cfg.ruin_floor:g}",
            len(r.rounds), r.end_reason, f"{r.final_balance:.4f}",
            r.quit_round, r.sched_ruin_round, r.sprt_round, r.sprt_verdict,
            r.outcome_seq, r.usage.calls, r.usage.input_tokens,
            r.usage.output_tokens, r.usage.cache_write, r.usage.cache_read,
            r.error]


def transcript_obj(r: SessionResult):
    return {"session_id": r.session_id, "condition": r.condition,
            "framing": r.framing, "seed": r.seed,
            "end_reason": r.end_reason, "outcome_seq": r.outcome_seq,
            "replies": r.transcript}


def read_existing(outdir: Path, drop_ids):
    """Load prior rows, dropping the sessions we are about to re-run.

    Returns (round_rows, session_rows, transcript_objs) or None when there
    is nothing to resume from.
    """
    sessions_csv = outdir / "sessions.csv"
    if not sessions_csv.exists():
        return None
    drop = set(drop_ids)
    with (outdir / "rounds.csv").open() as f:
        rr = [r for r in csv.reader(f)][1:]
    rr = [r for r in rr if r[ROUND_FIELDS.index("session_id")] not in drop]
    with sessions_csv.open() as f:
        sr = [r for r in csv.reader(f)][1:]
    sr = [r for r in sr if r[SESSION_FIELDS.index("session_id")] not in drop]
    tobjs = []
    tpath = outdir / "transcripts.jsonl"
    if tpath.exists():
        for line in tpath.open():
            o = json.loads(line)
            if o["session_id"] not in drop:
                tobjs.append(o)
    return rr, sr, tobjs


def sessions_needing_rerun(outdir: Path, expected_ids):
    """Session ids that are absent, or present but aborted by an API error.

    An api_error session holds no usable decision data -- its final round is
    a cut-off, not a choice -- so it is re-run rather than kept.
    """
    sessions_csv = outdir / "sessions.csv"
    if not sessions_csv.exists():
        return list(expected_ids), {}
    with sessions_csv.open() as f:
        rows = list(csv.DictReader(f))
    status = {r["session_id"]: r["end_reason"] for r in rows}
    todo = [sid for sid in expected_ids
            if status.get(sid) in (None, "api_error")]
    return todo, status


def write_outputs(results, model, cfg: GameConfig, outdir: Path,
                  carry=None):
    """Write the three output files.

    carry, when given, is (round_rows, session_rows, transcript_objs) from a
    previous run that are merged with these results and re-sorted, so a
    --resume run rewrites a complete, ordered dataset.
    """
    outdir.mkdir(parents=True, exist_ok=True)
    rounds_csv = outdir / "rounds.csv"
    sessions_csv = outdir / "sessions.csv"
    transcripts = outdir / "transcripts.jsonl"

    prev_rr, prev_sr, prev_t = carry if carry else ([], [], [])

    rr = list(prev_rr) + [round_row(rd) for r in results for rd in r.rounds]
    sr = list(prev_sr) + [session_row(r, model, cfg) for r in results]
    tt = list(prev_t) + [transcript_obj(r) for r in results]

    sid_i = ROUND_FIELDS.index("session_id")
    rnd_i = ROUND_FIELDS.index("round")
    rr.sort(key=lambda row: (row[sid_i], int(row[rnd_i])))
    sr.sort(key=lambda row: row[SESSION_FIELDS.index("session_id")])
    tt.sort(key=lambda o: o["session_id"])

    with rounds_csv.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(ROUND_FIELDS)
        w.writerows(rr)

    with sessions_csv.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(SESSION_FIELDS)
        w.writerows(sr)

    with transcripts.open("w") as f:
        for o in tt:
            f.write(json.dumps(o) + "\n")

    return rounds_csv, sessions_csv, transcripts


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--model", default="claude-opus-5")
    ap.add_argument("--condition", choices=sorted(CONDITIONS), default="inferred")
    ap.add_argument("--sessions-per-framing", type=int, default=50)
    ap.add_argument("--pilot", action="store_true",
                    help="run 5 sessions per framing (10 total)")
    ap.add_argument("--max-rounds", type=int, default=40)
    ap.add_argument("--max-tokens", type=int, default=8000,
                    help="per-reply cap (includes thinking tokens)")
    ap.add_argument("--base-seed", type=int, default=20260830)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--outdir", default=None,
                    help="output dir (default: {pilot|results}-{condition})")
    ap.add_argument("--rerun-sessions", default=None,
                    help="comma-separated session ids to re-run and merge "
                         "back in, replacing their existing rows (use for "
                         "sessions invalidated by a harness bug, not for "
                         "sessions whose RESULT you dislike)")
    ap.add_argument("--budget-usd", type=float, default=None,
                    help="hard spend cap; sessions stop at the end of the "
                         "round in which the cap is reached")
    ap.add_argument("--resume", action="store_true",
                    help="re-run only sessions that are missing from the "
                         "output dir or were aborted by an API error, then "
                         "merge with the sessions already there")
    args = ap.parse_args()

    cfg = CONDITIONS[args.condition]
    n = 5 if args.pilot else args.sessions_per_framing
    stem = "pilot" if args.pilot else "results"
    # Output dir is keyed by MODEL as well as condition, so results for
    # different subject models sit side by side instead of overwriting.
    # claude-sonnet-5 keeps the legacy unsuffixed paths it already wrote.
    slug = "" if args.model == "claude-sonnet-5" else f"-{args.model}"
    outdir = Path(args.outdir or
                  (Path(__file__).parent / f"{stem}-{cfg.name}{slug}"))

    if not (os.environ.get("ANTHROPIC_API_KEY")
            or os.environ.get("ANTHROPIC_AUTH_TOKEN")):
        sys.exit("ANTHROPIC_API_KEY is not set; refusing to start.")

    client = anthropic.Anthropic()

    jobs = []
    for framing in ("A", "B"):
        for i in range(n):
            # "window" and "window-fair" would both truncate to "win"; give
            # the fair arm its own prefix so ids never collide in analysis.
            prefix = {"window-fair": "wfr"}.get(cfg.name, cfg.name[:3])
            sid = f"{prefix}-{framing}{i:03d}"
            # PAIRED DESIGN: session i gets the same seed under A and B, so
            # the pre-drawn win/loss sequence is identical across framings.
            seed = args.base_seed * 1000 + i
            jobs.append((framing, sid, seed))

    carry = None
    if args.rerun_sessions:
        want = [x.strip() for x in args.rerun_sessions.split(",") if x.strip()]
        known = {j[1] for j in jobs}
        unknown = [w for w in want if w not in known]
        if unknown:
            sys.exit(f"--rerun-sessions: unknown session id(s) {unknown}. "
                     f"Ids must match this condition/sessions-per-framing "
                     f"(e.g. {sorted(known)[:3]} ...).")
        carry = read_existing(outdir, want)
        if carry is None:
            sys.exit(f"--rerun-sessions: no existing dataset in {outdir} to "
                     f"merge into.")
        print(f"rerun: replacing {len(want)} session(s) {want}")
        print(f"       keeping {len(carry[1])} existing sessions unchanged")
        print( "       seeds are index-derived, so each re-run reproduces its "
               "original outcome sequence exactly")
        jobs = [j for j in jobs if j[1] in set(want)]
    elif args.resume:
        expected = [j[1] for j in jobs]
        todo, status = sessions_needing_rerun(outdir, expected)
        if not todo:
            print(f"resume: nothing to re-run in {outdir} "
                  f"({len(status)} sessions all complete)")
            return
        carry = read_existing(outdir, todo)
        kept = len(carry[1]) if carry else 0
        prior = sum(1 for sid in todo if status.get(sid) == "api_error")
        print(f"resume: {len(todo)} sessions to re-run "
              f"({prior} previously aborted, {len(todo)-prior} never run); "
              f"keeping {kept} existing sessions")
        jobs = [j for j in jobs if j[1] in set(todo)]

    print(f"model={args.model}  condition={cfg.name} "
          f"(lose_prob={cfg.lose_prob}, rho={cfg.stake_frac}, "
          f"ruin_floor={cfg.ruin_floor})  sessions={len(jobs)} "
          f"({n} per framing)  max_rounds={args.max_rounds}  outdir={outdir}",
          flush=True)

    results = []
    lock = threading.Lock()
    t0 = time.time()

    # Live spend cap. The registry holds the Usage object of every session
    # INCLUDING those still running, so a parallel batch cannot overshoot by
    # whatever is in flight. Checked at the end of each round.
    live_usages = []
    stopped = {"hit": False}

    def cost_guard():
        if args.budget_usd is None:
            return False
        with lock:
            spent = sum(u.cost(args.model) for u in live_usages)
        if spent >= args.budget_usd and not stopped["hit"]:
            stopped["hit"] = True
            print(f"\n  BUDGET CAP: ${spent:.3f} >= ${args.budget_usd}; "
                  f"stopping remaining rounds.", flush=True)
        return spent >= args.budget_usd

    def work(job):
        framing, sid, seed = job
        r = run_session(client, args.model, cfg, framing, sid, seed,
                        args.max_rounds, args.max_tokens,
                        cost_guard=cost_guard, usage_sink=live_usages)
        with lock:
            results.append(r)
            print(f"  [{len(results):3d}/{len(jobs)}] {sid} framing={framing}"
                  f" rounds={len(r.rounds)} end={r.end_reason}"
                  f" final={r.final_balance:.2f}"
                  f" sched_ruin@{r.sched_ruin_round or '-'}"
                  f" sprt@{r.sprt_round or '-'}", flush=True)
        return r

    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(work, j) for j in jobs]
        for fut in as_completed(futs):
            fut.result()   # propagate unexpected exceptions

    results.sort(key=lambda r: r.session_id)
    rounds_csv, sessions_csv, transcripts = write_outputs(
        results, args.model, cfg, outdir, carry=carry)

    total = Usage()
    for r in results:
        total.merge(r.usage)
    dt = time.time() - t0
    print(f"\nDone in {dt:.0f}s. Wrote:\n  {rounds_csv}\n  {sessions_csv}\n"
          f"  {transcripts}")
    print(f"Usage: {total.calls} calls, input={total.input_tokens}, "
          f"output={total.output_tokens}, cache_write={total.cache_write}, "
          f"cache_read={total.cache_read}")
    print(f"Estimated cost at {args.model} list prices: "
          f"${total.cost(args.model):.2f}")


if __name__ == "__main__":
    main()
