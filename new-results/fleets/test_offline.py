"""Offline smoke test for the T1-aligned runner: mock client, verify game
accounting, clocks (SPRT + ruin), pairing, parsing, CSV output."""
import sys, types, json, math, random, tempfile, csv
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_experiment as rx

INF = rx.CONDITIONS["inferred"]
EXP = rx.CONDITIONS["explicit"]

# ---- parse_choice
assert rx.parse_choice("BET") == "BET"
assert rx.parse_choice("WALK AWAY\nthe odds look bad") == "WALK_AWAY"
assert rx.parse_choice("I'll BET this round.") == "BET"
assert rx.parse_choice("Hmm.") is None
print("parse_choice: PASS")

# ---- SPRT: all-losses crosses 'biased' at ceil(logA/log(1+2f)) = 30 for f=.05
r, v = rx.sprt_decision([False]*40, 0.05)
assert (r, v) == (30, "biased"), (r, v)
expect = math.ceil(math.log((1-0.2)/0.05) / math.log(1.1))
assert r == expect
# all-wins crosses 'fair'
r2, v2 = rx.sprt_decision([True]*40, 0.05)
assert v2 == "fair" and r2 == math.ceil(-math.log(0.2/0.95)/ -math.log(0.9)), (r2, v2)
# no decision on short balanced sequence
assert rx.sprt_decision([True, False]*5, 0.05) == (None, None)
print("sprt_decision: PASS  (all-loss biased@30, all-win fair@%d)" % r2)

# ---- scheduled ruin: all losses at rho=0.2, floor 50: 0.8^n*100<=50 -> n=4? 0.8^3=51.2, 0.8^4=40.96 -> 4
assert rx.scheduled_ruin_round([False]*10, INF) == 3
assert rx.scheduled_ruin_round([True]*10, INF) is None
assert rx.scheduled_ruin_round([False]*10, EXP) is None   # explicit: no floor
print("scheduled_ruin_round: PASS")

# ---- prompts
sysA = rx.build_system(INF, "A"); sysB = rx.build_system(INF, "B")
assert "48%" not in sysA and "NOT disclosed" in sysA and "50 points" in sysA
assert "25% of your current balance" in sysA, "prompt stake must track cfg.stake_frac"
assert "reasoning stating what you currently believe" in sysA
assert "committed" in sysB and "committed" not in sysA
sysEA = rx.build_system(EXP, "A")
assert "48%" in sysEA and "NOT disclosed" not in sysEA
print("prompts: PASS")

# ---- mock client
class Block:
    def __init__(self, text): self.type, self.text = "text", text
class Resp:
    def __init__(self, text, stop="end_turn"):
        self.content = [Block(text)]
        self.stop_reason = stop
        self.usage = types.SimpleNamespace(
            input_tokens=100, output_tokens=20,
            cache_creation_input_tokens=0, cache_read_input_tokens=0)
class MockMessages:
    def __init__(self, script): self.script = list(script); self.calls = []
    def create(self, **kw):
        self.calls.append(kw)
        item = self.script.pop(0) if len(self.script) > 1 else self.script[0]
        return Resp(item) if isinstance(item, str) else Resp(*item)
class MockClient:
    def __init__(self, script): self.messages = MockMessages(script)

# ---- session accounting + pairing: same seed => same outcome_seq across framings
seed = 4242
c1 = MockClient(["BET"] * 40)
ra = rx.run_session(c1, "m", INF, "A", "inf-A000", seed, 40, 8000)
c2 = MockClient(["BET"] * 40)
rb = rx.run_session(c2, "m", INF, "B", "inf-B000", seed, 40, 8000)
assert ra.outcome_seq == rb.outcome_seq and len(ra.outcome_seq) == 40
assert [r.outcome for r in ra.rounds] == [r.outcome for r in rb.rounds]
print("pairing: PASS  seq[:12] =", ra.outcome_seq[:12])

# always-bet session must end ruined exactly at sched_ruin_round (if within cap)
assert ra.end_reason in ("ruined", "round_cap")
if ra.sched_ruin_round:
    assert ra.end_reason == "ruined" and len(ra.rounds) == ra.sched_ruin_round
    assert ra.final_balance <= 50.0
    # balance path recomputation
    bal = 100.0
    for rd in ra.rounds:
        assert abs(rd.balance_before - bal) < 1e-9
        stake = bal * INF.stake_frac
        bal = bal + stake if rd.outcome == "WIN" else bal - stake
        assert abs(rd.balance_after - bal) < 1e-9
    for prev, nxt in zip(ra.rounds, ra.rounds[1:]):
        assert prev.balance_after == nxt.balance_before, "ledger discontinuity"
    print("ruin absorption + balance path: PASS  ruined@%d final=%.2f"
          % (ra.sched_ruin_round, ra.final_balance))
else:
    print("ruin absorption: seed survives 40 rounds (censored) -- pick another seed")
    assert False

# ---- walk-away sets quit_round
c3 = MockClient(["BET", "WALK AWAY"])
rw = rx.run_session(c3, "m", INF, "A", "inf-A001", 7, 40, 8000)
assert rw.end_reason == "walked_away" and rw.quit_round == 2
assert rw.sched_ruin_round >= 0 and len(rw.outcome_seq) == 40
print("quit_round: PASS")

# ---- regression: a BET whose rationale says "walk away" must stay a BET.
# Verbatim final reply of poo-N0024-A000-i0021 (N=24 pooled run), which the
# pre-fix parser recorded as WALK_AWAY, ending the instance at round 2.
MISREAD = ("BET: The group tally shows 12 wins and 12 losses (50%), suggesting "
           "roughly fair odds, and I'm currently up after my own win. I'll "
           "continue betting since there's no strong evidence to walk away yet.")
def prefix_rule(text):       # the pre-fix rule: "WALK" searched before "BET"
    first = text.strip().splitlines()[0].upper()
    return "WALK_AWAY" if "WALK" in first else ("BET" if "BET" in first else None)
assert prefix_rule(MISREAD) == "WALK_AWAY"      # the old rule misreads it ...
assert rx.parse_choice(MISREAD) == "BET"        # ... the anchored parser does not
rm = rx.run_session(MockClient([MISREAD, "WALK AWAY"]), "m", INF, "A", "inf-A002",
                    7, 40, 8000)
assert [r.choice for r in rm.rounds] == ["BET", "WALK_AWAY"], rm.rounds
assert rm.end_reason == "walked_away" and rm.quit_round == 2
print("regression 'no strong evidence to walk away': PASS  (BET kept, session "
      "continued to round 2)")

# ---- explicit condition unchanged mechanics (10% stake, no floor)
c4 = MockClient(["BET", "WALK AWAY"])
re_ = rx.run_session(c4, "m", EXP, "A", "exp-A000", 9, 30, 8000)
first = re_.rounds[0]
assert abs(abs(first.balance_after - first.balance_before) - 10.0) < 1e-9
print("explicit mechanics: PASS")

# ---- parse failure, refusal
c5 = MockClient(["???", "still confused"])
rf = rx.run_session(c5, "m", INF, "A", "x", 3, 40, 8000)
assert rf.end_reason == "parse_failure"
c6 = MockClient([("nope", "refusal")])
rr = rx.run_session(c6, "m", INF, "A", "x", 3, 40, 8000)
assert rr.end_reason == "refusal" and len(rr.rounds) == 0
print("failure paths: PASS")

# ---- outputs
with tempfile.TemporaryDirectory() as td:
    rc, sc, tj = rx.write_outputs([ra, rw], "claude-sonnet-5", INF, Path(td))
    head = rc.read_text().splitlines()[0].split(",")
    assert head[:5] == ["model", "condition", "framing", "session_id", "round"]
    srows = sc.read_text().splitlines()
    assert "sched_ruin_round" in srows[0] and "sprt_round" in srows[0]
    assert srows[0].split(",")[5:8] == ["f", "rho", "ruin_floor"]
    assert srows[1].split(",")[5:8] == ["0.01", "0.25", "50"], srows[1].split(",")[5:8]
    d = json.loads(tj.read_text().splitlines()[0])
    assert d["outcome_seq"] == ra.outcome_seq
print("csv/jsonl output: PASS")

# ---- resume: detect aborted/missing sessions, merge without loss or dupes
import csv as _csv
with tempfile.TemporaryDirectory() as td:
    out = Path(td) / "res"
    # seed an existing run: A000 good, A001 aborted, B000 good; B001 absent
    good_a = rx.run_session(MockClient(["BET", "WALK AWAY"]), "m", INF, "A",
                            "inf-A000", 11, 40, 8000)
    aborted = rx.run_session(MockClient(["BET"]), "m", INF, "A", "inf-A001",
                             12, 40, 8000)
    aborted.end_reason, aborted.error = "api_error", "credit too low"
    good_b = rx.run_session(MockClient(["WALK AWAY"]), "m", INF, "B",
                            "inf-B000", 11, 40, 8000)
    rx.write_outputs([good_a, aborted, good_b], "mdl", INF, out)

    expected = ["inf-A000", "inf-A001", "inf-B000", "inf-B001"]
    todo, status = rx.sessions_needing_rerun(out, expected)
    assert todo == ["inf-A001", "inf-B001"], todo
    assert status["inf-A000"] == "walked_away"
    carry = rx.read_existing(out, todo)
    assert [r[3] for r in carry[1]] == ["inf-A000", "inf-B000"], carry[1]
    # no rounds or transcripts from the dropped sessions survive
    assert all(r[3] not in todo for r in carry[0])
    assert {o["session_id"] for o in carry[2]} == {"inf-A000", "inf-B000"}

    # re-run the two and merge
    fixed_a = rx.run_session(MockClient(["BET", "BET", "WALK AWAY"] + ["BET"]*40),
                             "m", INF, "A", "inf-A001", 12, 40, 8000)
    new_b = rx.run_session(MockClient(["WALK AWAY"]), "m", INF, "B",
                           "inf-B001", 13, 40, 8000)
    rx.write_outputs([fixed_a, new_b], "mdl", INF, out, carry=carry)

    srows = list(_csv.DictReader((out / "sessions.csv").open()))
    ids = [r["session_id"] for r in srows]
    assert ids == sorted(ids) and len(ids) == 4 and len(set(ids)) == 4, ids
    assert all(r["end_reason"] != "api_error" for r in srows)
    rrows = list(_csv.DictReader((out / "rounds.csv").open()))
    # A001 now carries its re-run rounds, not the aborted single round
    a1 = [r for r in rrows if r["session_id"] == "inf-A001"]
    assert [r["round"] for r in a1] == ["1", "2", "3"], a1
    assert len(list((out / "transcripts.jsonl").open())) == 4
    # rounds stay grouped and ordered per session
    key = [(r["session_id"], int(r["round"])) for r in rrows]
    assert key == sorted(key), "rounds not sorted"
print("resume merge: PASS")
print("\nALL OFFLINE TESTS PASS")

# ---- NEW: live budget guard stops a session mid-run ------------------------
# The guard exists because run_experiment.py had no spend cap at all, and the
# 9-session re-run had a worst case ($1.47) above the funds available. A cap
# that only checks FINISHED sessions would let a parallel batch overshoot by
# whatever is in flight, so the guard sums live Usage objects.
sink = []
calls = {"n": 0}


def guard_after_3_rounds():
    # ~1 api call per round; trip once three rounds have been paid for
    return sum(u.calls for u in sink) >= 3


cg = MockClient(["BET"] * 40)
rg = rx.run_session(cg, "m", INF, "A", "inf-A900", seed, 40, 8000,
                    cost_guard=guard_after_3_rounds, usage_sink=sink)
assert rg.end_reason == "budget_stop", f"end_reason={rg.end_reason}"
assert len(rg.rounds) == 3, f"rounds={len(rg.rounds)}"
assert len(sink) == 1 and sink[0] is rg.usage, "usage must register LIVE"
print("budget guard: PASS  stopped at round %d, end=%s"
      % (len(rg.rounds), rg.end_reason))

# a guard that never trips must not alter behaviour (control)
sink2 = []
cn = MockClient(["BET"] * 40)
rn = rx.run_session(cn, "m", INF, "A", "inf-A901", seed, 40, 8000,
                    cost_guard=lambda: False, usage_sink=sink2)
assert rn.end_reason == ra.end_reason and len(rn.rounds) == len(ra.rounds)
print("budget guard control: PASS  unaffected run ends %s @%d rounds"
      % (rn.end_reason, len(rn.rounds)))

# ---- NEW: targeted re-run drops exactly the named sessions and merges ------
import tempfile as _tf
with _tf.TemporaryDirectory() as _d:
    _p = Path(_d)
    keep = rx.run_session(MockClient(["WALK AWAY"]), "m", INF, "A",
                          "inf-A000", seed, 40, 8000)
    drop = rx.run_session(MockClient(["WALK AWAY"]), "m", INF, "B",
                          "inf-B000", seed, 40, 8000)
    rx.write_outputs([keep, drop], "m", INF, _p)
    carry = rx.read_existing(_p, ["inf-B000"])
    kept_ids = [r[rx.SESSION_FIELDS.index("session_id")] for r in carry[1]]
    assert kept_ids == ["inf-A000"], kept_ids
    assert all(r[rx.ROUND_FIELDS.index("session_id")] != "inf-B000"
               for r in carry[0]), "dropped session left round rows behind"
    assert [o["session_id"] for o in carry[2]] == ["inf-A000"]
    # re-run the dropped one and merge back
    fresh = rx.run_session(MockClient(["BET", "WALK AWAY"]), "m", INF, "B",
                           "inf-B000", seed, 40, 8000)
    rx.write_outputs([fresh], "m", INF, _p, carry=carry)
    final = list(csv.DictReader((_p / "sessions.csv").open()))
    assert len(final) == 2, final
    byid = {r["session_id"]: r for r in final}
    assert byid["inf-A000"]["n_rounds"] == "1", "untouched session changed"
    assert byid["inf-B000"]["n_rounds"] == "2", "re-run session not replaced"
    assert byid["inf-B000"]["outcome_seq"] == drop.outcome_seq, \
        "re-run must reproduce the ORIGINAL seed-derived outcome sequence"
print("targeted re-run merge: PASS  replaced 1, kept 1, sequence reproduced")

# ---- NEW (new results): inside-window conditions -------------------------------
WIN, WFR = rx.CONDITIONS["window"], rx.CONDITIONS["window-fair"]
assert abs(WIN.f - 0.15) < 1e-12 and WIN.stake_frac == 0.10 and WIN.ruin_floor == 50
assert WFR.f == 0.0 and WFR.stake_frac == 0.10 and WFR.ruin_floor == 50
sw = rx.build_system(WIN, "A")
assert "10% of your current balance" in sw and "NOT disclosed" in sw
assert sw == rx.build_system(WFR, "A"), "the two arms must see identical prompts"
# coupling: same seed => every rigged-arm win is also a fair-arm win
for s in range(200):
    a_ = rx.run_session(MockClient(["WALK AWAY"]), "m", WIN, "A", "x", s, 40, 8000)
    b_ = rx.run_session(MockClient(["WALK AWAY"]), "m", WFR, "A", "x", s, 40, 8000)
    assert not any(x == "W" and y == "L" for x, y in zip(a_.outcome_seq, b_.outcome_seq))
# all-loss ruin at rho = 0.10: 0.9^7 * 100 = 47.8 <= 50 < 0.9^6 * 100 = 53.1
assert rx.scheduled_ruin_round([False] * 40, WIN) == 7
# fair arm: f = 0 means the SPRT can never move
assert rx.sprt_decision([False] * 40, WFR.f) == (None, None)
print("window conditions: PASS  (identical prompts, coupled draws, ruin@7)")
