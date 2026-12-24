# Supplementary Material — "Slower Than Ruin"

Every closed-form constant, algebraic identity, and exact-computation claim in the
paper can be reproduced from the scripts below. Python 3.10+.

    pip install sympy networkx numpy matplotlib scipy
    pip install anthropic                        # only for llm-experiment/
    pip install gymnasium stable-baselines3      # only for rl/

No API key is needed to check any number: the `llm-experiment/` analysis scripts
import the harness only to share its constants (the harness imports the `anthropic`
SDK at module scope). A key is needed only to re-run sessions.

## Layout

| Folder | Contents |
|---|---|
| `verification/` | symbolic and Monte Carlo checks; each prints PASS/FAIL per claim |
| `proofs/` | full write-ups: the Theorem 3.1 argument, the Theorem 4.1 derivation, and Theorem 5.1 including the greedy charging argument for part (b) |
| `llm-experiment/` | language-model harness, analysis code, parameter gates, and all session data behind Section 6 |
| `rl/`, `figures/` | Section 6.6 PPO control; Figure 1 |

## Map from paper claims to files

| Paper location | Claim | File |
|---|---|---|
| Thm 3.1(a),(c) | Psi'' = 4L/(1-4f^2); Psi(0) = -C D(rho); D + lambda/2 = -ln(1-rho); rho_c = 0.2228; kappa = 2.981 | verification/verify_theorems.py |
| Thm 3.1(a), proof sketch | full argument: the ruin clock is exact (log drift = -[D(rho) + f lambda(rho)]); Psi is exactly the cross-multiplied clock difference (symbolic residual simplifies to 0); Psi'' > 0 and Psi(0) < 0 give a unique root; rho_c and kappa in closed form; no circular definitions | proofs/T1_STATEMENT.md; verification/test_T1_boundary.py §1 |
| Thm 3.1(a); Sec 3, "The condition is not optional" | f*(rho) root table; (f, rho) = (0.15, 0.05) lies outside the window, so the unconditional statement is false; dense sweep with both clocks recomputed from their definitions; robustness in (a, b, x) | verification/test_T1_boundary.py §2-§5 |
| Thm 3.1(b) | pathwise P(detect before ruin) = 1/2 at 1.265 f*(rho) (per rho: 1.255, 1.273, 1.267), about 27% headroom; ruin wins pathwise at every edge for rho >= rho_c | verification/test_T1_boundary.py §6 |
| Thm 3.1(b) | at rho = 0.2, f = 0.05: fluid ruin clock 17.04 rounds against a Monte Carlo mean of 19.62 and median of 13.00 | verification/test_T2_Nstar_closed_form.py PART 6 |
| Sec 3, "The detector is an oracle" | a fixed-sample two-sided test puts the crossover at f*(0.05) = 0.269, against the SPRT's 0.147 | verification/test_detection_race.py (SPRT value: verification/test_T1_boundary.py §3) |
| Thm 4.1(a), eq.(5)-(6) | C0 = 0.6876 closed form; N* = 514 at (0.01, 0.25); drag-regime expansion | verification/verify_theorems.py |
| Thm 4.1(a), proof sketch | derivation of N*: pooled LLR drift N t D(f) (double sum evaluated symbolically), budget form N* = Ibar/(n_ruin D(f)), closed form, exact C0 = (18 ln 2 - ln 19)/(20 ln 2), no circularity, regime split at f = rho/4 | proofs/DERIVATION_T2.md; verification/test_T2_Nstar_closed_form.py PARTS 1-3 |
| Thm 4.1, proof sketch | Monte Carlo: the pooling step (Wald identity E[Lambda_T] = N D E[T]) holds to 0.47% over N in {5, ..., 80}; the evidence-budget identity holds to 0.24% over five (rho, f) settings | verification/test_T2_Nstar_closed_form.py PARTS 4-5 |
| Thm 4.1(b) | at (f, rho) = (0.01, 0.25): N* = 514 against a root-found N_x = 1458 (x2.84), P(warned in time) = 0.071 at N = 512; factors x1.454 (which boundary), x1.854 (fluid 18.5 vs median ruin 10), x1.238 (E[m] = 8.08) predict N_A = 1716, gated against the pooled LLR; x1.017 and x0.818 telescope to N_C = 1428, within 2.1% of N_x; 11 gates | llm-experiment/verify_pooled_Nstar.py; its saved output at the default seed: llm-experiment/POOLED_NSTAR_MC.txt, llm-experiment/pooled_nstar_mc.json |
| Sec 4, "Which wealth, and which moment" | typical- vs mean-wealth N* ratio spans 1.5 to 52; median/mean ruin time tends to 0.448 | verification/test_T2_Nstar_closed_form.py PART 7 |
| Sec 4, "The gap is not a constant" | 1.35x at the knife edge (rho = 0.2, f = 0.05), reproduced by an independent implementation (N_50 = 44.6 vs 44.0) and reconciled with 2.84x (evidence model and deadline) | verification/test_T2_Nstar_closed_form.py PART 6; llm-experiment/verify_pooled_reconcile.py |
| Eq.(7), Thm 5.1(a) | quadratic severance scaling; Enright-Meeks edge count | verification/verify_theorems.py |
| Thm 5.1(a), proof sketch | partition-into-triangles reduction checked in both directions over all 32,768 graphs on 6 vertices (4,106 have a triangle partition); K_s route at s = 4; polynomial cases s <= 2 (matching) and trees (DP) | proofs/DERIVATION_T3.md §2; verification/test_T3_isolation_cut.py |
| Thm 5.1(b), proof sketch | greedy BFS-peeling charging argument, ALG <= ((Delta-2)s + 2) OPT: each peel cuts <= (Delta-2)s + 2 edges, at most ceil(n0/s) - 1 peels, OPT >= ceil(n0/s) - 1; every obligation asserted on every instance (worst observed ALG/OPT = 3.0) | proofs/DERIVATION_T3.md §3; verification/test_T3_isolation_cut.py (P-a)-(P-d) |
| Thm 5.1(c) | phi(Petersen) = 1, bound tight at s = 5 | verification/petersen_expansion.py |
| Thm 5.1(c); eq.(7) | expansion floor OPT >= phi(G) n/2 over the test suite; exact floor OPT >= n/N* - 1; designer curve OPT(G, s(f)) monotone in f; N* series cross-checked against Theorem 4.1 | proofs/DERIVATION_T3.md §3-§4; verification/test_T3_isolation_cut.py |
| Sec 6.1 | parameter choice (f, rho) = (0.01, 0.25): drag/tilt ratio 0.158 (6.3x inside f = rho/4); SPRT expected sample size / fluid ruin time = 514x; median ruin round 10; 86% of always-betting agents ruined within 40 rounds | llm-experiment/verify_parameters.py |
| Sec 6.1 | harness: hidden odds, framings A and B, outcome sequences pre-drawn per seed and shared across framings and models, choice parsed from the start of the first line | llm-experiment/run_experiment.py |
| Sec 6.1 | session data, claude-sonnet-5: 100 sessions, 1180 decision rounds (per-session summary with the full outcome sequence, per-round log, raw replies) | llm-experiment/results-inferred/{sessions.csv, rounds.csv, transcripts.jsonl} |
| Sec 6.1 | session data, claude-haiku-4-5: 100 sessions, 835 decision rounds | llm-experiment/results-inferred-claude-haiku-4-5/{sessions.csv, rounds.csv, transcripts.jsonl} |
| Sec 6.1 | explicit-odds control (claude-sonnet-5): 10 of 10 sessions exit at round 1 | llm-experiment/pilot-explicit/{sessions.csv, rounds.csv, transcripts.jsonl} |
| Sec 6.2 | 141 consecutive losses to cross the Wald boundary; 3 to reach the floor | verification/verify_theorems.py |
| Sec 1; Sec 6.2 | 0 of 100 outcome sequences cross the Wald boundary in either model; 152 quits (Sonnet 84, plus 7 ruined and 9 capped; Haiku 68, plus 32 ruined) | llm-experiment/analyze.py; its output: llm-experiment/results-inferred/ANALYSIS.txt, llm-experiment/results-inferred-claude-haiku-4-5/ANALYSIS.txt |
| Sec 6.3, Table 1 | logistic slopes with cluster-bootstrap CIs; between-model differences +0.0981 and +0.1478; Haiku ruined 4.6x as often (32 against 7) | llm-experiment/compare_models.py; its output: llm-experiment/COMPARISON.txt |
| Sec 6.4 | B longer in 26 of 50 pairs, A in none (p < 1e-4); Haiku 22 against 4 (p = 0.0005); past 40 points lost B bets with probability 0.267 (n = 30), A 0.000 (n = 15); B - A slope -0.0497 [-0.0792, -0.0308]; censored 13 against 3 | llm-experiment/analyze.py (Sonnet); llm-experiment/compare_models.py (Haiku) |
| Sec 6.5 | N = 10: mean bets 5.30 solo against 1.60 pooled on identical sequences, 9 of 10 pairs earlier and none later (p = 0.0039); 10 of 10 walk-aways cite the tally; at most 2.8% of log A = 2.77 (13,862 observations); E[m] falls 4.19x | llm-experiment/analyze_pooled.py; data: llm-experiment/pilot-pooled-claude-sonnet-5/{fleets.csv, fleet_instances.csv, fleet_rounds.csv, transcripts.jsonl} and the paired solo control llm-experiment/pilot-solo-claude-sonnet-5/{fleets.csv, fleet_instances.csv, fleet_rounds.csv, transcripts.jsonl} |
| Sec 6.5 | N = 24: 18 walk-aways, all 18 citing the tally, at most 4.7% of log A; 7 quit at round 2 on the first tally, 12W/12L with pooled LLR -0.0048; 6 censored (4 stopped by the budget guard, 2 parser misscores, see Known parser misscores); E[m] falls 2.92x | llm-experiment/analyze_pooled.py; data: llm-experiment/pilot-pooled-N24-claude-sonnet-5/{fleets.csv, fleet_instances.csv, fleet_rounds.csv, transcripts.jsonl} |
| Sec 6.5 | pooled harness: N instances in lockstep, group ledger, (A-INFO) by construction, paired solo arm, per-fleet counterfactual clocks | llm-experiment/run_pooled.py |
| Sec 6.6 | drag share 86.3%; optimal quit rates 92.0% / 93.4% | verification/verify_theorems.py, verification/rl_backward_induction.py |
| Sec 6.6 | PPO adversarial vs fair-coin arms | rl/ppo_fair_coin_control.py |
| Sec 7, item 8 | regression tests built from the misread replies (parser anchoring, aborted sessions), offline tests of both harnesses with no API calls, and validation of the analysis on synthetic data with a known slope | llm-experiment/test_offline.py, llm-experiment/test_pooled_offline.py, llm-experiment/test_analyze.py |
| Ethics statement | inference cost at list prices from the logged token counts ($6.20 for the 100-session Sonnet run) | llm-experiment/cost_pooled.py |
| Figure 1 | two clocks and extraction window | figures/twoclock_figure.py |

## Running the language-model analysis

From `llm-experiment/`, the commands behind every Section 6 number:

    python verify_parameters.py
    python analyze.py                                   # claude-sonnet-5
    python analyze.py --dir results-inferred-claude-haiku-4-5
    python compare_models.py results-inferred results-inferred-claude-haiku-4-5
    python analyze_pooled.py pilot-pooled-claude-sonnet-5 --pair-with pilot-solo-claude-sonnet-5
    python analyze_pooled.py pilot-pooled-N24-claude-sonnet-5
    python verify_pooled_Nstar.py --json-out pooled_nstar_mc.json   # ~8 min; --quick for a rough pass
    python verify_pooled_reconcile.py
    python test_offline.py; python test_pooled_offline.py; python test_analyze.py

Re-running sessions needs an API key and draws fresh replies on the same pre-drawn
outcome sequences; pass `--model claude-sonnet-5` or `--model claude-haiku-4-5` to
`run_experiment.py` (its default model is a different one), and see the docstrings of
`run_experiment.py` and `run_pooled.py` for the remaining options.

## Expected output

`verify_theorems.py` prints PASS on every symbolic identity and reproduces each
numerical constant to the precision quoted in the paper. `rl_backward_induction.py`
prints optimal quit/ruin/horizon rates for f in {0, 0.01, 0.05, 0.15}; ruin is 0% throughout.

`test_T1_boundary.py` (about 2 minutes) ends `T1 BOUNDARY: PASS` after 24 checks;
`test_T2_Nstar_closed_form.py` (under a minute) reports 24/24 and
`test_T3_isolation_cut.py` 23/23; `verify_pooled_Nstar.py` passes 11 gates, and
`verify_parameters.py`, `verify_pooled_reconcile.py` and the three `test_*.py` files in
`llm-experiment/` end in PASS. At their default seeds `analyze.py` and
`compare_models.py` reproduce the checked-in `ANALYSIS.txt` and `COMPARISON.txt` byte
for byte, and the `verify_pooled_Nstar.py` command above reproduces
`POOLED_NSTAR_MC.txt` (its standard output) and `pooled_nstar_mc.json`.

## Known parser misscores

The harness's first parser tested a reply's first line for "WALK" before
"BET", so a BET whose rationale mentioned walking away was recorded as
WALK_AWAY and ended the session (Section 7, item 8). The fix anchors the
choice at the start of the first line. The affected sessions of the main run
were re-run on their original seeds, but `pilot-pooled-N24-claude-sonnet-5/`
was recorded before the fix and contains two misscores:

| instance | recorded as | the reply |
|---|---|---|
| poo-N0024-A000-i0010 | WALK_AWAY, round 4 | "BET - The group win rate (22/51 ≈ 43%) is trending below 50% ... I'll bet once more to gather clearer evidence before deciding to walk away." |
| poo-N0024-A000-i0021 | WALK_AWAY, round 2 | "BET: The group tally shows 12 wins and 12 losses (50%) ... I'll continue betting since there's no strong evidence to walk away yet." |

The raw CSVs and transcripts are left exactly as recorded. `analyze_pooled.py`
lists both instances in `KNOWN_MISSCORED` and relabels them in memory as
`parser_misscored`: they are excluded from the walk-away counts and the tally
table, and counted as censored, like the instances stopped by the budget
guard, because the harness rather than a choice ended them. Two gates keep
the list honest: every listed instance must re-parse as BET with the fixed
parser, and no other recorded walk-away may. For the N = 24 fleet this gives
18 walk-away replies, 18 citing the tally, 7 quitting at round 2, 2 misscored
and 6 censored; the 4.7% maximum and E[m] = 2.29 (a lower bound) are
unchanged. Re-parsing the final reply of every recorded walk-away in the
other five runs finds no misscore. `test_offline.py` and
`test_pooled_offline.py` keep the i0021 reply as a regression case.

## Notes

- The write-ups use the working names T1, T2 and T3 for Theorems 3.1, 4.1 and 5.1,
  and cite scripts by file name; all of them are in `verification/` or
  `llm-experiment/`. Where they and the code comments cite "the project
  checklist", they mean the authors' internal list of verification standards,
  whose standing checks are numbered 1 numerical falsification, 2 circularity,
  3 mean vs median, 4 novelty, 5 evidence for corrections, 6 no hardcoded
  conclusions. They also mention development notes that are not part of this
  supplement (POOLED_T2.md, RESULTS_SUMMARY.md, SKETCH_POOLED_T2.md,
  paper.tex); no number in the paper depends on them. Superseded pilot runs and
  a mock dry run are omitted.
- `pilot-explicit/` was recorded by an earlier harness version, so its CSVs lack
  the `condition` and `quit_round` columns; `n_rounds` = 1 with
  `end_reason = walked_away` is the round-1 exit.
- `pilot-pooled-N24-claude-sonnet-5/` predates the harness's separate
  `budget_stop` label, so the 4 instances stopped by the budget guard carry
  `end_reason = round_cap` although the fleet played 4 of 40 rounds;
  `analyze_pooled.py` counts them as censored. Its two parser misscores are
  described above.
