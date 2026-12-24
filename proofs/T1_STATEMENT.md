# T1, restated with its exploitability condition

**Status:** verified — `verification/test_T1_boundary.py` prints PASS (24 checks).
**Supersedes:** the unconditional T1 ("a solo agent is *always* ruined before SPRT
decides"), which is **false**. It failed at `(f = 0.15, ρ = 0.05)` and would fail on a
whole region of the parameter space, not just that grid point.

---

## Primitives

All of these are exogenous. None depends on `f` or `ι` — see the circularity check in
§1 of the verify script (the project checklist standing check 2).

| symbol | meaning | value used |
|---|---|---|
| `x ∈ (0,1)` | ruin threshold: P is ruined at wealth `x·W₀` | `0.5` |
| `a`, `b` | SPRT type-I, type-II error levels | `0.05`, `0.20` |
| `ρ ∈ (0,1)` | stake fraction per round | — |
| `f(ι) ∈ (0,½)` | D's per-round edge, `p = ½ + f` | — |

Derived constants:

```
C  = (1−b)·ln((1−b)/a) + b·ln(b/(1−a))      = 1.906442      (Wald ESN numerator)
L  = ln(1/x)                                 = 0.693147
KL(f) = (½+f)ln(1+2f) + (½−f)ln(1−2f)                       (per-observation info)
D(ρ)   = −½·ln(1−ρ²)                                        (volatility drag)
λ(ρ)   = ln((1+ρ)/(1−ρ))                                    (log-drift per unit edge)
```

## The two clocks (exact — no small-ρ expansion)

```
n_SPRT(f)   = C / KL(f)                       detection: Wald's E₁[N]
t_ruin(f,ρ) = L / ( D(ρ) + f·λ(ρ) )           ruin: log-drift crossing time
```

The ruin clock is exact because the per-round log-wealth drift factors cleanly:

```
g(f,ρ) = p·ln(1−ρ) + (1−p)·ln(1+ρ) = −[ D(ρ) + f·λ(ρ) ]
```

## The boundary

Ruin beats detection iff `Ψ(f;ρ) < 0`, where

```
Ψ(f;ρ) = L·KL(f) − C·[ D(ρ) + f·λ(ρ) ]
```

`Ψ` is the cross-multiplied clock difference (verified symbolically: the residual
simplifies to exactly `0`), and since `KL > 0` and `D + fλ > 0`, `sign Ψ = sign(n_SPRT − t_ruin)`.

**Uniqueness.** `Ψ'' = 4L/(1−4f²) > 0` on `(0,½)`, and `Ψ(0;ρ) = −C·D(ρ) < 0`.
A strictly convex function that starts negative crosses zero **at most once**.

**Critical stake.** Using `lim_{f→½⁻} KL = ln 2` and the identity `D(ρ) + λ(ρ)/2 = −ln(1−ρ)`:

```
Ψ(½⁻;ρ) = L·ln2 + C·ln(1−ρ)        ⟹        ρ_c = 1 − 2^(−L/C) = 0.222767
```

**Definition.**

```
ρ ≥ ρ_c :  Ψ < 0 on all of (0,½).  Ruin wins for every edge.  Set f*(ρ) = ½.
ρ < ρ_c :  f*(ρ) = the unique root of Ψ(·;ρ) in (0,½).
```

**Asymptotics.** From `KL ≈ 2f²`, `D ≈ ρ²/2`, `λ ≈ 2ρ`, the boundary is **linear** in ρ:

```
f*(ρ) = κ·ρ + O(ρ²),      κ = ( C + √(C(C+L)) ) / (2L) = 2.981071
```

Accurate to <0.1% for `ρ ≤ 0.01`; 1.3% at `ρ = 0.05`; degrades to 25% by `ρ = 0.2`
(use the root there, not the asymptote).

| ρ | 0.001 | 0.01 | 0.05 | 0.10 | 0.15 | 0.20 | ≥ 0.2228 |
|---|---|---|---|---|---|---|---|
| **f\*(ρ)** | 0.00298 | 0.02980 | 0.14713 | 0.28294 | 0.39688 | 0.47866 | ½ (no constraint) |

---

## T1 = Theorem 3.1 of the paper (two-clock separation)

Stated exactly as in the paper. The argument above proves part (a), which compares two
deterministic summaries (Wald's expected sample size and the drift-crossing ruin time);
it does not order the two random stopping times on a path, and neither does the
theorem. Part (b) is measured, not proved (§6 of `verification/test_T1_boundary.py`).

> Fix `x ∈ (0,1)` and SPRT levels `(a,b)`, and let `f*(ρ)` be as above.
>
> **(a) Timescales.** For `f(ι) < f*(ρ)` the detector's expected sample size exceeds the
> ruin timescale, `n_SPRT(f) > t_ruin(f,ρ)`, with equality at `f*(ρ)` and the inequality
> reversed above it. This compares a mean against a drift-crossing time; it is not a
> statement about the order of the two random stopping times on any given path.
>
> **(b) Pathwise crossover.** Driving both clocks with one outcome stream, the edge at
> which `P(detect before ruin) = ½` is measured at `1.265·f*(ρ)`, stable across `ρ`. The
> two boundaries differ because `n_SPRT` is a mean while ruin is a first-passage time
> whose median falls well below its mean — at `ρ = 0.2`, `f = 0.05` the fluid clock reads
> 17.0 rounds against a mean of 19.6 and a median of 13.0 — and because the likelihood
> ratio overshoots its boundary. Both effects push the same way, so (a) is a
> conservative sufficient condition for the designer, with roughly 27% of headroom, and
> not the pathwise boundary.

For `(a,b,x) = (0.05, 0.20, 0.5)` the condition reads `f(ι) < 2.98·ρ` for small ρ, and is
**vacuous once `ρ ≥ 0.2228`** — an aggressive stake is self-defeating for the *agent*,
so the designer needs no edge constraint at all there.

---

## Three things to say out loud in the paper

**1. `f*(ρ)` is conservative — established by measurement, not by a mean/median label
(the project checklist standing check 3).**

*Corrected 2026-09-15 to agree with `DERIVATION_T2.md` §7, which is machine-verified.
This file previously said `t_ruin` "tracks the median first passage". That is the worse
of the two available descriptions and it contradicted §7(b) on main.*

What is actually measured (`test_T2_Nstar_closed_form.py`, PART 6, 24/24 PASS):

```
fluid n_ruin = 17.04     MC mean = 19.62     MC median = 13.00
```

The fluid/drift-crossing time is **13% below the mean and 31% above the median**, so it
sits nearer the mean. `DERIVATION_T2.md` §7(b) is right that it "equals the mean up to
overshoot" — though that phrase is itself a 13% approximation and should not be leaned
on hard. It is *not* the median: §7(c) shows median/mean → ζ(x) ≈ 0.448 at `x = ½`, a
constant that does not vanish in any limit.

So do not justify `f*`'s conservatism by calling one clock a mean and the other a
median. **Rest it on the number.** Pathwise simulation (one `X` stream driving both
clocks, 60k paths) puts the boundary where `P(detect before ruin) = ½` at

```
1.265 × f*(ρ)        (per-ρ: 1.255, 1.273, 1.267 at ρ = 0.01, 0.02, 0.05)
```

`f*` is therefore a **conservative sufficient condition** with ~27% of headroom — the
safe direction for a "designer wins" claim. The paper must not present `f*` as the
pathwise boundary; they are different objects, and the 1.265 gap is the evidence for
that, not a heuristic about which moment each clock tracks.

Which notion is relevant depends on the question, and the two questions have different
answers: the closed-form balance in T2 is **mean-vs-mean** (§7(b)), while the pathwise
race above is about the **median**, which is why the median ruin time (13.00) being
faster than the fluid line (17.04) pushes in the conservative direction here.

**2. The `1/ρ²` headline and the boundary describe different corners.** `t_ruin ≈ 1/ρ²`
holds only when `f ≪ ρ`, where the drag `D(ρ) ≈ ρ²/2` dominates. At the boundary
`f* ≈ 2.98ρ` the *drift* term `f·λ(ρ) ≈ 2fρ` dominates instead, giving `t_ruin ≈ 1/(fρ)`.
The `1/ρ²` regime is strictly interior to the window. Stating "ruin ~ 1/ρ²" next to the
boundary invites a referee to check the crossover and find them inconsistent.

**3. The SPRT is an oracle detector, which makes T1 stronger, not weaker.** The SPRT
tests `H₀: p=½` against the *simple* alternative `H₁: p=½+f` — it is handed the true `f`,
which a real agent does not know. Any implementable detector (GLR, fixed-sample) is
slower, so the true window is **wider** than `f*(ρ)`. Worth one sentence: the fixed-sample
two-sided test in `test_detection_race.py` gives `f*(0.05) = 0.269` against SPRT's `0.147`.

## Novelty flag (the project checklist standing check 4)

`f*(ρ)` composes two textbook results — Wald's SPRT expected sample number (1945) and the
Kelly/volatility-drag log-drift (Kelly 1956). **The mathematics is not new and must not be
claimed as such.** What may be new is using their crossover as a feasibility condition on
an extraction mechanism. **Check the literature before claiming even that.** Nearest
neighbours: quickest detection under a deadline (Shiryaev; Tsitsiklis & Veeravalli — already
in the project checklist), bandits with knapsacks (budget-limited exploration), and the
advantage-play / biased-casino detection literature, where "can the player prove the game
is crooked before going broke" is this exact race under another name.

## Knock-on: T2 inherits the condition

`N* = samples_needed(f)/t_ruin(f,ρ)` is the ratio of the same two clocks, so
`N*(f,ρ) ≤ 1 ⟺ f ≥ f*(ρ)`. T2's collective threshold is only meaningful where `N* > 1`,
i.e. **inside the same window**. Outside it a lone agent already detects unaided and
`N* < 1` is not a group size. T2's verified `Θ(ρ²/f²)` scaling is unaffected (it is tested
at `f ≤ 0.005`, deep inside), but the theorem statement should carry `f < f*(ρ)` too.
