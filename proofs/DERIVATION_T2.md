# T2 — Collective detection threshold N*, in closed form

Phase 2. Every step below is checked by `test_T2_Nstar_closed_form.py` (24/24 PASS).
Nothing here is simulation-only: the algebra is symbolic (sympy), and Monte Carlo
is used only to *falsify* it, not to produce it.

---

## 0. Primitives

Fixed in Phase 1 (T1), unchanged here:

| symbol | meaning |
|---|---|
| f | designer's per-round edge; D wins each round w.p. p = ½ + f |
| ρ | stake fraction; W ← W(1−ρ) on a D-win, W ← W(1+ρ) on a P-win |
| a | type-I error of the detection test |
| b | type-II error |
| x | ruin fraction — the agent is "ruined" when W falls to x·W₀ |

Hypotheses: **H₀** p = ½ (fair), **H₁** p = ½ + f (rigged).

### Standing assumption (A-INFO) — stated explicitly, as required

> **Pooling requires the INFORMATION to survive to detection time, not a living
> agent.** An agent's pre-ruin observations still count toward the pooled
> log-likelihood ratio after that agent has been ruined.

(A-INFO) is load-bearing and it is not free. It is what converts each agent from
a *sensor that must stay alive until the alarm* into a *finite budget of nats
that is spent once and then persists*. Under (A-INFO) the natural object is an
agent's **informational lifetime budget** (§4). Without (A-INFO) a ruined
agent's evidence evaporates, the budget identity of §4 is false, and for a
staggered population no finite N need suffice at all. Operationally (A-INFO)
means: logs are kept, and the auditor can read a ruined agent's history.

---

## 1. Clock 1 — single-agent detection time (exact)

Per-observation log-likelihood ratio ℓ(X) = log(P₁(X)/P₀(X)):

    D-win :  ℓ = log((½+f)/(½)) = log(1 + 2f)
    P-win :  ℓ = log((½−f)/(½)) = log(1 − 2f)

Expected increment under H₁ is the per-round KL divergence

    D(f) := E₁[ℓ] = (½+f)·log(1+2f) + (½−f)·log(1−2f)
          = D_KL( Bern(½+f) ‖ Bern(½) ).                                   (1)

Wald's SPRT with boundaries

    A = log((1−b)/a)  (upper, reject H₀),      B = log(b/(1−a))  (lower).

Wald's identity E₁[Λ_T] = E₁[T]·D(f) with E₁[Λ_T] = (1−b)A + bB gives the
Average Sample Number. Write the numerator as

    Ī(a,b) := (1−b)·log((1−b)/a) + b·log(b/(1−a))
            = D_KL( Bern(1−b) ‖ Bern(a) ),                                  (2)

i.e. Ī is itself a KL divergence — between the test's achieved error profile and
the null's. It is the number of **nats of evidence the decision costs**. Then

    n_det(f) = Ī(a,b) / D(f).                                               (3)

*(Variant: if only the upper boundary is used — as the repo's existing Monte
Carlo does — replace Ī by A alone. Everything below goes through verbatim with
Ī ← A; only the constant changes. Both are reported.)*

## 2. Clock 2 — single-agent ruin time (exact)

Log-wealth is a random walk: increment log(1−ρ) w.p. p, log(1+ρ) w.p. 1−p. So

    g(f,ρ) = (½+f)·log(1−ρ) + (½−f)·log(1+ρ).

Regroup into a part even in ρ and a part odd in ρ:

    −g(f,ρ) = V(ρ)/2 + f·Λ(ρ),
        V(ρ) := −log(1−ρ²)              ("volatility drag", survives at f = 0)
        Λ(ρ) := log((1+ρ)/(1−ρ))        ("tilt", the designer's edge)         (4)

Both terms are strictly positive for ρ ∈ (0,1), f > 0. **The drag term is the
one that has no counterpart on the detection clock**, and it is the entire
reason the two clocks scale differently.

The fluid (LLN) time for log-wealth to fall by log(1/x):

    n_ruin(f,ρ) = log(1/x) / ( V(ρ)/2 + f·Λ(ρ) ).                           (5)

By Wald's identity this equals the *mean* ruin time up to boundary overshoot
(MC: 17.04 fluid vs 19.62 mean at ρ=0.2, f=0.05 — the 0.105-nat gap is one
sub-step of overshoot). It is emphatically **not** the median; see §7.

## 3. The pooling step, written out

Let N agents play against the same mechanism with the same f, their observation
streams conditionally independent given the hypothesis. The joint likelihood
factorises, so the joint log-likelihood ratio is a **sum**, exactly — this is
log of a product, not an approximation:

    Λ_N(t) = log [ ∏_{i=1}^{N} ∏_{s=1}^{t} P₁(X^i_s)
                 / ∏_{i=1}^{N} ∏_{s=1}^{t} P₀(X^i_s) ]
           = Σ_{i=1}^{N} Σ_{s=1}^{t} ℓ(X^i_s).                              (6)

Take expectations under H₁. Linearity needs no independence at this step (the
independence was already spent on the factorisation in (6)):

    E₁[Λ_N(t)] = Σ_{i=1}^{N} Σ_{s=1}^{t} E₁[ℓ] = N · t · D(f).              (7)

So the pooled statistic has drift **N·D(f) per round** against D(f) for a solo
agent: evidence accrues N times faster. The error specification (a,b) is a
property of the *decision*, not of each agent, so the fusion-centre SPRT keeps
the same boundaries A, B. Wald's identity applied to the pooled walk:

    E₁[T_det(N)] = Ī(a,b) / ( N·D(f) ) = n_det(f)/N.                        (8)

Equations (6)–(8) are the content of "N agents' combined evidence grows N times
faster than one agent's." They are verified two ways in the script: symbolically
(the double sum in (7) is evaluated, not asserted) and by Monte Carlo (Wald's
identity E[Λ_T] = N·D·E[T] holds to 0.47% over N ∈ {5,…,80}).

## 4. Solving for N*

Set pooled detection time equal to single-agent ruin time, (8) = (5):

    n_det(f) / N = n_ruin(f,ρ)   ⟹   **N* = n_det(f) / n_ruin(f,ρ)**.       (9)

Under (A-INFO) this has an equivalent and more honest reading. One agent, over
its lifetime, emits

    n_ruin(f,ρ) · D(f)   nats

before it is ruined — its **informational lifetime budget**. Detection costs
Ī(a,b) nats. Hence

    N* = Ī(a,b) / ( n_ruin(f,ρ) · D(f) ),                                  (9′)

which is (9) rearranged. (9′) is the form to state in the paper: it makes
(A-INFO) visibly load-bearing (the budget is spent, not lost) and it is the form
that Monte Carlo confirms to 0.24%.

Substituting (1), (3), (5):

---

### **Closed form**

    N*(f,ρ; a,b,x)
        =  Ī(a,b)      ·   −½·log(1−ρ²) + f·log((1+ρ)/(1−ρ))
           ─────────       ───────────────────────────────────────
           log(1/x)         (½+f)·log(1+2f) + (½−f)·log(1−2f)

    with  Ī(a,b) = (1−b)·log((1−b)/a) + b·log(b/(1−a)).

---

Exact, no series, no simulation. Free symbols: {f, ρ, a, b, x} — primitives
only. **Circularity check passes**: N* is defined from primitives, never from a
quantity that already contains N*, and the round trip n_det/N* = n_ruin
reproduces (5) rather than collapsing to an identity. (This is the check that
v1.0's ι* failed.)

## 5. The exact scaling constant

Series (both verified in sympy):

    D(f)   = 2f² + (4/3)f⁴ + (32/15)f⁶ + O(f⁸)
    −g     = ρ²/2 + 2fρ + ρ⁴/4 + (2/3)fρ³ + O(6)

The drag term ρ²/2 dominates the tilt term 2fρ **iff f < ρ/4**. In that regime
the ratio is (ρ²/2)/(2f²) = ρ²/(4f²), so

    **N* = C · ρ²/f² · [ 1 + 4f/ρ + ρ²/2 + (4/3)fρ + … ]**,

    **C = Ī(a,b) / ( 4·log(1/x) )**  — exact, for any (a,b,x).

At the Phase-1 design point a = 1/20, b = 1/5, x = 1/2:

| numerator | Ī | **C exact** | decimal |
|---|---|---|---|
| Wald ASN, (1−b)A + bB | (18·log2 − log19)/5 | **(18·log2 − log19)/(20·log2)** | 0.687603624… |
| one-sided, A only | log 16 = 4·log 2 | **1** | 1 (exactly) |

The one-sided constant being exactly 1 is a numerical coincidence of this design
point — log((1−b)/a) = log 16 = 4 log 2 = 4 log(1/x) — not structure. Do not
build anything on it.

This replaces the previous "constant in [0.716, 0.829]" sweep result. That
interval was not noise: it was the correction factor [1 + 4f/ρ + ρ²/2] evaluated
over a grid with 4f/ρ ∈ [0.008, 0.2], drifting above the true limit C = 0.6876.

## 6. Regime restriction — the Θ(ρ²/f²) claim is narrower than advertised

`−g = ρ²/2 + 2fρ` has two regimes, and only one of them gives ρ²/f²:

    f ≪ ρ/4  (drag-dominated)   N* → C·ρ²/f²          C = Ī/(4 log(1/x))
    f ≫ ρ/4  (tilt-dominated)   N* → C′·ρ/f           C′ = Ī/(2 log(1/x))

Measured error of the leading constant: ≤ 11% when 4f/ρ < 0.1; 30–80% once
4f/ρ ≳ 0.4.

**This matters, because the drag regime is a small slice of the T1
exploitability window.** Defining f*(ρ) as the T1 boundary (the edge at which a
solo agent breaks even, i.e. N* = 1):

| ρ | f*(ρ) | ρ/4 | f*/(ρ/4) |
|---|---|---|---|
| 0.01 | 0.0298 | 0.0025 | 11.9 |
| 0.05 | 0.1471 | 0.0125 | 11.8 |
| 0.10 | 0.2829 | 0.0250 | 11.3 |
| 0.20 | 0.4787 | 0.0500 | 9.6 |

f*(ρ) ≈ 3ρ, i.e. roughly 12× the drag/tilt crossover. So **Θ(ρ²/f²) holds on
about the bottom tenth of the T1 window**; over the rest of it N* = Θ(ρ/f). The
theorem must carry the hypothesis f ≪ ρ/4 or it is false as stated. (The earlier
sweep that "verified the scaling" used f ∈ [0.001, 0.005], ρ ∈ [0.1, 0.5] — all
of it inside the drag regime. The scaling was verified only where it holds.)

## 7. Mean vs median — the exponent itself is notion-dependent

Standing check 3 of the project checklist, and it bites hard here.

**(a) Which wealth?** Expected wealth carries no volatility drag:

    E[W(t)/W(t−1)] = p(1−ρ) + (1−p)(1+ρ) = 1 − 2ρf.

So the *mean-wealth* ruin clock decays at rate −log(1−2ρf) ≈ 2ρf — the tilt
term alone, with the ρ²/2 gone. That gives

    N*_mean = Ī·ρ/(f·log(1/x)) = **Θ(ρ/f)**,  not Θ(ρ²/f²).

Measured ratio N*_typical / N*_mean ranges 1.5 → 52 over ρ ∈ {0.1,0.2},
f ∈ {0.001,0.01,0.05}, and diverges like ρ/(4f) as f → 0. **The choice between
expected and typical wealth changes the exponent, not just the constant.** T2 is
a statement about *typical* (log/median) wealth and must say so in its statement,
not in a remark.

**(b) Which detection time?** Ī is the Wald ASN numerator, so n_det is a *mean*.
n_ruin is the fluid/LLN time, which equals the mean up to overshoot. So the
closed form (9) is a **mean-vs-mean balance**. The project checklist previously recorded it
as "median-vs-median"; that was wrong and is corrected in this pass.

**(c) The ruin clock's median is not its mean, and never becomes so.** In the
drag-dominated diffusion limit the ruin time is inverse-Gaussian with mean
m = log(1/x)/(−g) and shape λ = log(1/x)²/σ², σ² = p(1−p)Λ(ρ)². Then

    λ/m = log(1/x)·(½ + 2f/ρ)  →  log(1/x)/2      as f/ρ → 0,

**independent of ρ and f** — a universal shape fixed by the ruin fraction x
alone. Consequently median/mean → ζ(x), a constant ≈ 0.448 at x = ½. This does
*not* vanish in any limit: at the ruin horizon the accumulated noise is
ρ·√n_ruin = √(2 log(1/x)) = O(1) while the accumulated drift is log(1/x) = O(1).
The randomness of ruin is irreducible; no small-ρ limit averages it away.

## 8. What Monte Carlo does and does not confirm

Two different quantities, and they are not the same number.

| quantity | closed form | MC | agreement |
|---|---|---|---|
| pooling linearity, E[Λ_T] = N·D·E[T] | (7)–(8) | N ∈ {5..80} | **0.47%** |
| evidence-budget identity (9′) | Ī | 5 (ρ,f) settings | **0.24%** |
| race crossing P(warned in time) = ½, at ρ = 0.2, f = 0.05 | N* = 32.5 | N₅₀ = 44.0 | 1.35× |

The first two are what the closed form asserts, and they match to simulation
noise. The third is a *different* object — the median of a race between two
random times — and the deterministic N* under-predicts it by 1.35×, entirely
accounted for by two named effects, both pushing the same way:

1. **fluid-vs-median ruin**: 17.04/13.00 = **1.31×** (§7c; does not vanish).
2. **LLR overshoot**: the pooled walk crosses A by ε_N ≈ 0.48 nats at N ≈ 50, so
   the effective boundary is A + ε_N, not A: **1.17×**. (This one *does* vanish
   as ρ → 0: at N = N* the per-round pooled step is ≈ 2√C·ρ.)

Product 1.53×, which is where E[T_det(N)] = median ruin (N ≈ 49.6); the observed
crossing sits a little below that because T_det is itself random. Direction and
magnitude are both accounted for.

**Scoping statement for the paper:** N* is exact as an evidence-budget
threshold. As an operational "how many agents before someone is warned in time"
number it is a lower bound, low by a factor ≈ 1.3–1.5 at these parameters
(ρ = 0.2, f = 0.05). The factor is parameter-dependent: at the paper's
experimental point (ρ = 0.25, f = 0.01) it is 2.84 (N* = 514 against a
root-found operational crossover N_x = 1458; `llm-experiment/verify_pooled_Nstar.py`),
so quote it with its operating point or not at all. State N* as the former;
do not quietly sell it as the latter.

## 9. Novelty — flagged, per the project checklist standing check 4

**The composition asked about is already known. Do not claim it.**

- Wald's SPRT and the ASN formula (3): Wald, *Sequential Analysis* (1947).
  Textbook.
- **Linear pooling of conditionally-independent LLRs and the resulting N-fold
  drift (6)–(8) is the standard *centralized* fusion baseline in distributed
  detection.** It is precisely the benchmark that the decentralized/quantized
  literature measures its loss against. See Tsitsiklis, "Decentralized detection
  by a large number of sensors," *Math. Control Signals Systems* 1(2):167–182,
  1988; and Veeravalli, Başar & Poor, "Decentralized sequential detection with a
  fusion center performing the sequential test," *IEEE Trans. Inform. Theory*,
  1993. Both address the *harder* problem (each sensor transmits a quantized
  summary); the unquantized pooled-LLR case they compare against is exactly our
  Step 2. Also relevant: Mei, and Fellouris & Moustakides, on asymptotically
  optimal decentralized sequential tests.
- The SPRT ↔ gambler's-ruin correspondence is itself classical — Wald's
  boundaries *are* a ruin problem.

So: §3 is a re-derivation of a known result in our notation, and should be
presented as such — a lemma with a citation, not a contribution.

**What is plausibly new is the coupling, not either clock.** Classical
distributed detection has sensors with unbounded lifetimes; the only scarce
resource is communication. Here each agent has a *finite informational lifetime*
n_ruin·D(f) nats, set by an independent wealth process that the same adversarial
edge f drives — and the ruin clock is quadratic in ρ (volatility drag) while the
detection clock is quadratic in f, which is what produces ρ²/f². I have not seen
that composition. **Check this before claiming it.** Nearest things to
rule out:

- **Testing-by-betting** (Shafer & Vovk; Ramdas et al.) — the closest conceptual
  relative and the most dangerous citation. There, wealth *is* the evidence
  (rejecting when wealth exceeds 1/α). Here wealth and evidence are two
  *separate* coupled processes, and the agent is forced to stake at a fixed ρ in
  a game rigged against it rather than betting to maximize evidence. That
  distinction is real but a referee will demand it be made explicitly.
- **Bandits with knapsacks** (Badanidiyuru, Kleinberg, Slivkins) — budget-
  constrained exploration; the "detect before the budget runs out" shape is
  similar, though the budget there is not itself driven by the unknown parameter.
- Sequential detection under observation-cost or energy constraints.
- Adversarial / Byzantine distributed fusion (e.g. arXiv 2511.23026).

Volume/page details above are from memory plus a web check and should be
verified against the actual papers before they enter a bibliography.

## 10. Statement fit to be a theorem

> **T2 (collective detection threshold).** Fix a ∈ (0,1), b ∈ (0,1), x ∈ (0,1)
> and suppose f ≪ ρ/4. Under (A-INFO), the number of pooled agents at which
> aggregate evidence at the fluid ruin horizon first covers the Wald decision
> cost is
>
>     N* = [Ī(a,b)/log(1/x)] · (−½log(1−ρ²) + f·log((1+ρ)/(1−ρ)))
>          / ((½+f)log(1+2f) + (½−f)log(1−2f))
>        = C·ρ²/f²·(1 + 4f/ρ + ρ²/2 + O(f², ρ⁴)),   C = Ī(a,b)/(4 log(1/x)).
>
> Both clocks are stated w.r.t. *typical* (log) wealth and *mean* detection time.

Hypotheses that must travel with it: (A-INFO); f ≪ ρ/4; typical-not-expected
wealth. Drop any one and the statement is false, not merely loose.
