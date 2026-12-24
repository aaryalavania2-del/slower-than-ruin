# T3 — Isolation-cutting: formalization, hardness, approximation, and the N* coupling

Phase 3. Every claim below marked **[V]** is checked by `test_T3_isolation_cut.py`
(23/23 PASS). Brute force over small graphs is the ground truth; nothing rests
on a proof that was only read.

**The one-line honest summary, up front (Step 1's finding):** the graph
problem itself is **not new**. It exists in at least three independent
literatures under three names, with hardness, approximation, and
parameterized results already published. What this phase contributes is (i)
the reduction of the mechanism-design isolation question to that named
problem, (ii) the coupling of its size threshold to T2's closed-form N* —
which is what gives the cut-versus-extraction tradeoff economic content —
and (iii) a fully verified, self-contained account (executed reduction,
provable greedy bound, expansion floor) so the paper can state everything
without leaning on results we haven't recomputed. **Do not present the graph
problem, its NP-hardness, or its approximability as contributions.**

---

## 0. The problem

Agents sit on an undirected communication graph G = (V, E), |V| = n. By T2, a
connected set of agents can pool observations (conditional independence given
the hypothesis; (A-INFO) holds within a component), and a component with at
least N* members accumulates the Wald decision cost Ī(a,b) in expectation by
the fluid ruin horizon. The designer, who profits from undetected extraction,
may sever communication links at unit cost per edge.

> **ISOLATION-CUT(G, N\*).** Find a minimum-cardinality F ⊆ E such that every
> connected component of G − F has fewer than N* vertices.

Component sizes are integers, so "fewer than N*" is exactly "at most
s := ⌈N*⌉ − 1", in both the integer and non-integer N* cases. **[V:
integer semantics]**

Two formalization lemmas everything else uses:

- **L0 (partition characterization).** OPT(G, s) = min over vertex partitions
  {P₁,…,P_r} with |P_i| ≤ s of the number of cross edges (parts need *not* be
  induced-connected: deleting the cross edges of any bounded partition is
  feasible, and conversely an optimal deletion never removes an edge internal
  to a surviving component). Equivalently OPT = m − max kept edges over
  bounded partitions. **[V: L0, DP vs raw deletion brute force]**
- **L1 (component floor).** Deleting one edge raises the component count by at
  most one, and a component of n₀ > s vertices must shatter into ≥ ⌈n₀/s⌉
  pieces, so OPT ≥ ⌈n₀/s⌉ − 1 for each such component, summed over components.

Sanity anchors with closed forms, each checked exactly: cycles
OPT(C_n, s) = ⌈n/s⌉ (one *more* than L1's floor — the first cut doesn't
split), stars OPT(K_{1,n−1}, s) = n − s, and complete graphs
OPT(K_n, s) = C(n,2) − [⌊n/s⌋·C(s,2) + C(n mod s, 2)]. **[V: three checks]**

## 1. Step 1 — literature. This problem already has three names.

Searched before any proof was attempted, per the brief. The exact problem —
delete a minimum number of edges so that every component has at most s
(equivalently, fewer than k = s+1) vertices — appears as:

1. **Component order edge connectivity** λ_c^(k)(G), in the network-
   vulnerability literature: Boesch, Gross, Kazmierczak, Suffel & Suhartomo,
   "Component order edge connectivity — an introduction," *Congressus
   Numerantium* 178 (2006); survey: Gross, Heinig, Iswara, Kazmierczak,
   Luttrell, Saccoman & Suffel, *WSEAS Trans. Math.* 12(9) (2013). This
   literature mostly computes λ_c^(k) exactly for special families (trees,
   cycles, complete bipartite, unicyclic).
2. **k-Edge Separator**, in the approximation-algorithms literature: Euiwoong
   Lee, "Partitioning a graph into small pieces with applications to path
   transversal," SODA 2017, *Mathematical Programming* (2018/19). Results:
   a polynomial-time **O(log k)-approximation** (k the component bound), and
   **APX-hardness: NP-hard to approximate within some constant c > 1 even
   for k = 3 and maximum degree 4.**
3. **Deleting edges to restrict the size of an epidemic**: Enright & Meeks,
   *Algorithmica* 80(6) (2018). Same problem, motivated by livestock-trade
   networks (bound the worst-case epidemic = component of the contact graph).
   Results: **NP-complete even for h = 3** (components of at most 3
   vertices); exact algorithm in time **O((wh)^{2w} n)** for graphs of
   treewidth ≤ w — implemented and run on real cattle-movement data.
   Parameterized follow-ups: Gaikwad & Maity (arXiv:2102.06068, and *Theor.
   Comput. Sci.* 2022); temporal-graph version: Enright, Meeks, Mertzios &
   Zamaraev, MFCS 2019 / *J. Comput. Syst. Sci.* (2021), where the problem is
   para-NP-hard in h and in the maximum degree.

Adjacent, not identical, worth citing for positioning:

- **ρ-separators** (component bound a *fraction* ρn rather than an absolute
  s): Even, Naor, Rao & Schieber, *SIAM J. Comput.* 28(6) (1999) —
  O(log n)-approximation via spreading metrics. Balanced-partition relatives:
  Andreev & Räcke, *Theory Comput. Syst.* (2006); Krauthgamer, Naor &
  Schwartz, SODA 2009. Note these force parts of prescribed size; ours allows
  any number of small parts, which is why it is *not* Minimum Bisection.
- **Vertex-deletion version** (delete agents, not links): "component order
  connectivity" / "k-separator" — Drange, Dregi & van 't Hof, *Algorithmica*
  76(4) (2016); Ben-Ameur, Mohamed-Sidi & Neto, *J. Comb. Optim.* (2015);
  2ℓk kernel: Kumar & Lokshtanov, IPEC 2016. Relevant if the designer can
  ban/ruin specific agents rather than cut links.
- **Critical node/edge detection** in the OR literature: survey by Lalou,
  Tahraoui & Kheddouci, *Computer Science Review* 28 (2018). Our problem is
  their "limit the largest component by edge removal" variant.
- Graph-theoretic *integrity* (Barefoot–Entringer–Swart) trades off |F| +
  max-component-size in a single objective; different problem, same family.

Bibliographic details above are from web search on 2026-08-30 (titles and
claims cross-checked across at least two hits each); volumes/pages should be
re-verified against the papers themselves before they enter the bibliography,
same disclaimer as DERIVATION_T2.md §9.

**Consequence for the paper.** Cite Enright–Meeks and Lee for the problem and
its complexity, cite the component-order-edge-connectivity line for the name
and for exact values on special families, and scope our claim as: *the
adversarial-detection application, the identification of the component bound
with the detection threshold N\*, and the resulting extraction-aggressiveness
versus isolation-cost tradeoff.* The mapping "N* from sequential detection
with wealth-limited informational lifetimes → component bound for a
minimum-edge-deletion problem" is the part I have not seen anywhere; the
graph problem downstream of that mapping is textbook-adjacent. (Nearest
thing to rule out before claiming even that: the network-interdiction
literature on disrupting distributed *sensor fusion* — check "interdiction"
+ "distributed detection"; I did not find this composition, but the search
was one afternoon, not a review.)

## 2. Step 2 — hardness. Known; reduction executed anyway.

NP-hardness is **already established** (Enright–Meeks: NP-complete even with
component bound 3; Lee: APX-hard even with bound 3 and max degree 4). Per the
brief, no new hardness proof is needed — but house rules require every claim
the paper states to have a runnable artifact, so the script *executes* a
self-contained folklore-grade reduction and checks both directions
exhaustively:

> **Reduction (Partition Into Triangles, Garey–Johnson GT11).** For s = 3
> (i.e. N* ∈ (3,4]): in any partition into parts of size ≤ 3, a part with c
> vertices keeps ≤ c edges if c = 3 (equality iff it is a triangle of G) and
> ≤ c − 1 edges if c ≤ 2. Summing: **kept ≤ n, with equality iff every part
> is a triangle**. Hence OPT(G,3) ≥ m − n always, and OPT(G,3) = m − n ⟺ G
> has a partition into triangles — which is NP-complete. ∎

Both the inequality and the iff were checked **exhaustively over all 32,768
graphs on 6 vertices** (4,106 of which have a triangle partition), plus
planted and random instances on 9 vertices. **[V: three reduction checks]** The same
counting with K_s in place of K₃ (kept ≤ n(s−1)/2, equality iff every part is
a K_s) reduces Partition-into-K_s (NP-complete for every fixed s ≥ 3;
Kirkpatrick & Hell, *SIAM J. Comput.* 12(3), 1983) to ISOLATION-CUT with
bound s, giving hardness **for every fixed s ≥ 3**; verified at s = 4, n = 8.
**[V]**

The hardness boundary is tight, and the easy side is worth stating because
communication graphs of interest may live there:

- **s = 1**: OPT = m (delete everything). Trivial.
- **s = 2**: surviving edges form a matching, so OPT = m − ν(G), maximum
  matching — polynomial. **[V: 25 random graphs]**
- **Forests**: an O(n·s²) knapsack-style DP on the tree is exact —
  polynomial. **[V: DP == brute force, 120 (tree,s) instances]**
- **Treewidth ≤ w**: O((ws)^{2w} n) exact (Enright–Meeks; cited, not
  re-implemented).

So the dichotomy for the paper: polynomial for s ≤ 2 and for tree-like
topologies; NP-hard and APX-hard from s = 3 up, already at max degree 4.
Since realistic N* is large (T2: N* ≈ C·ρ²/f² in the drag regime), the
relevant instances sit deep in the hard range *unless* the topology is
tree-like — which is exactly the topology a rational designer prefers (§4).

## 3. Step 3 — approximation with a provable bound.

**State of the art (cite, don't reprove): Lee's O(log s)-approximation.**
That is the algorithm to name as the best known guarantee, with the matching
message that a constant factor is impossible in general (APX-hardness above)
— so nobody should expect a PTAS from us or anyone.

**Practical algorithm with an elementary provable bound: BFS-peeling.**
(The brief suggested "greedy edge-cutting by degree"; pure highest-degree
cutting admits no obvious bound. The peeling variant does.)

> **ALG (greedy BFS-peel).** While some component C has |C| > s: take a BFS
> prefix S of exactly s vertices (a BFS prefix of a connected graph is
> connected), delete the boundary edges e(S, C∖S), and continue on the
> remaining pieces.

> **T3-approx.** On any graph with maximum degree Δ,
> ALG ≤ ((Δ−2)·s + 2) · OPT.
>
> *Proof.* (a) Each peel: Σ_{v∈S} deg(v) ≤ Δs, and S connected means ≥ s−1
> internal edges eat 2(s−1) endpoint-degrees, so the boundary has at most
> Δs − 2(s−1) = (Δ−2)s + 2 edges. (b) Peels in an original component of
> n₀ > s vertices: each removes exactly s vertices from the not-yet-finished
> pool, and peeling stops once ≤ s remain anywhere, so ≤ ⌊(n₀−1)/s⌋ =
> ⌈n₀/s⌉ − 1 peels. (c) By L1, OPT pays ≥ ⌈n₀/s⌉ − 1 on that component.
> Multiply (a)×(b) and compare with (c), component by component. ∎

All three proof obligations (validity, per-peel cut ≤ (Δ−2)s+2, peel count ≤
⌈n₀/s⌉−1) are instrumented and asserted on every instance in the suite, and
the end-to-end ratio ALG/OPT is compared against brute-force OPT on graphs up
to n = 12 and against the exact DP on 60-vertex trees. **[V: checks P-a..P-d
+ tree check]** Observed worst ratio: 3.0 in the small-graph suite (the
three-villages graph at s = 4) and 2.9 on 60-vertex trees — far below the
certificate, as expected; the bound is a worst-case guarantee, not a
forecast.

Honesty notes on this bound:

- It is a **(Δ, s)-dependent factor, not a constant**: for bounded-degree
  networks it reads O(s) = O(N*). Against Lee's O(log s) it is
  exponentially worse in guarantee — its virtues are that it is 20 lines,
  runs in O(m) time, needs no LP, and its proof is checkable by the test
  script. State both; recommend Lee for the theory, peeling for practice.
- I have not found this exact statement written down, but it is elementary
  and surely folklore; **no novelty claim**. (For Δ = 2 the bound is 2 and
  cycles show ratio → 2⁻: ALG = 2(⌈n/s⌉−1) vs OPT = ⌈n/s⌉. So the bound is
  tight at Δ = 2 and cannot be improved without using more structure.)

**A lower-bound counterpart — what isolation *costs* the designer.**

> **T3-floor (expansion).** Let φ(G) = min_{0<|A|≤n/2} e(A, V∖A)/|A| be the
> edge expansion. For any s ≤ n/2: OPT(G, s) ≥ φ(G)·n/2.
>
> *Proof.* WLOG (L0) the optimum deletes exactly the cross edges of a
> partition into parts of size ≤ s ≤ n/2. Each part C has original boundary
> ≥ φ|C|; each deleted edge borders exactly two parts. Sum over parts:
> 2·OPT ≥ φ·n. ∎

Checked on the whole suite; **tight on the Petersen graph** (φ = 1,
OPT(s=5) = 5 = φ·n/2 exactly — cut the five spokes). **[V: two checks]**

Together with L1 and T3-approx this sandwiches the designer's cost for
connected G:

    max( ⌈n/s⌉ − 1 ,  φ(G)·n/2·𝟙[s ≤ n/2] )  ≤  OPT  ≤  ((Δ−2)s + 2)(⌈n/s⌉ − 1).

## 4. Step 4 — the coupling to T2's N*, spelled out.

The component bound is not a free parameter; it is Phase 2's closed form:

    s(f, ρ; a, b, x) = ⌈N*⌉ − 1,

    N* = [Ī(a,b)/log(1/x)] · [−½log(1−ρ²) + f·log((1+ρ)/(1−ρ))]
                            / [(½+f)log(1+2f) + (½−f)log(1−2f)],
    Ī(a,b) = (1−b)log((1−b)/a) + b·log(b/(1−a)),

and in the drag regime f ≪ ρ/4: N* = C·ρ²/f²·[1 + 4f/ρ + ρ²/2 + …] with
C = Ī/(4log(1/x)) = 0.6876… at the Phase-1 design point. The script
recomputes N* independently and matches T2's constant *and* first-order
series, so the two phases cannot silently drift apart. **[V: series
cross-check; N\* strictly decreasing in f]**

**Economic reading.** Substituting the closed form into the L1 floor gives an
exact (no asymptotics) statement for connected G: since s < N*,

    OPT ≥ n/N* − 1  =  (f²/(C·ρ²))·n·(1 + O(f/ρ))  − 1        (drag regime).

So the designer's minimum severance bill grows **quadratically in the edge f**
— doubling the skim quadruples the isolation budget — up to the plateau
OPT ≤ (Δ−2)n + 2⌈n/s⌉ ≈ Δn. And on expanders the floor is φn/2 *independent
of f*: **against a well-connected population, any isolation at all
(s ≤ n/2, i.e. f ≳ ρ√(2C/n)) already costs Θ(n) edges.** Conversely on
tree-like topologies isolation is both cheap (OPT ≈ ⌈n/s⌉ − 1 on a path) and
exactly computable in polynomial time. The design lesson the paper can state:
*network expansion is a collective-security parameter — the agents' defense
is φ(G), the designer's friend is a spanning tree.* End-to-end on a concrete
12-agent example (three K₄ "villages" in a ring, ρ = 0.05): as f rises
0.004 → 0.08, N* falls 142 → 2, s falls below the village size, and
OPT climbs 0 → 2 → 3 → 21 = m, monotonically. **[V: designer curve; exact
floor; OPT(G,s) monotone in s]**

**Caveats that must travel with T3 (inherited from T2, plus one of its own):**

1. **(A-INFO), per component.** Pooling within a component assumes members'
   pre-ruin observations survive to detection time. Severing an edge is
   assumed to destroy *future* sharing but T3 additionally assumes no relay
   through ruined agents' archives across cut edges — i.e. information flows
   only along surviving edges. State this as (A-CUT): the cut kills the
   channel, not the members; components are the maximal pooling units.
2. **Evidence-budget, not operational.** N* is the mean-vs-mean threshold;
   the operational "P(warned in time) = ½" threshold is larger by a
   parameter-dependent factor: ≈1.35× at the knife-edge point ρ = 0.2,
   f = 0.05 (T2 §8), and 2.84× at the paper's experimental point ρ = 0.25,
   f = 0.01 (`llm-experiment/verify_pooled_Nstar.py`). Cutting to components
   < N* is therefore **conservative for the designer** (P(warn) is monotone in
   component size, and every component is below even the evidence-budget
   threshold — with that factor as margin). The *necessity* direction — how
   little cutting the designer could get away with — would need the
   operational threshold, which T2 bounds only empirically, point by point.
   T3 as stated is a sufficiency result.
3. **Per-component, not global.** With many components, each individually has
   P(warn) < ½, but the union over Θ(n/s) components of these small
   probabilities is not controlled by T3 and grows with n. The clean
   invariant T3 does guarantee is in expectation at the fluid horizon: no
   component ever accumulates the Ī(a,b) nats the decision costs. If the
   paper wants a global-probability guarantee, that is *new work* (needs the
   single-component P(warn) as a function of N/N*, then a union bound), not
   a remark.
4. **Regime and wealth notion.** Everything quantitative about s(f) uses T2,
   so: drag regime f ≪ ρ/4 for the ρ²/f² reading (exact closed form
   elsewhere in the T1 window), *typical* (log) wealth throughout. Mean-
   wealth agents give N* = Θ(ρ/f) and change the designer's cost curve from
   quadratic in f to linear.
5. **Circularity check.** s is defined from N*, which is defined from
   primitives (f, ρ, a, b, x) only; OPT is defined from (G, s). No quantity
   is defined in terms of itself; the designer curve is a genuine function
   f ↦ OPT(G, s(f)). (This is the check v1.0's ι* failed; it passes here by
   construction.)

## 5. Claim-to-check map

| claim in this file | check in `test_T3_isolation_cut.py` |
|---|---|
| L0 partition characterization | `L0: partition DP == raw deletion brute force` |
| cycle/star/K_n closed forms | three family checks |
| s=2 ⇔ matching (poly) | `s=2: OPT = m - max_matching` |
| tree DP exact (poly) | `trees: O(n s^2) DP == exact OPT` |
| PIT reduction, both directions | two exhaustive n=6 checks + n=9 |
| K_s route (every fixed s ≥ 3) | `s=4, n=8 ... Kirkpatrick-Hell` |
| T3-approx: peel cut / count / ratio | `(P-a)`–`(P-d)` + 60-vertex trees |
| T3-floor: OPT ≥ φn/2, tightness | expansion suite + Petersen |
| OPT monotone in s, endpoints | monotonicity check |
| s = ⌈N*⌉−1 semantics | integer semantics check |
| T2 consistency (constant + series) | series cross-check |
| N* ↓ in f; designer curve ↑ in f; exact floor | three Part-7 checks |

NP-hardness itself is not numerically checkable (it is a statement about all
algorithms); what is checked is that the *reduction instances behave exactly
as the proof asserts*, exhaustively at n = 6. The hardness conclusion then
rests on Garey–Johnson GT11 / Kirkpatrick–Hell plus the cited modern results.

## 6. Statement fit to be a theorem

> **T3 (isolation-cutting).** Fix primitives (f, ρ, a, b, x) with f ≪ ρ/4,
> assume (A-INFO) within components and (A-CUT) across cuts, wealth clocks in
> the typical (log) sense, and let N* be T2's closed form, s = ⌈N*⌉ − 1.
> Then the designer's minimum-severance problem is exactly the component
> order edge connectivity problem λ_c^{⌈N*⌉}(G) (= s-Edge Separator), and:
> (a) it is NP-hard, indeed APX-hard, already for N* ∈ (3,4] and maximum
>     degree 4 [Enright–Meeks 2018; Lee 2019 — cited, and the PIT reduction
>     is reproduced and machine-verified]; polynomial for s ≤ 2, forests,
>     and bounded treewidth;
> (b) greedy BFS-peeling achieves ALG ≤ ((Δ−2)s + 2)·OPT, and an
>     O(log s)-approximation exists [Lee 2019];
> (c) for connected G:  max(⌈n/s⌉ − 1, φ(G)·n/2·𝟙[s ≤ n/2]) ≤ OPT ≤
>     ((Δ−2)s + 2)(⌈n/s⌉ − 1); in particular OPT ≥ n/N* − 1 =
>     Θ(n·f²/ρ²) in the drag regime, while on expander families
>     (φ ≥ const) OPT = Θ(n) whenever s ≤ n/2.
>
> Part (a) is literature plus a verified reproduction; the contribution is
> the reduction of the isolation question to this problem, part (c)'s
> tradeoff read through N*, and the verified elementary bounds in (b)–(c).

Hypotheses that must travel with it: everything in §4's caveat list —
(A-INFO)/(A-CUT); designer-sufficiency (not necessity); per-component (not
global union) guarantee; drag regime and typical wealth for the quantitative
readings. Drop any one and the corresponding clause is false or unsupported,
not merely loose.

## 7. What T4 would need (not attempted here)

The Phase-3 brief's "graph partitioning hardness" is discharged above by
citation + reproduction. A genuine T4 would be one of: (i) the global
detection probability under fragmentation (caveat 3 — union over components,
needs P(warn | N) below threshold, which T2's inverse-Gaussian machinery can
likely deliver); (ii) the designer's joint optimization of f *and* the cut
(f now appears on both sides: extraction rate scales like fρ per agent-round
while the one-time isolation cost scales like f²n/ρ² — an interior optimum is
plausible, and entirely unverified, including which revenue notion — rate vs
total-until-ruin — is even the right one); (iii) dynamic/repeated
cutting as agents re-wire. None of these is started; none is claimed.
