"""
T3: the isolation-cutting problem -- formalization, hardness, approximation,
and the coupling to T2's closed-form N*.

Companion to DERIVATION_T3.md.  Run:  python3 test_T3_isolation_cut.py

PROBLEM (ISOLATION-CUT).  Agents sit on a communication graph G.  By T2, a
connected component that can pool >= N* agents' observations detects the
rigged mechanism before (fluid) ruin.  The designer deletes a minimum set of
edges so that every remaining component has FEWER than N* vertices, i.e. at
most  s := ceil(N*) - 1  vertices.

STEP-1 FINDING (literature -- stated here so the script is honest about what
it does and does not establish):  this graph problem is NOT new.  It is
  * "component order edge connectivity" lambda_c^(k) (Boesch-Gross-
    Kazmierczak-Suffel-Suhartomo 2006), k = ceil(N*);
  * "k-Edge Separator" / "Partitioning a graph into small pieces" (Lee,
    Math. Programming 2019): O(log k)-approx, APX-hard even k=3, max deg 4;
  * "Deleting edges to restrict the size of an epidemic" (Enright-Meeks,
    Algorithmica 2018): NP-complete even for h = 3; O((wh)^{2w} n) for
    treewidth w.
Therefore NOTHING in this file is a novelty claim about the graph problem.
What the script verifies is (i) the formalization lemmas we rely on, (ii) a
self-contained folklore-grade NP-hardness reduction (executed, both
directions, exhaustively on small graphs), (iii) a provable approximation
bound for a practical greedy, and (iv) the N* coupling, with T2's caveats.

Every claim in DERIVATION_T3.md that is marked [V] maps to a named check
below.  Checks are falsification attempts: brute force is the ground truth.
"""
import math
import random
import sys

RESULTS = []
def check(name, ok, detail=""):
    RESULTS.append((name, bool(ok)))
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f"  {detail}" if detail else ""))

def rule(t): print("\n" + "=" * 78 + f"\n{t}\n" + "=" * 78)

random.seed(20260830)

# ==========================================================================
# Graph utilities.  Vertices 0..n-1; edges = sorted tuples (u,v), u<v;
# adjacency also kept as bitmasks for the subset DP.
# ==========================================================================

def adjmask_of(n, edges):
    am = [0] * n
    for u, v in edges:
        am[u] |= 1 << v
        am[v] |= 1 << u
    return am

def components_of(n, edges, deleted=frozenset()):
    adj = [[] for _ in range(n)]
    for e in edges:
        if e not in deleted:
            u, v = e
            adj[u].append(v); adj[v].append(u)
    seen, comps = [False] * n, []
    for r in range(n):
        if seen[r]: continue
        stack, comp = [r], []
        seen[r] = True
        while stack:
            u = stack.pop(); comp.append(u)
            for w in adj[u]:
                if not seen[w]:
                    seen[w] = True; stack.append(w)
        comps.append(comp)
    return comps

def max_comp_size(n, edges, deleted=frozenset()):
    return max(len(c) for c in components_of(n, edges, deleted))

# ---- exact optimum via the partition characterization (Lemma L0) ---------
# OPT(G,s) = m - max{ sum of internal edges over partitions of V into parts
# of size <= s }.  Parts need NOT be connected.  DP over vertex subsets:
# the part containing the lowest-indexed remaining vertex is enumerated.
def opt_cut(n, edges, s):
    if s >= n: return 0
    am = adjmask_of(n, edges)
    size = 1 << n
    e_in = [0] * size            # edges internal to subset T
    pc = [0] * size              # popcount
    for T in range(1, size):
        low = (T & -T).bit_length() - 1
        rest = T ^ (1 << low)
        e_in[T] = e_in[rest] + bin(am[low] & rest).count("1")
        pc[T] = pc[rest] + 1
    g = [0] * size               # g[S] = max internal edges over partitions of S
    for S in range(1, size):
        vbit = S & -S
        rem = S ^ vbit
        best = 0
        U = rem
        while True:
            T = vbit | U
            if pc[T] <= s:
                val = e_in[T] + g[S ^ T]
                if val > best: best = val
            if U == 0: break
            U = (U - 1) & rem
        g[S] = best
    return len(edges) - g[size - 1]

# ---- raw brute force over deletion sets (ground truth for tiny m) --------
def opt_cut_raw(n, edges, s):
    m = len(edges)
    if max_comp_size(n, edges) <= s: return 0
    for k in range(1, m + 1):
        # iterate k-subsets of edges
        idx = list(range(k))
        while True:
            deleted = frozenset(edges[i] for i in idx)
            if max_comp_size(n, edges, deleted) <= s:
                return k
            # next combination
            for i in reversed(range(k)):
                if idx[i] != i + m - k:
                    idx[i] += 1
                    for j in range(i + 1, k):
                        idx[j] = idx[j - 1] + 1
                    break
            else:
                break
    return m

# ---- graph generators ----------------------------------------------------
def gnp(n, p):
    return [(u, v) for u in range(n) for v in range(u + 1, n) if random.random() < p]

def random_tree(n):
    edges = []
    for v in range(1, n):
        edges.append((random.randrange(v), v))
    return [tuple(sorted(e)) for e in edges]

def cycle(n):  return [(i, (i + 1) % n) for i in range(n - 1)] + [(0, n - 1)]
def star(n):   return [(0, i) for i in range(1, n)]
def complete(n): return [(u, v) for u in range(n) for v in range(u + 1, n)]

PETERSEN = ([(i, (i + 1) % 5) for i in range(5)]                 # outer C5
            + [(i, i + 5) for i in range(5)]                     # spokes
            + [(5 + i, 5 + (i + 2) % 5) for i in range(5)])      # inner pentagram
PETERSEN = [tuple(sorted(e)) for e in PETERSEN]

def three_villages():
    # three K4 "villages" joined in a ring by single edges; n = 12
    edges = []
    for b in range(3):
        vs = list(range(4 * b, 4 * b + 4))
        edges += [(u, v) for i, u in enumerate(vs) for v in vs[i + 1:]]
    edges += [(3, 4), (7, 8), (0, 11)]
    return [tuple(sorted(e)) for e in edges]

# ==========================================================================
rule("PART 0  LEMMA L0: partition characterization of OPT (the DP is the truth)")
# L0: the deletion problem equals: partition V into parts of size <= s,
# minimize cross edges (parts need not be connected).  Falsification: compare
# the partition DP against raw enumeration of deletion sets on small graphs.
# ==========================================================================

l0_instances = []
l0_instances += [(6, cycle(6)), (6, star(6)), (5, complete(5)), (6, complete(6))]
l0_instances += [(6, gnp(6, 0.5)) for _ in range(10)]
l0_instances += [(7, gnp(7, 0.35)) for _ in range(6)]
l0_instances += [(6, random_tree(6)) for _ in range(4)]

ok_l0, tested = True, 0
for n, edges in l0_instances:
    if len(edges) > 16: continue           # keep raw enumeration affordable
    for s in (1, 2, 3, 4):
        if s >= n: continue
        a, b_ = opt_cut(n, edges, s), opt_cut_raw(n, edges, s)
        tested += 1
        if a != b_:
            ok_l0 = False
            print(f"    MISMATCH n={n} s={s} DP={a} raw={b_} edges={edges}")
check("L0: partition DP == raw deletion brute force",
      ok_l0 and tested >= 60, f"{tested} (graph,s) instances")

# ==========================================================================
rule("PART 1  closed-form sanity on named families (falsifiable known values)")
# ==========================================================================

ok = True
for n in (5, 6, 8, 10):
    for s in range(1, n):
        want = math.ceil(n / s) if n > s else 0          # cycle: ceil(n/s)
        got = opt_cut(n, cycle(n), s)
        if got != want: ok = False; print(f"    cycle n={n} s={s}: {got} != {want}")
check("cycle C_n: OPT = ceil(n/s)  (one more than the generic floor)", ok)

ok = True
for n in (5, 7, 9):
    for s in range(1, n):
        want = n - s                                      # star: keep s-1 leaves
        got = opt_cut(n, star(n), s)
        if got != want: ok = False; print(f"    star n={n} s={s}: {got} != {want}")
check("star K_{1,n-1}: OPT = n - s", ok)

ok = True
for n in (5, 6, 7, 8):
    for s in range(1, n):
        q, r = divmod(n, s)
        want = n * (n - 1) // 2 - (q * s * (s - 1) // 2 + r * (r - 1) // 2)
        got = opt_cut(n, complete(n), s)
        if got != want: ok = False; print(f"    K_n n={n} s={s}: {got} != {want}")
check("complete K_n: OPT = C(n,2) - [floor(n/s)*C(s,2) + C(n mod s, 2)]", ok)

# ==========================================================================
rule("PART 2  polynomial cases: s<=2 is matching; trees are an O(n s^2) DP")
# ==========================================================================

# ---- s = 2: kept edges form a matching, so OPT = m - max_matching --------
def max_matching(n, edges):
    edges = list(edges)
    best = [0]
    def rec(i, used, size):
        if size + (len(edges) - i) // 1 <= best[0]:  # weak prune
            pass
        if i == len(edges):
            best[0] = max(best[0], size); return
        u, v = edges[i]
        if not (used >> u & 1) and not (used >> v & 1):
            rec(i + 1, used | 1 << u | 1 << v, size + 1)
        rec(i + 1, used, size)
    rec(0, 0, 0)
    return best[0]

ok, tested = True, 0
for _ in range(25):
    n = random.choice((6, 7, 8, 9))
    edges = gnp(n, 0.4)
    if not edges: continue
    tested += 1
    if opt_cut(n, edges, 2) != len(edges) - max_matching(n, edges):
        ok = False; print(f"    matching mismatch: {edges}")
check("s=2: OPT = m - max_matching(G)  (poly-time case)", ok and tested >= 20,
      f"{tested} random graphs")

# ---- trees: DP.  dp[v][c] = min cuts in v's subtree, comp containing v has c
def tree_opt(n, edges, s):
    adj = [[] for _ in range(n)]
    for u, v in edges:
        adj[u].append(v); adj[v].append(u)
    seen = [False] * n
    total = 0
    INF = float("inf")
    for root in range(n):
        if seen[root]: continue
        # iterative post-order
        order, parent = [], [-1] * n
        stack = [root]; seen[root] = True
        while stack:
            u = stack.pop(); order.append(u)
            for w in adj[u]:
                if not seen[w]:
                    seen[w] = True; parent[w] = u; stack.append(w)
        dp = [None] * n
        for u in reversed(order):
            cur = [INF] * (s + 1)
            cur[1] = 0                      # component = {u} so far
            for w in adj[u]:
                if parent[w] != u: continue
                child = dp[w]
                cbest = min(child[1:])      # cut the (u,w) edge
                new = [INF] * (s + 1)
                for a_ in range(1, s + 1):
                    if cur[a_] == INF: continue
                    if cur[a_] + cbest + 1 < new[a_]:
                        new[a_] = cur[a_] + cbest + 1
                    for b_ in range(1, s + 1 - a_):
                        if child[b_] == INF: continue
                        if cur[a_] + child[b_] < new[a_ + b_]:
                            new[a_ + b_] = cur[a_] + child[b_]
                cur = new
            dp[u] = cur
        total += min(dp[root][1:])
    return total

ok, tested = True, 0
for _ in range(30):
    n = random.choice((8, 10, 12))
    edges = random_tree(n)
    for s in (2, 3, 4, 5):
        tested += 1
        if tree_opt(n, edges, s) != opt_cut(n, edges, s):
            ok = False; print(f"    tree DP mismatch n={n} s={s}")
check("trees: O(n s^2) DP == exact OPT  (poly-time case)", ok and tested >= 100,
      f"{tested} (tree,s) instances")

# ==========================================================================
rule("PART 3  HARDNESS REDUCTION, executed: Partition-Into-Triangles <-> s=3")
# Known result (Enright-Meeks 2018: NP-complete even h=3; Lee 2019: APX-hard
# even k=3).  We do NOT claim novelty.  We execute the folklore reduction so
# the hardness claim in the paper rests on a runnable artifact:
#   kept edges <= n, with equality iff every part is a triangle of G
#   =>  OPT(G,3) >= m - n,  and  OPT(G,3) = m - n  <=>  G partitions into
#       triangles (Garey-Johnson GT11, NP-complete).
# Falsification: BOTH directions checked EXHAUSTIVELY on all 32768 graphs on
# 6 vertices, plus planted and random instances on 9 and 12 vertices.
# ==========================================================================

def has_Ks_partition(n, edges, s):
    if n % s: return False
    am = adjmask_of(n, edges)
    from itertools import combinations
    def rec(remaining):
        if not remaining: return True
        low = min(remaining)
        rest = [v for v in remaining if v != low]
        for group in combinations([v for v in rest if am[low] >> v & 1], s - 1):
            cand = (low,) + group
            if all(am[u] >> v & 1 for i, u in enumerate(cand) for v in cand[i+1:]):
                if rec(remaining - frozenset(cand)):
                    return True
        return False
    return rec(frozenset(range(n)))

n6 = 6
pairs6 = [(u, v) for u in range(n6) for v in range(u + 1, n6)]
ok_lb, ok_iff, cnt_pit = True, True, 0
for code in range(1 << 15):
    edges = [pairs6[i] for i in range(15) if code >> i & 1]
    m = len(edges)
    opt3 = opt_cut(n6, edges, 3)
    pit = has_Ks_partition(n6, edges, 3)
    if opt3 < m - n6:
        ok_lb = False
    if (opt3 == m - n6) != pit:
        ok_iff = False; print(f"    IFF fails: code={code}")
    cnt_pit += pit
check("s=3 exhaustive n=6 (32768 graphs): OPT >= m - n always", ok_lb)
check("s=3 exhaustive n=6: OPT = m - n  <=>  triangle partition exists",
      ok_iff, f"{cnt_pit} of 32768 graphs have a triangle partition")

# planted + random, n = 9
ok, tested = True, 0
for trial in range(60):
    n = 9
    if trial % 2 == 0:
        # planted: 3 disjoint triangles + random noise edges
        perm = list(range(n)); random.shuffle(perm)
        edges = set()
        for t in range(3):
            a_, b_, c_ = perm[3*t:3*t+3]
            edges |= {tuple(sorted((a_, b_))), tuple(sorted((b_, c_))),
                      tuple(sorted((a_, c_)))}
        for e in gnp(n, 0.25):
            edges.add(e)
        edges = sorted(edges)
    else:
        edges = gnp(n, 0.35)
    m = len(edges)
    opt3 = opt_cut(n, edges, 3)
    pit = has_Ks_partition(n, edges, 3)
    tested += 1
    if opt3 < m - n or (opt3 == m - n) != pit:
        ok = False; print(f"    n=9 fail: {edges}")
check("s=3 planted/random n=9: both directions of the reduction", ok and tested == 60,
      f"{tested} instances (planted instances all contain a partition by construction)")

# K_s generalization, s=4, n=8: kept <= n(s-1)/2, equality iff K_4-partition
ok, tested = True, 0
for trial in range(40):
    n, s = 8, 4
    if trial % 2 == 0:
        perm = list(range(n)); random.shuffle(perm)
        edges = set()
        for t in range(2):
            grp = perm[4*t:4*t+4]
            edges |= {tuple(sorted((u, v))) for i, u in enumerate(grp) for v in grp[i+1:]}
        for e in gnp(n, 0.2):
            edges.add(e)
        edges = sorted(edges)
    else:
        edges = gnp(n, 0.4)
    m = len(edges)
    opt4 = opt_cut(n, edges, s)
    ksp = has_Ks_partition(n, edges, s)
    tested += 1
    if opt4 < m - n * (s - 1) // 2 or (opt4 == m - n * (s - 1) // 2) != ksp:
        ok = False; print(f"    K4 fail: {edges}")
check("s=4, n=8: OPT >= m - n(s-1)/2 with equality <=> K_4-partition "
      "(Kirkpatrick-Hell route to hardness for every fixed s >= 3)",
      ok and tested == 40, f"{tested} instances")

# ==========================================================================
rule("PART 4  GREEDY BFS-PEELING and its provable factor  (Delta-2)s + 2")
# ALG: while a component has > s vertices, take a BFS prefix S of exactly s
# vertices and delete the boundary edges of S.  Proof obligations, each
# checked on every instance below:
#   (P-a) validity: final components all <= s;
#   (P-b) each peel cuts <= (Delta_C - 2)s + 2 edges  (Delta_C = max degree
#         of the ORIGINAL component; S is connected so >= s-1 internal edges);
#   (P-c) peels in a component of n0 > s vertices  <=  ceil(n0/s) - 1;
#   (P-d) OPT >= ceil(n0/s) - 1 per component  =>  ALG <= [(Delta-2)s+2] OPT.
# ==========================================================================

def greedy_peel(n, edges, s):
    adj = [set() for _ in range(n)]
    for u, v in edges:
        adj[u].add(v); adj[v].add(u)
    deg0 = [len(adj[v]) for v in range(n)]

    deleted = []
    peel_log = []            # (component_id, peel_cut, Delta_C)
    comp_peels = {}          # component_id -> (n0, Delta_C, n_peels)

    seen = [False] * n
    cid = 0
    for r in range(n):
        if seen[r]: continue
        stack, comp = [r], []
        seen[r] = True
        while stack:
            u = stack.pop(); comp.append(u)
            for w in adj[u]:
                if not seen[w]: seen[w] = True; stack.append(w)
        DeltaC = max((deg0[v] for v in comp), default=0)
        n0 = len(comp)
        n_peels = 0
        # work queue of sub-components (as lists) still possibly oversized
        work = [comp]
        while work:
            C = work.pop()
            if len(C) <= s: continue
            Cset = set(C)
            # BFS prefix of exactly s vertices from an arbitrary root
            root = C[0]
            order, q, inS = [root], [root], {root}
            while q and len(order) < s:
                u = q.pop(0)
                for w in adj[u]:
                    if w in Cset and w not in inS and len(order) < s:
                        inS.add(w); order.append(w); q.append(w)
                # (BFS prefix of a connected component is connected)
            S = inS
            cut = 0
            for u in list(S):
                for w in list(adj[u]):
                    if w in Cset and w not in S:
                        adj[u].discard(w); adj[w].discard(u)
                        deleted.append(tuple(sorted((u, w))))
                        cut += 1
            n_peels += 1
            peel_log.append((cid, cut, DeltaC))
            # recompute sub-components of C minus S
            restset = Cset - S
            visited = set()
            for v in restset:
                if v in visited: continue
                st, comp2 = [v], []
                visited.add(v)
                while st:
                    u = st.pop(); comp2.append(u)
                    for w in adj[u]:
                        if w in restset and w not in visited:
                            visited.add(w); st.append(w)
                work.append(comp2)
        comp_peels[cid] = (n0, DeltaC, n_peels)
        cid += 1
    return deleted, peel_log, comp_peels

suite = []
suite += [("cycle10", 10, cycle(10)), ("star9", 9, star(9)),
          ("K7", 7, complete(7)), ("petersen", 10, PETERSEN),
          ("villages", 12, three_villages())]
suite += [(f"gnp{i}", 9, gnp(9, p)) for i, p in enumerate((0.25, 0.4, 0.6))]
suite += [(f"gnp{i+3}", 11, gnp(11, p)) for i, p in enumerate((0.25, 0.45))]
suite += [(f"tree{i}", 12, random_tree(12)) for i in range(3)]

ok_valid = ok_peelcut = ok_peelcount = ok_ratio = True
worst_ratio, worst_at = 0.0, ""
for name, n, edges in suite:
    if not edges: continue
    for s in (2, 3, 4, 5):
        if s >= n: continue
        deleted, peel_log, comp_peels = greedy_peel(n, edges, s)
        # (P-a)
        if max_comp_size(n, edges, frozenset(deleted)) > s:
            ok_valid = False; print(f"    INVALID {name} s={s}")
        # (P-b)
        for cid_, cut, DC in peel_log:
            if cut > max(0, (DC - 2) * s + 2):
                ok_peelcut = False
                print(f"    peel cut {cut} > (Delta-2)s+2={(DC-2)*s+2} {name} s={s}")
        # (P-c)
        for cid_, (n0, DC, np_) in comp_peels.items():
            if n0 > s and np_ > math.ceil(n0 / s) - 1:
                ok_peelcount = False
                print(f"    peels {np_} > ceil(n0/s)-1 {name} s={s}")
        # (P-d): compare with exact OPT
        opt = opt_cut(n, edges, s)
        alg = len(deleted)
        Delta = max(len([1 for e in edges if v in e]) for v in range(n))
        bound = max(1, (Delta - 2) * s + 2)
        if opt == 0:
            if alg != 0: ok_ratio = False
            continue
        if alg > bound * opt:
            ok_ratio = False
            print(f"    ratio fail {name} s={s}: alg={alg} opt={opt} bound={bound}")
        r_ = alg / opt
        if r_ > worst_ratio: worst_ratio, worst_at = r_, f"{name},s={s}"
check("(P-a) greedy output valid (all components <= s), whole suite", ok_valid)
check("(P-b) every peel cuts <= (Delta_C - 2)s + 2 edges", ok_peelcut)
check("(P-c) peels per component <= ceil(n0/s) - 1", ok_peelcount)
check("(P-d) ALG <= [(Delta-2)s+2] * OPT on every instance", ok_ratio,
      f"worst observed ALG/OPT = {worst_ratio:.3f} at {worst_at} (bound is loose)")

# larger trees: greedy vs EXACT tree DP (no brute force needed)
ok, worst = True, 0.0
for _ in range(10):
    n = 60
    edges = random_tree(n)
    Delta = max(len([1 for e in edges if v in e]) for v in range(n))
    for s in (3, 5, 8):
        opt = tree_opt(n, edges, s)
        deleted, _, _ = greedy_peel(n, edges, s)
        alg = len(deleted)
        if opt == 0: continue
        bound = max(1, (Delta - 2) * s + 2)
        if alg > bound * opt: ok = False
        worst = max(worst, alg / opt)
check("greedy vs exact DP on 60-vertex trees stays within the bound", ok,
      f"worst ALG/OPT = {worst:.3f}")

# ==========================================================================
rule("PART 5  EXPANSION LOWER BOUND: OPT >= phi(G) * n / 2 for s <= n/2")
# phi(G) = min over 0<|A|<=n/2 of e(A, V-A)/|A| (edge expansion, brute force).
# Every final component C has |C| <= s <= n/2, so its ORIGINAL boundary is
# >= phi|C|; summing and halving (each cut edge borders exactly 2 components
# in the WLOG-optimal cross-edge solution) gives OPT >= phi * n/2.
# ==========================================================================

def edge_expansion(n, edges):
    am = adjmask_of(n, edges)
    best = float("inf")
    for A in range(1, 1 << n):
        ca = bin(A).count("1")
        if ca > n // 2: continue
        cut = 0
        for v in range(n):
            if A >> v & 1:
                cut += bin(am[v] & ~A & ((1 << n) - 1)).count("1")
        best = min(best, cut / ca)
    return best

ok, tested = True, 0
exp_suite = [("petersen", 10, PETERSEN), ("K7", 7, complete(7)),
             ("cycle10", 10, cycle(10)), ("villages", 12, three_villages())]
exp_suite += [(f"gnp{i}", 9, gnp(9, 0.5)) for i in range(4)]
for name, n, edges in exp_suite:
    if not edges: continue
    phi = edge_expansion(n, edges)
    for s in range(1, n // 2 + 1):
        opt = opt_cut(n, edges, s)
        tested += 1
        if opt + 1e-9 < phi * n / 2:
            ok = False; print(f"    expansion bound fails {name} s={s}: "
                              f"opt={opt} phi*n/2={phi*n/2:.2f}")
check("OPT >= phi(G)*n/2 for every s <= n/2, whole suite", ok and tested >= 30,
      f"{tested} (graph,s) instances")

phi_p = edge_expansion(10, PETERSEN)
opt_p = opt_cut(10, PETERSEN, 5)
check("Petersen: phi = 1, OPT(s=5) = 5 = phi*n/2 exactly (bound is tight)",
      abs(phi_p - 1.0) < 1e-12 and opt_p == 5, f"phi={phi_p}, OPT={opt_p}")

# ==========================================================================
rule("PART 6  MONOTONICITY: OPT(G,s) non-increasing in s (feasible sets nest)")
# ==========================================================================
ok = True
for name, n, edges in suite:
    if not edges: continue
    vals = [opt_cut(n, edges, s) for s in range(1, n + 1)]
    if any(vals[i] < vals[i + 1] for i in range(len(vals) - 1)):
        ok = False; print(f"    monotonicity fails on {name}: {vals}")
    if vals[-1] != 0 or vals[0] != len(edges):
        ok = False; print(f"    endpoints wrong on {name}: {vals}")
check("OPT(G,s) weakly decreasing in s; OPT(G,1)=m; OPT(G,n)=0", ok)

# ==========================================================================
rule("PART 7  COUPLING TO T2: s(f,rho) = ceil(N*) - 1, and the designer curve")
# N* is T2's closed form (evidence-budget threshold, mean-vs-mean, typical
# wealth, (A-INFO)).  Components must have FEWER than N* members:
# integer sizes  =>  size <= ceil(N*) - 1  in both the integer and
# non-integer cases.  T2's caveats travel with everything here.
# ==========================================================================

A_, B_, X_ = 0.05, 0.20, 0.5
def Nstar(f, rho, a=A_, b=B_, x=X_):
    Ibar = (1 - b) * math.log((1 - b) / a) + b * math.log(b / (1 - a))
    num = -0.5 * math.log(1 - rho * rho) + f * math.log((1 + rho) / (1 - rho))
    den = (0.5 + f) * math.log(1 + 2 * f) + (0.5 - f) * math.log(1 - 2 * f)
    return (Ibar / math.log(1 / x)) * num / den

# threshold semantics: "size < N*" == "size <= ceil(N*) - 1" over integers
ok = True
for Nst in (4.0, 4.2, 7.999, 32.5, 12.0, 1.0001):
    sbound = math.ceil(Nst) - 1
    for size in range(0, 40):
        if (size < Nst) != (size <= sbound):
            ok = False; print(f"    semantics fail N*={Nst} size={size}")
check("integer semantics: {size < N*} == {size <= ceil(N*) - 1}", ok)

# consistency with T2: N* = C rho^2/f^2 * [1 + 4f/rho + rho^2/2 + ...],
# C = 0.687603624... at the Phase-1 design point.  Checked against the FULL
# first-order correction from T2 section 5, not just the leading constant.
C_T2 = 0.687603624
ok = True
for rho in (0.05, 0.1, 0.2):
    f = rho / 400          # deep in the drag regime, 4f/rho = 0.01
    ratio = Nstar(f, rho) / (C_T2 * rho * rho / (f * f))
    expect = 1 + 4 * f / rho + rho * rho / 2
    if abs(ratio - expect) > 0.002:
        ok = False; print(f"    T2 series check fails rho={rho}: "
                          f"ratio={ratio:.5f} vs 1+4f/rho+rho^2/2={expect:.5f}")
check("N* matches T2's C*rho^2/f^2*[1+4f/rho+rho^2/2] in the drag regime "
      "(cross-validates against test_T2_Nstar_closed_form.py, incl. series)", ok)

# N* strictly decreasing in f across the T1 window => s(f) non-increasing
ok = True
for rho in (0.02, 0.05, 0.1, 0.2):
    fs = [rho * t for t in (0.01, 0.02, 0.05, 0.1, 0.25, 0.5, 1.0, 2.0)]
    Ns = [Nstar(f, rho) for f in fs]
    if any(Ns[i] <= Ns[i + 1] for i in range(len(Ns) - 1)):
        ok = False; print(f"    N* not decreasing in f at rho={rho}: {Ns}")
check("N*(f,rho) strictly decreasing in f (checked across drag AND tilt regimes)", ok)

# end-to-end designer curve on the three-villages graph:
# more aggressive f => smaller s => (weakly) more edges to sever
n_v, edges_v = 12, three_villages()
print("\n  designer curve, three-villages graph (n=12, 3 x K4 in a ring), rho=0.05:")
print(f"  {'f':>9} {'N*':>10} {'s':>4} {'OPT':>5}   {'greedy':>6}")
rho0 = 0.05
prev_opt, ok_mono, curve = -1, True, []
for f in (0.004, 0.006, 0.008, 0.010, 0.013, 0.018, 0.025, 0.04, 0.08):
    Nst = Nstar(f, rho0)
    sb = max(1, math.ceil(Nst) - 1)
    if sb >= n_v:
        opt = 0; alg = 0
    else:
        opt = opt_cut(n_v, edges_v, sb)
        alg = len(greedy_peel(n_v, edges_v, sb)[0])
    curve.append((f, Nst, sb, opt))
    if opt < prev_opt: ok_mono = False
    prev_opt = opt
    print(f"  {f:>9} {Nst:>10.2f} {min(sb, 99):>4} {opt:>5}   {alg:>6}")
check("designer curve: OPT(G, s(f)) weakly increasing in f (isolation gets "
      "monotonically costlier as extraction gets more aggressive)", ok_mono)

# the exact floor OPT >= n/N* - 1 for connected G (since s <= N*):
ok = True
for f, Nst, sb, opt in curve:
    if sb < n_v and opt + 1e-9 < n_v / Nst - 1:
        ok = False; print(f"    floor fails at f={f}")
check("exact floor OPT >= n/N* - 1 on the designer curve (connected G)", ok)

# --------------------------------------------------------------------------
rule("SUMMARY")
bad = [nm for nm, ok in RESULTS if not ok]
for nm, ok in RESULTS:
    print(f"  {'PASS' if ok else 'FAIL'}  {nm}")
print(f"\n  {len(RESULTS)-len(bad)}/{len(RESULTS)} checks passed.")
if bad:
    print("  OVERALL: FAIL"); sys.exit(1)
print("""
  OVERALL: PASS

  ISOLATION-CUT(G, N*) == component order edge connectivity lambda_c^(k)(G),
  k = ceil(N*)  ==  (ceil(N*)-1)-Edge Separator.   NOT a new problem:
  NP-complete even for N* in (3,4] (Enright-Meeks 2018), APX-hard even then
  (Lee 2019), O(log N*)-approximable (Lee 2019), poly for s<=2 / trees /
  bounded treewidth.  Verified here: the formalization lemmas, the executed
  reduction (exhaustive on n=6), the greedy factor (Delta-2)s+2, the
  expansion floor phi*n/2, and the coupling s(f,rho) = ceil(N*(f,rho)) - 1.
""")
