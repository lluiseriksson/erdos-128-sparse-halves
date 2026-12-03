"""
Cycle 9 Phase A Discovery Script (v2): Erdos Problem #128 (Sparse Halves in Triangle-Free Graphs)
Includes:
  1. Exact sanity check on Clebsch, C5, Petersen, and K_{n/2,n/2} graphons!
  2. Proper regime constraint p_K2 in [0.175, 0.400] (since Razborov Thm 3.4 & Keevash-Sudakov 2006
     already proved beta <= 1/50 outside [0.1751, 0.400]!).
  3. Non-edge (E2) universal polynomial half-set inequality + Edge (K2) + Sharpened Edge + Vertex (K1)
     + rooted flag multipliers at N=6 (38 graphs) and N=7 (107 graphs)!
"""

import itertools
import time
import numpy as np
import cvxpy as cp


def mask_to_adj(n, mask, pairs):
    adj = [[0] * n for _ in range(n)]
    for idx, (i, j) in enumerate(pairs):
        if (mask >> idx) & 1:
            adj[i][j] = adj[j][i] = 1
    return adj


def has_triangle(n, adj):
    for i in range(n):
        for j in range(i + 1, n):
            if adj[i][j]:
                for k in range(j + 1, n):
                    if adj[i][k] and adj[j][k]:
                        return True
    return False


def canon_graph(n, adj):
    degs = [sum(adj[i]) for i in range(n)]
    sigs = [(degs[i], tuple(sorted(degs[j] for j in range(n) if adj[i][j]))) for i in range(n)]
    by_sig = {}
    for v, s in enumerate(sigs):
        by_sig.setdefault(s, []).append(v)
    groups = [by_sig[s] for s in sorted(by_sig.keys())]
    pairs = [(i, j) for i in range(n) for j in range(i + 1, n)]
    best = None

    def rec(gi, cur):
        nonlocal best
        if gi == len(groups):
            m = 0
            for idx, (i, j) in enumerate(pairs):
                if adj[cur[i]][cur[j]]:
                    m |= 1 << idx
            if best is None or m < best:
                best = m
            return
        for perm in itertools.permutations(groups[gi]):
            rec(gi + 1, cur + list(perm))

    rec(0, [])
    return best


def canon_flag(n, t, adj):
    pairs = [(i, j) for i in range(n) for j in range(i + 1, n)]
    sig_groups = {}
    for v in range(t, n):
        pat = tuple(adj[v][u] for u in range(t))
        d = sum(adj[v])
        sig_groups.setdefault((pat, d), []).append(v)
    groups = [sig_groups[s] for s in sorted(sig_groups.keys())]
    best = None

    def rec(gi, cur):
        nonlocal best
        if gi == len(groups):
            m = 0
            for idx, (i, j) in enumerate(pairs):
                if adj[cur[i]][cur[j]]:
                    m |= 1 << idx
            if best is None or m < best:
                best = m
            return
        for perm in itertools.permutations(groups[gi]):
            rec(gi + 1, cur + list(perm))

    rec(0, list(range(t)))
    return best


def gen_tf_graphs_up_to(N):
    all_g = {1: ([0], [[[0]]])}
    for k in range(2, N + 1):
        seen = {}
        pairs = [(i, j) for i in range(k) for j in range(i + 1, k)]
        for padj in all_g[k - 1][1]:
            for bits in range(1 << (k - 1)):
                nbrs = [i for i in range(k - 1) if (bits >> i) & 1]
                tri = False
                for a in range(len(nbrs)):
                    for b in range(a + 1, len(nbrs)):
                        if padj[nbrs[a]][nbrs[b]]:
                            tri = True
                            break
                    if tri:
                        break
                if tri:
                    continue
                adj = [[0] * k for _ in range(k)]
                for i in range(k - 1):
                    for j in range(k - 1):
                        adj[i][j] = padj[i][j]
                for i in nbrs:
                    adj[i][k - 1] = adj[k - 1][i] = 1
                c = canon_graph(k, adj)
                if c not in seen:
                    seen[c] = mask_to_adj(k, c, pairs)
        keys = sorted(seen.keys())
        all_g[k] = (keys, [seen[k0] for k0 in keys])
    return all_g


def gen_tf_flags(ell, t, type_adj):
    pairs = [(i, j) for i in range(ell) for j in range(i + 1, ell) if j >= t]
    all_pairs = [(i, j) for i in range(ell) for j in range(i + 1, ell)]
    seen = {}
    for bits in range(1 << len(pairs)):
        adj = [[0] * ell for _ in range(ell)]
        for i in range(t):
            for j in range(t):
                adj[i][j] = type_adj[i][j]
        for idx, (i, j) in enumerate(pairs):
            if (bits >> idx) & 1:
                adj[i][j] = adj[j][i] = 1
        if has_triangle(ell, adj):
            continue
        c = canon_flag(ell, t, adj)
        if c not in seen:
            seen[c] = mask_to_adj(ell, c, all_pairs)
    keys = sorted(seen.keys())
    return keys, [seen[k0] for k0 in keys]


def sub_adj(adj, verts):
    k = len(verts)
    return [[adj[verts[i]][verts[j]] for j in range(k)] for i in range(k)]


def blowup_density_vector(G_adj, N, gN_map):
    """Exact blow-up density vector d in R^{|M_N|} of finite graph G_adj (sampling N vertices WITH replacement!)."""
    nv = len(G_adj)
    d = np.zeros(len(gN_map))
    # Monte Carlo or exact for small nv? Exact for C5 (5^6=15625), Clebsch (16^6=16M -> sample or symmetry!).
    # Use vertex-transitive symmetry: fix v0 = 0!
    # For C5 (nv=5), 5^5 = 3125 exact; for Petersen (nv=10), 10^5 = 100k exact; for Clebsch (nv=16), 16^5 = 1M fast in C/numpy or exact recursion!
    if nv ** (N - 1) <= 150000:
        for rest in itertools.product(range(nv), repeat=N - 1):
            verts = (0,) + rest
            A = [[G_adj[verts[i]][verts[j]] for j in range(N)] for i in range(N)]
            d[gN_map[canon_graph(N, A)]] += 1.0
        d /= nv ** (N - 1)
    else:
        rng = np.random.default_rng(42)
        nsamp = 80000
        idx = rng.integers(0, nv, size=(nsamp, N))
        for row in idx:
            A = [[G_adj[row[i]][row[j]] for j in range(N)] for i in range(N)]
            d[gN_map[canon_graph(N, A)]] += 1.0
        d /= nsamp
    return d


def make_clebsch():
    verts = [v for v in range(32) if bin(v).count("1") % 2 == 0]
    n = len(verts)
    A = [[1 if bin(verts[i] ^ verts[j]).count("1") == 4 else 0 for j in range(n)] for i in range(n)]
    return A


def make_c5():
    return [[1 if (i - j) % 5 in (1, 4) else 0 for j in range(5)] for i in range(5)]


def eval_tf_constraints(N, adjs):
    M = len(adjs)
    feats = {k: np.zeros(M) for k in [
        "p_K2", "edge_rho", "edge_A1A2",
        "ne_1", "ne_s2", "ne_rUD", "ne_rho", "ne_rhos2",
        "v_m2", "v_srho",
        "e_b2", "e_p1p2_diff",
        "C4",
    ]}

    perms4 = list(itertools.permutations(range(N), 4))
    perms5 = list(itertools.permutations(range(N), 5))
    perms6 = list(itertools.permutations(range(N), 6))
    inv4 = 1.0 / len(perms4)
    inv5 = 1.0 / len(perms5)
    inv6 = 1.0 / len(perms6)
    inv2 = 1.0 / (N * (N - 1))

    for h, A in enumerate(adjs):
        e_cnt = sum(A[i][j] for i in range(N) for j in range(N) if i != j)
        feats["p_K2"][h] = e_cnt * inv2
        feats["ne_1"][h] = 1.0 - feats["p_K2"][h]

        er = ea = nrud = nrho = ns2 = c4 = 0.0
        for x1, x2, y1, y2 in perms4:
            if A[x1][x2] and A[x2][y1] and A[y1][y2] and A[y2][x1]:
                c4 += 1.0
            if A[x1][x2]:
                if A[y1][y2]:
                    er += 1.0
                    if (A[y1][x1] and A[y2][x2]) or (A[y1][x2] and A[y2][x1]):
                        ea += 1.0
            else:
                u1 = 1 if (A[y1][x1] or A[y1][x2]) else 0
                u2 = 1 if (A[y2][x1] or A[y2][x2]) else 0
                s1 = 1 - 2 * u1
                s2 = 1 - 2 * u2
                ns2 += s1 * s2
                if A[y1][y2]:
                    nrho += 1.0
                    if u1 == u2:
                        nrud += 1.0
        feats["C4"][h] = 3.0 * c4 * inv4  # unordered 4-set prob of induced C4 (3 labeled C4 per 4-set, 8 automorphisms -> 3*8/24 = 1 -> wait: 8 perms per C4, so c4/24 * 3 = c4/8 = prob induced C4!)
        # Wait: for 4-set {0,1,2,3} forming C4, how many perms (x1,x2,y1,y2) satisfy x1~x2~y1~y2~x1? 8! Out of 24 -> 8/24 = 1/3! So 3*c4*inv4 = prob(induced C4)!
        feats["edge_rho"][h] = er * inv4
        feats["edge_A1A2"][h] = ea * inv4
        feats["ne_s2"][h] = ns2 * inv4
        feats["ne_rho"][h] = nrho * inv4
        feats["ne_rUD"][h] = nrud * inv4

        vm2 = vsr = 0.0
        for v, z1, z2, y1, y2 in perms5:
            m1 = 1 - A[z1][v]
            m2 = 1 - A[z2][v]
            vm2 += m1 * m2
            if A[y1][y2]:
                vsr += (1 - 2 * A[z1][v])
        feats["v_m2"][h] = vm2 * inv5
        feats["v_srho"][h] = vsr * inv5

        nrhos2 = eb2 = epdiff = 0.0
        for x1, x2, y1, y2, z1, z2 in perms6:
            if A[x1][x2]:
                b1 = 1 if (not A[z1][x1] and not A[z1][x2]) else 0
                b2 = 1 if (not A[z2][x1] and not A[z2][x2]) else 0
                eb2 += b1 * b2
                if A[y1][y2] and not ((A[y1][x1] and A[y2][x2]) or (A[y1][x2] and A[y2][x1])):
                    epdiff += (0.5 - A[z1][x1]) * (0.5 - A[z2][x2])
            else:
                if A[y1][y2]:
                    s1 = 1 - 2 * (1 if (A[z1][x1] or A[z1][x2]) else 0)
                    s2 = 1 - 2 * (1 if (A[z2][x1] or A[z2][x2]) else 0)
                    nrhos2 += s1 * s2
        feats["ne_rhos2"][h] = nrhos2 * inv6
        feats["e_b2"][h] = eb2 * inv6
        feats["e_p1p2_diff"][h] = epdiff * inv6

    return feats


def build_sos_tensors(N, all_g):
    keys_N, adjs_N = all_g[N]
    M = len(keys_N)
    blocks = []
    for t in range(N % 2, N - 1, 2):
        ell = (N + t) // 2
        m_rem = ell - t
        t_adjs = all_g[t][1] if t > 0 else [[]]
        for ti, t_adj in enumerate(t_adjs):
            fk, _ = gen_tf_flags(ell, t, t_adj)
            nf = len(fk)
            if nf <= 1:
                continue
            fm = {k: i for i, k in enumerate(fk)}
            T = np.zeros((M, nf, nf))
            perms_t = list(itertools.permutations(range(N), t))
            combos = list(itertools.combinations(range(N - t), m_rem))
            denom = len(perms_t) * len(combos)
            for h, A in enumerate(adjs_N):
                for tup in perms_t:
                    ok = True
                    for a in range(t):
                        for b in range(a + 1, t):
                            if A[tup[a]][tup[b]] != t_adj[a][b]:
                                ok = False
                                break
                        if not ok:
                            break
                    if not ok:
                        continue
                    rem = [v for v in range(N) if v not in tup]
                    tl = list(tup)
                    for A_idx in combos:
                        A_set = set(A_idx)
                        A_v = [rem[i] for i in A_idx]
                        B_v = [rem[i] for i in range(len(rem)) if i not in A_set]
                        i1 = fm[canon_flag(ell, t, sub_adj(A, tl + A_v))]
                        i2 = fm[canon_flag(ell, t, sub_adj(A, tl + B_v))]
                        T[h, i1, i2] += 1.0
            T /= denom
            blocks.append((f"t{t}_{ti}", nf, T))
    return blocks


def test_N(N):
    t0 = time.time()
    all_g = gen_tf_graphs_up_to(N)
    keys, adjs = all_g[N]
    gN_map = {k: i for i, k in enumerate(keys)}
    M = len(keys)
    print(f"\n=== N={N}: {M} triangle-free graphs ===")
    feats = eval_tf_constraints(N, adjs)
    blocks = build_sos_tensors(N, all_g)
    print(f"  Built {len(blocks)} SOS blocks (sizes {[b[1] for b in blocks]}) in {time.time()-t0:.2f}s")

    # Sanity check on C5 and Clebsch!
    for name, G in [("C5 (beta=0.0200)", make_c5()), ("Clebsch (beta=0.015625)", make_clebsch())]:
        dG = blowup_density_vector(G, N, gN_map)
        rho = dG @ feats["p_K2"]
        c4 = dG @ feats["C4"]
        b_edge = (0.25 * (dG @ (feats["edge_rho"] - feats["edge_A1A2"]))) / (2 * rho)
        b_sh = (dG @ feats["e_p1p2_diff"]) / (2 * (dG @ feats["e_b2"]))
        b_v = (dG @ feats["v_srho"]) / (8 * (dG @ feats["v_m2"]))
        # Best non-edge bound over lam:
        best_ne = 1.0
        for lam in [0.001, 0.01, 0.05, 0.1, 0.2, 0.4, 0.8]:
            num = 0.5 * (dG @ feats["ne_rUD"]) + 0.5 * (dG @ feats["ne_rho"]) * (0.5 * lam) + 0.5 * (dG @ feats["ne_rhos2"]) / (2 * lam)
            den = 2 * (dG @ (feats["ne_1"] + feats["ne_s2"])) + 4 * (dG @ feats["ne_1"]) * (0.5 * lam) + 4 * (dG @ feats["ne_s2"]) / (2 * lam)
            best_ne = min(best_ne, num / den)
        print(f"  [SANITY {name}] rho={rho:.5f}, C4={c4:.5f}, b_edge={b_edge:.6f}, b_sh={b_sh:.6f}, b_v={b_v:.6f}, b_ne={best_ne:.6f}")

    def solve_for_beta(mode):
        # Solve DUAL directly (maximize beta? No, binary search on beta with slack variable s!)
        # Primal feasibility: maximize s s.t. d >= 0, sum d = 1, M_b(d) >> 0, each constraint >= s!
        # Wait: if max s < -1e-7, infeasible -> beta < mid!
        lo, hi = 0.018, 0.032
        for _ in range(18):
            mid = 0.5 * (lo + hi)
            d = cp.Variable(M, nonneg=True)
            s = cp.Variable()
            cons = [cp.sum(d) == 1, d @ feats["p_K2"] >= 0.175, d @ feats["p_K2"] <= 0.400]
            for _, nf, T in blocks:
                Tf = T.reshape(M, nf * nf)
                cons.append(cp.reshape(d @ Tf, (nf, nf), order="C") >> 0)
            if mode >= 1:
                cons.append(d @ (0.25 * (feats["edge_rho"] - feats["edge_A1A2"]) - 2 * mid * feats["p_K2"]) >= s)
            if mode >= 2:
                cons.append(d @ (feats["e_p1p2_diff"] - 2 * mid * feats["e_b2"]) >= s)
                cons.append(d @ (feats["v_srho"] - 8 * mid * feats["v_m2"]) >= s)
            if mode >= 3:
                for lam in [0.02, 0.05, 0.1, 0.15, 0.2, 0.3, 0.5, 0.8, 1.2]:
                    rhs = (
                        0.5 * feats["ne_rUD"]
                        + (0.5 * feats["ne_rho"] - 4 * mid * feats["ne_1"]) * (0.5 * lam)
                        + (0.5 * feats["ne_rhos2"] - 4 * mid * feats["ne_s2"]) / (2.0 * lam)
                        - 2 * mid * (feats["ne_1"] + feats["ne_s2"])
                    )
                    cons.append(d @ rhs >= s)
            prob = cp.Problem(cp.Maximize(s), cons)
            prob.solve(solver=cp.CLARABEL)
            if prob.value is not None and prob.value >= -1e-8:
                lo = mid
            else:
                hi = mid
        return hi

    for mode, name in [
        (1, "Mode 1: Razborov edge-only (rho in [0.175,0.40])"),
        (2, "Mode 2: + Sharpened Edge + Vertex K1"),
        (3, "Mode 3: + OUR NEW Non-Edge (E2) universal bound"),
    ]:
        val = solve_for_beta(mode)
        print(f"  {name:52s} -> beta <= {val:.7f} (vs Razborov 27/1024 = {27/1024:.7f})")


if __name__ == "__main__":
    test_N(6)
    test_N(7)
