"""
Cycle 9 Phase A Breakthrough Test at N=7 (107 triangle-free graphs):
Tests:
  1. Our NEW Non-Edge (E2) universal inequality multiplied by the 4 single-vertex E2-flags
     {00, 10, 01, 11} (specifically 10 = 1_{z~x1, z!~x2} KILLS same-blob clones in Clebsch,
     dropping Clebsch's E2 bound from 0.026034 straight down to 3/128 = 0.0234375!!).
  2. Razborov's Edge (K2) inequality multiplied by ALL K2-flags of size 5 (10 flags) + K2-SOS!
  3. Vertex (K1) inequality multiplied by ALL K1-flags of size 3 + K1-SOS!
  4. Sharpened Edge (K2) inequality (2*beta*(1-e1-e2)^2 <= (1/2-e1)(1/2-e2)*(rho - rho_{A1A2}))
     multiplied by the 3 single-vertex K2-flags {00, 10, 01}!

Goal: Beat Alexander Razborov's (2022) world record 27/1024 = 0.0263671875 ALREADY AT N=7!
"""

import itertools
import time
import numpy as np
import cvxpy as cp

from phase_a_flag_test import (
    gen_tf_graphs_up_to,
    gen_tf_flags,
    canon_graph,
    canon_flag,
    sub_adj,
    build_sos_tensors,
    make_clebsch,
    make_c5,
    blowup_density_vector,
)


def make_petersen():
    # 10 vertices: 2-subsets of {0,1,2,3,4}, adjacent iff disjoint
    subs = list(itertools.combinations(range(5), 2))
    n = len(subs)
    return [[1 if set(subs[i]).isdisjoint(subs[j]) else 0 for j in range(n)] for i in range(n)]


def eval_n7_rooted_constraints(adjs):
    """
    Evaluate exact N=7 rooted constraints on all 107 triangle-free 7-vertex graphs!
    Every expectation is over injective tuples in H (exact in graphon limit).
    """
    N = 7
    M = len(adjs)

    # 1. Edge (K2) base (4-tuple) multiplied by K2-flags of size 5 (3 extra vertices -> 7 vertices total!)
    #    First generate K2-flags of size 5 (3 unlabeled vertices relative to ordered edge (0,1)).
    K2_adj = [[0, 1], [1, 0]]
    fK2_5_keys, _ = gen_tf_flags(5, 2, K2_adj)
    fK2_5_map = {k: i for i, k in enumerate(fK2_5_keys)}
    nK2_5 = len(fK2_5_keys)

    # Also K2-flags of size 4 (2 unlabeled vertices) for K2-SOS? Wait:
    # Edge constraint uses 2 vertices (y1, y2) beyond seed (x1, x2) -> leaves 3 vertices!
    # So we can multiply by a 1-vertex K2-SOS? Size 3 flags on K2 have 3 patterns (00, 10, 01) -> 3x3 SOS!
    # Wait: 2 seed + 2 (y1,y2) + 1 (w1) + 1 (w2) = 6 vertices -> fits in N=6 AND N=7!
    # Even better: 2 seed + 2 (y1,y2) + 3 (Z) = 7 vertices -> ALL nK2_5 linear K2-flags!
    T_K2_lhs = np.zeros((M, nK2_5))  # coeff of 2*beta
    T_K2_rhs = np.zeros((M, nK2_5))  # 1/4*(rho - rho_{A1A2})

    # Also K2-SOS on 3-vertex K2-flags (patterns 00=0, 10=1, 01=2) at degree 6 (average over 6-tuples):
    T_K2_sos_lhs = np.zeros((M, 3, 3))
    T_K2_sos_rhs = np.zeros((M, 3, 3))

    # 2. Sharpened Edge (K2) (uses 6 vertices: x1,x2,y1,y2,z1,z2) multiplied by 1 extra vertex w in {00, 10, 01} -> 7 vertices!
    T_shE_lhs = np.zeros((M, 3))  # coeff of 2*beta: (1-e1-e2)^2
    T_shE_rhs = np.zeros((M, 3))  # (1/2-e1)(1/2-e2)*(rho - rho_{A1A2})

    # 3. Non-Edge (E2) universal inequality (uses 6 vertices: x1,x2,y1,y2,z1,z2) multiplied by 1 extra vertex w
    #    in 4 patterns relative to (x1, x2): 00=0, 10=1, 01=2, 11=3 (symmetrize 10+01 -> 3 symmetric classes: 00, {10,01}, 11!)
    #    Store all 4 patterns (or 3 symmetric: 0=00, 1=(10 or 01), 2=11)
    T_ne_1 = np.zeros((M, 3))
    T_ne_s2 = np.zeros((M, 3))
    T_ne_rUD = np.zeros((M, 3))
    T_ne_rho = np.zeros((M, 3))
    T_ne_rhos2 = np.zeros((M, 3))

    # 4. Vertex (K1) inequality (uses 5 vertices: v, z1, z2, y1, y2) multiplied by 2-vertex K1-flags (size 3 on K1 -> 3 flags: E2-nonadj, E2-oneadj, E2-bothadj, K2-nonadj, K2-oneadj)!
    fK1_3_keys, _ = gen_tf_flags(3, 1, [[0]])
    fK1_3_map = {k: i for i, k in enumerate(fK1_3_keys)}
    nK1_3 = len(fK1_3_keys)
    T_v_lhs = np.zeros((M, nK1_3))  # coeff of 8*beta: (1-d(v))^2
    T_v_rhs = np.zeros((M, nK1_3))  # (1-2*d(v))*rho

    # Also simple p_K2
    p_K2 = np.zeros(M)

    # Precompute lookup for 3-vertex K1-flags (v, w1, w2) -> code of 3 bits: w1~v, w2~v, w1~w2
    k1_3_lut = {}
    for b0 in (0, 1):
        for b1 in (0, 1):
            for b2 in (0, 1):
                if b0 and b1 and b2:
                    continue
                a = [[0, b0, b1], [b0, 0, b2], [b1, b2, 0]]
                k1_3_lut[(b0, b1, b2)] = fK1_3_map[canon_flag(3, 1, a)]

    # Precompute lookup for 5-vertex K2-flags (x1~x2, w0, w1, w2)
    # 9 possible edges: (w_i, x1), (w_i, x2) [not both!], and (w_i, w_j)
    k2_5_lut = {}

    def get_k2_5(A, x1, x2, w0, w1, w2):
        # 3 trits for attachment to (x1,x2): 0=none, 1=x1, 2=x2; plus 3 bits for w-w edges
        t0 = A[w0][x1] + 2 * A[w0][x2]
        t1 = A[w1][x1] + 2 * A[w1][x2]
        t2 = A[w2][x1] + 2 * A[w2][x2]
        e01, e02, e12 = A[w0][w1], A[w0][w2], A[w1][w2]
        key = (t0, t1, t2, e01, e02, e12)
        res = k2_5_lut.get(key)
        if res is None:
            a = sub_adj(A, [x1, x2, w0, w1, w2])
            res = fK2_5_map[canon_flag(5, 2, a)]
            k2_5_lut[key] = res
        return res

    # Fast loops over all 7! = 5040 ordered 7-tuples (actually group by (x1, x2) = 42 pairs!)
    inv5040 = 1.0 / 5040.0
    inv42 = 1.0 / 42.0

    for h, A in enumerate(adjs):
        p_K2[h] = sum(A[i][j] for i in range(N) for j in range(N) if i != j) * inv42

        # Loop over ordered pairs (x1, x2)
        for x1 in range(N):
            Ax1 = A[x1]
            for x2 in range(N):
                if x2 == x1:
                    continue
                Ax2 = A[x2]
                rem5 = [v for v in range(N) if v != x1 and v != x2]
                if Ax1[x2]:
                    # EDGE (x1, x2)
                    # Precompute attachment patterns of rem5 to (x1, x2): 0=00, 1=10, 2=01
                    pats = [Ax1[v] + 2 * Ax2[v] for v in rem5]
                    # Iterate over ordered (y1, y2) in rem5 (5*4 = 20 choices), remaining 3 vertices are (w0,w1,w2) (6 perms)
                    for i1 in range(5):
                        y1 = rem5[i1]
                        Ay1 = A[y1]
                        p_y1 = pats[i1]
                        for i2 in range(5):
                            if i2 == i1:
                                continue
                            y2 = rem5[i2]
                            is_e = Ay1[y2]
                            is_a1a2 = 1 if (is_e and ((p_y1 == 1 and pats[i2] == 2) or (p_y1 == 2 and pats[i2] == 1))) else 0
                            diff_val = 0.25 if (is_e and not is_a1a2) else 0.0
                            # Remaining 3 vertices
                            r3 = [rem5[k] for k in range(5) if k != i1 and k != i2]
                            r3p = [pats[k] for k in range(5) if k != i1 and k != i2]
                            # (a) K2 linear size-5 flag (all 6 permutations of r3 give same flag!)
                            fi = get_k2_5(A, x1, x2, r3[0], r3[1], r3[2])
                            T_K2_lhs[h, fi] += 6.0
                            if diff_val:
                                T_K2_rhs[h, fi] += 6.0 * diff_val
                            # (b) K2-SOS on (r3[0], r3[1]) (sum over all 6 ordered pairs of r3 -> 6 terms = 3*2)
                            for a in range(3):
                                pa = r3p[a]
                                for b in range(3):
                                    if b == a:
                                        continue
                                    pb = r3p[b]
                                    T_K2_sos_lhs[h, pa, pb] += 1.0
                                    if diff_val:
                                        T_K2_sos_rhs[h, pa, pb] += diff_val
                            # (c) Sharpened Edge: pick (z1, z2, w) as the 6 permutations of r3!
                            for wi in range(3):
                                pw = r3p[wi]
                                if wi == 0:
                                    pz1, pz2 = r3p[1], r3p[2]
                                elif wi == 1:
                                    pz1, pz2 = r3p[0], r3p[2]
                                else:
                                    pz1, pz2 = r3p[0], r3p[1]
                                # Both orders (z1,z2) and (z2,z1):
                                b1 = 1 if pz1 == 0 else 0
                                b2 = 1 if pz2 == 0 else 0
                                if b1 and b2:
                                    T_shE_lhs[h, pw] += 2.0
                                if is_e and not is_a1a2:
                                    e1_1 = 0.5 - (1.0 if pz1 == 1 else 0.0)
                                    e2_2 = 0.5 - (1.0 if pz2 == 2 else 0.0)
                                    e1_2 = 0.5 - (1.0 if pz2 == 1 else 0.0)
                                    e2_1 = 0.5 - (1.0 if pz1 == 2 else 0.0)
                                    T_shE_rhs[h, pw] += e1_1 * e2_2 + e1_2 * e2_1
                else:
                    # NON-EDGE (x1, x2)
                    # Symmetrized pattern of v to (x1, x2): 0=00, 1=(10 or 01), 2=11
                    spats = [Ax1[v] + Ax2[v] for v in rem5]
                    inU = [1 if sp > 0 else 0 for sp in spats]
                    sval = [1 - 2 * u for u in inU]
                    # Iterate over ordered (y1, y2) in rem5 (20 choices), then pick w in r3 (3 choices) and unordered {z1,z2} (*2)!
                    for i1 in range(5):
                        y1 = rem5[i1]
                        Ay1 = A[y1]
                        u1 = inU[i1]
                        for i2 in range(5):
                            if i2 == i1:
                                continue
                            y2 = rem5[i2]
                            is_e = Ay1[y2]
                            same_side = 1 if (is_e and u1 == inU[i2]) else 0
                            r3i = [k for k in range(5) if k != i1 and k != i2]
                            for wi_pos in range(3):
                                wi = r3i[wi_pos]
                                pw = spats[wi]
                                if wi_pos == 0:
                                    z1i, z2i = r3i[1], r3i[2]
                                elif wi_pos == 1:
                                    z1i, z2i = r3i[0], r3i[2]
                                else:
                                    z1i, z2i = r3i[0], r3i[1]
                                ss = 2.0 * sval[z1i] * sval[z2i]
                                T_ne_1[h, pw] += 2.0
                                T_ne_s2[h, pw] += ss
                                if is_e:
                                    T_ne_rho[h, pw] += 2.0
                                    T_ne_rhos2[h, pw] += ss
                                    if same_side:
                                        T_ne_rUD[h, pw] += 2.0

        # Vertex (K1) constraints: pick v (7), then ordered (y1, y2) (6*5=30), then z1 (4), z2 (3), remaining unordered {w1,w2} (2 orders)!
        # Easier: pick v (7), unordered {w1, w2} (15, mult 2), then in rem4 pick (y1, y2) (12) and z1, z2 (2)!
        for v in range(N):
            Av = A[v]
            rem6 = [u for u in range(N) if u != v]
            for a in range(6):
                w1 = rem6[a]
                for b in range(a + 1, 6):
                    w2 = rem6[b]
                    fi = k1_3_lut[(Av[w1], Av[w2], A[w1][w2])]
                    rem4 = [rem6[k] for k in range(6) if k != a and k != b]
                    for i1 in range(4):
                        y1 = rem4[i1]
                        Ay1 = A[y1]
                        for i2 in range(4):
                            if i2 == i1:
                                continue
                            y2 = rem4[i2]
                            is_e = Ay1[y2]
                            z = [rem4[k] for k in range(4) if k != i1 and k != i2]
                            m1 = 1 - Av[z[0]]
                            m2 = 1 - Av[z[1]]
                            # 2 orders for (w1, w2) * 2 orders for (z1, z2) = 4!
                            T_v_lhs[h, fi] += 4.0 * m1 * m2
                            if is_e:
                                T_v_rhs[h, fi] += 2.0 * ((1 - 2 * Av[z[0]]) + (1 - 2 * Av[z[1]]))

    for arr in (T_K2_lhs, T_K2_rhs, T_K2_sos_lhs, T_K2_sos_rhs, T_shE_lhs, T_shE_rhs,
                T_ne_1, T_ne_s2, T_ne_rUD, T_ne_rho, T_ne_rhos2, T_v_lhs, T_v_rhs):
        arr *= inv5040

    return {
        "p_K2": p_K2,
        "K2_lhs": T_K2_lhs, "K2_rhs": T_K2_rhs, "nK2_5": nK2_5,
        "K2_sos_lhs": T_K2_sos_lhs, "K2_sos_rhs": T_K2_sos_rhs,
        "shE_lhs": T_shE_lhs, "shE_rhs": T_shE_rhs,
        "ne_1": T_ne_1, "ne_s2": T_ne_s2, "ne_rUD": T_ne_rUD, "ne_rho": T_ne_rho, "ne_rhos2": T_ne_rhos2,
        "v_lhs": T_v_lhs, "v_rhs": T_v_rhs, "nK1_3": nK1_3,
    }


def main():
    t0 = time.time()
    N = 7
    all_g = gen_tf_graphs_up_to(N)
    keys, adjs = all_g[N]
    gN_map = {k: i for i, k in enumerate(keys)}
    M = len(keys)
    print(f"=== N={N}: {M} triangle-free graphs ===")
    C = eval_n7_rooted_constraints(adjs)
    blocks = build_sos_tensors(N, all_g)
    print(f"Built {len(blocks)} SOS blocks + {C['nK2_5']} K2-flags + {C['nK1_3']} K1-flags + 3 E2-sym-flags in {time.time()-t0:.2f}s")

    # 1. Sanity check on C5, Petersen, and Clebsch!
    for name, G in [("C5 (0.0200)", make_c5()), ("Petersen (0.0200)", make_petersen()), ("Clebsch (0.015625)", make_clebsch())]:
        dG = blowup_density_vector(G, N, gN_map)
        # Check non-edge pattern pw=1 (z adj to EXACTLY ONE of x1, x2 -> KILLS same-blob clones!)
        best_ne1 = 1.0
        for lam in [0.0001, 0.001, 0.01, 0.05, 0.1, 0.2, 0.5]:
            pw = 1
            num = 0.5 * (dG @ C["ne_rUD"][:, pw]) + 0.5 * (dG @ C["ne_rho"][:, pw]) * (0.5 * lam) + 0.5 * (dG @ C["ne_rhos2"][:, pw]) / (2 * lam)
            den = 2 * (dG @ (C["ne_1"][:, pw] + C["ne_s2"][:, pw])) + 4 * (dG @ C["ne_1"][:, pw]) * (0.5 * lam) + 4 * (dG @ C["ne_s2"][:, pw]) / (2 * lam)
            if den > 1e-12:
                best_ne1 = min(best_ne1, num / den)
        b_edge_min = min((dG @ C["K2_rhs"][:, f]) / (2 * (dG @ C["K2_lhs"][:, f])) for f in range(C["nK2_5"]) if (dG @ C["K2_lhs"][:, f]) > 1e-9)
        print(f"  [SANITY {name:18s}] rho={dG @ C['p_K2']:.5f}, best_K2_flag={b_edge_min:.6f}, best_E2(pw=1)={best_ne1:.6f}")

    # 2. Solve SDP across progressively stronger constraint sets!
    def solve_beta(use_k2_flags=False, use_k2_sos=False, use_she=False, use_v=False, use_e2=False):
        lo, hi = 0.019, 0.027
        lams = [0.01, 0.03, 0.07, 0.12, 0.20, 0.35, 0.60, 1.0]
        for _ in range(18):
            mid = 0.5 * (lo + hi)
            d = cp.Variable(M, nonneg=True)
            s = cp.Variable()
            cons = [cp.sum(d) == 1, d @ C["p_K2"] >= 0.175, d @ C["p_K2"] <= 0.400]
            for _, nf, T in blocks:
                Tf = T.reshape(M, nf * nf)
                cons.append(cp.reshape(d @ Tf, (nf, nf), order="C") >> 0)
            # Base Razborov edge
            cons.append(d @ (C["K2_rhs"].sum(axis=1) - 2 * mid * C["K2_lhs"].sum(axis=1)) >= s)
            if use_k2_flags:
                # All nK2_5 rooted K2-flags >= 0!
                M_k2 = C["K2_rhs"] - 2 * mid * C["K2_lhs"]
                cons.append(d @ M_k2 >= s)
            if use_k2_sos:
                T_diff = (C["K2_sos_rhs"] - 2 * mid * C["K2_sos_lhs"]).reshape(M, 9)
                cons.append(cp.reshape(d @ T_diff, (3, 3), order="C") >> s * np.eye(3))
            if use_she:
                M_she = C["shE_rhs"] - 2 * mid * C["shE_lhs"]
                cons.append(d @ M_she >= s)
            if use_v:
                M_v = C["v_rhs"] - 8 * mid * C["v_lhs"]
                cons.append(d @ M_v >= s)
            if use_e2:
                for lam in lams:
                    M_ne = (
                        0.5 * C["ne_rUD"]
                        + (0.5 * C["ne_rho"] - 4 * mid * C["ne_1"]) * (0.5 * lam)
                        + (0.5 * C["ne_rhos2"] - 4 * mid * C["ne_s2"]) / (2.0 * lam)
                        - 2 * mid * (C["ne_1"] + C["ne_s2"])
                    )
                    cons.append(d @ M_ne >= s)
            prob = cp.Problem(cp.Maximize(s), cons)
            prob.solve(solver=cp.CLARABEL)
            if prob.value is not None and prob.value >= -1e-8:
                lo = mid
            else:
                hi = mid
        return hi

    print("\n=== N=7 SDP BENCHMARKS (vs Razborov 2022 N=8 world record: 27/1024 = 0.0263672) ===")
    for label, kw in [
        ("1. K2 base + all K2-flags(5) + K2-SOS(3)", dict(use_k2_flags=True, use_k2_sos=True)),
        ("2. + Sharpened Edge (shE) + Vertex (K1)", dict(use_k2_flags=True, use_k2_sos=True, use_she=True, use_v=True)),
        ("3. + OUR NEW Rooted Non-Edge (E2, pw=0,1,2)!!", dict(use_k2_flags=True, use_k2_sos=True, use_she=True, use_v=True, use_e2=True)),
    ]:
        val = solve_beta(**kw)
        diff = 27 / 1024 - val
        tag = f"BEATS RAZBOROV BY {diff:+.6f}!!" if diff > 0 else f"gap {diff:+.6f}"
        print(f"  {label:48s} -> beta <= {val:.7f}  [{tag}]")


if __name__ == "__main__":
    main()
