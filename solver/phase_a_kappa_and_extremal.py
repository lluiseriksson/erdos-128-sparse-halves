"""
Cycle 9 Phase A.2 at N=7 (107 triangle-free graphs):
1. Adds our EXACT kappa in [0, 1/2] Non-Edge (E2) polynomial refinement:
   For every non-edge (x1, x2), every u in [0, 1], every kappa in [0, 1/2], every lam > 0:
     2*beta*(1 + (1-2u)^2) <= 1/2*(rU + rD) + kappa*(1-2u)*(rD - rU)
                              - kappa*(1-2u)^2*rho
                              + (rho/2 - 4*beta)*((1-2u)^2/(2*lam) + lam/2).
   (100% rigorous whenever rho >= 8*beta, since beta <= rho/8 by uniform random half!)
   Notice degree of (1-2u)*(rD - rU) is 2 seed + 1 (z) + 2 (y1,y2) = 5 vertices!
   So multiplying by 1 extra vertex w in {00, 10/01, 11} has degree 6 <= 7!
   AND multiplying by a 2-vertex E2-flag (on (1-2u)*(rD-rU)) fits in N=7!
2. Inspects the primal extremal pseudodensity d* (rho, C4, C5, degree variance, top supported graphs)
   at the N=7 optimum to identify the exact next obstruction!
"""

import time
import numpy as np
import cvxpy as cp

from phase_a_flag_test import gen_tf_graphs_up_to, build_sos_tensors, make_clebsch, make_c5, blowup_density_vector
from phase_a_n7_breakthrough import eval_n7_rooted_constraints, make_petersen


def eval_ne_kappa_extra(adjs):
    """Compute T_ne_s_rDmU[h, pw] = E[1_{ne} * 1_{pat(w)=pw} * (1-2u) * (rD - rU)] at N=7."""
    N = 7
    M = len(adjs)
    T_s_rDmU = np.zeros((M, 3))
    inv5040 = 1.0 / 5040.0
    for h, A in enumerate(adjs):
        for x1 in range(N):
            Ax1 = A[x1]
            for x2 in range(N):
                if x2 == x1 or Ax1[x2]:
                    continue
                Ax2 = A[x2]
                rem5 = [v for v in range(N) if v != x1 and v != x2]
                spats = [Ax1[v] + Ax2[v] for v in rem5]
                inU = [1 if sp > 0 else 0 for sp in spats]
                sval = [1 - 2 * u for u in inU]  # +1 in D, -1 in U -> E[s] = 1 - 2u
                for i1 in range(5):
                    y1 = rem5[i1]
                    Ay1 = A[y1]
                    u1 = inU[i1]
                    for i2 in range(5):
                        if i2 == i1:
                            continue
                        y2 = rem5[i2]
                        if not Ay1[y2]:
                            continue
                        u2 = inU[i2]
                        if u1 != u2:
                            continue
                        # rD - rU: +1 if both in D (u1==0), -1 if both in U (u1==1)
                        du_sign = 1.0 if u1 == 0 else -1.0
                        r3i = [k for k in range(5) if k != i1 and k != i2]
                        for wi_pos in range(3):
                            pw = spats[r3i[wi_pos]]
                            if wi_pos == 0:
                                z1i, z2i = r3i[1], r3i[2]
                            elif wi_pos == 1:
                                z1i, z2i = r3i[0], r3i[2]
                            else:
                                z1i, z2i = r3i[0], r3i[1]
                            # Average of s(z1) and s(z2) over 2 orders = sval[z1] + sval[z2]
                            T_s_rDmU[h, pw] += du_sign * (sval[z1i] + sval[z2i])
    T_s_rDmU *= inv5040
    return T_s_rDmU


def main():
    t0 = time.time()
    N = 7
    all_g = gen_tf_graphs_up_to(N)
    keys, adjs = all_g[N]
    gN_map = {k: i for i, k in enumerate(keys)}
    M = len(keys)
    C = eval_n7_rooted_constraints(adjs)
    T_s_rDmU = eval_ne_kappa_extra(adjs)
    blocks = build_sos_tensors(N, all_g)
    print(f"Prepared N=7 tensors in {time.time()-t0:.2f}s")

    # Sanity check kappa=0.5 on C5, Petersen, Clebsch!
    for name, G in [("C5 (0.0200)", make_c5()), ("Petersen (0.0200)", make_petersen()), ("Clebsch (0.015625)", make_clebsch())]:
        dG = blowup_density_vector(G, N, gN_map)
        pw = 1
        best = 1.0
        for lam in [0.02, 0.05, 0.1, 0.2, 0.4, 0.8]:
            for kap in [0.0, 0.5]:
                num = (
                    0.5 * (dG @ C["ne_rUD"][:, pw])
                    + kap * (dG @ T_s_rDmU[:, pw])
                    - kap * (dG @ C["ne_rhos2"][:, pw])
                    + 0.5 * (dG @ C["ne_rho"][:, pw]) * (0.5 * lam)
                    + 0.5 * (dG @ C["ne_rhos2"][:, pw]) / (2 * lam)
                )
                den = (
                    2 * (dG @ (C["ne_1"][:, pw] + C["ne_s2"][:, pw]))
                    + 4 * (dG @ C["ne_1"][:, pw]) * (0.5 * lam)
                    + 4 * (dG @ C["ne_s2"][:, pw]) / (2 * lam)
                )
                if den > 1e-12:
                    best = min(best, num / den)
        print(f"  [SANITY {name:18s}] best E2(pw=1, kappa in {{0,0.5}}) = {best:.6f}")

    # Binary search with kappa in {0.0, 0.5} (convex hull covers ALL kappa in [0, 0.5]!)
    lo, hi = 0.020, 0.0265
    lams = [0.02, 0.05, 0.10, 0.18, 0.30, 0.55, 1.0]
    last_d = None
    for _ in range(16):
        mid = 0.5 * (lo + hi)
        d = cp.Variable(M, nonneg=True)
        s = cp.Variable()
        cons = [cp.sum(d) == 1, d @ C["p_K2"] >= 8.0 * mid]
        for _, nf, T in blocks:
            Tf = T.reshape(M, nf * nf)
            cons.append(cp.reshape(d @ Tf, (nf, nf), order="C") >> 0)
        cons.append(d @ (C["K2_rhs"] - 2 * mid * C["K2_lhs"]) >= s)
        T_diff = (C["K2_sos_rhs"] - 2 * mid * C["K2_sos_lhs"]).reshape(M, 9)
        cons.append(cp.reshape(d @ T_diff, (3, 3), order="C") >> s * np.eye(3))
        cons.append(d @ (C["shE_rhs"] - 2 * mid * C["shE_lhs"]) >= s)
        cons.append(d @ (C["v_rhs"] - 8 * mid * C["v_lhs"]) >= s)
        for lam in lams:
            for kap in (0.0, 0.5):
                M_ne = (
                    0.5 * C["ne_rUD"]
                    + kap * T_s_rDmU
                    - kap * C["ne_rhos2"]
                    + (0.5 * C["ne_rho"] - 4 * mid * C["ne_1"]) * (0.5 * lam)
                    + (0.5 * C["ne_rhos2"] - 4 * mid * C["ne_s2"]) / (2.0 * lam)
                    - 2 * mid * (C["ne_1"] + C["ne_s2"])
                )
                cons.append(d @ M_ne >= s)
        prob = cp.Problem(cp.Maximize(s), cons)
        prob.solve(solver=cp.CLARABEL)
        if prob.value is not None and prob.value >= -1e-8:
            lo = mid
            last_d = d.value.copy()
        else:
            hi = mid

    print(f"\nN=7 WITH KAPPA=0.5 (UNCONDITIONAL, NO UPPER CAP): beta <= {hi:.7f}  [vs Razborov 27/1024 = {27/1024:.7f}, gain {27/1024-hi:+.7f}!!]")
    if last_d is not None:
        rho_ext = last_d @ C["p_K2"]
        print(f"Extremal pseudodensity at beta={lo:.6f}: rho={rho_ext:.5f}")
        # Print top 10 graphs by weight in last_d (edges count, degree seq)
        top = np.argsort(-last_d)[:10]
        for idx in top:
            if last_d[idx] < 1e-3:
                break
            A = adjs[idx]
            ec = sum(sum(r) for r in A) // 2
            ds = sorted([sum(r) for r in A])
            print(f"  graph #{idx:3d}: weight={last_d[idx]:.4f}, edges={ec}, degs={ds}")


if __name__ == "__main__":
    main()
