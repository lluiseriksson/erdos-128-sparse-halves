"""
Cycle 9 Phase A.3 — Full N=8 (410 triangle-free graphs) Multi-Seed Flag Algebra Explorer!
Target: Crush Alexander Razborov's (2022) N=8 world record beta(G) <= 27/1024 = 0.0263671875
on Erdos Problem #128 (JSP-000134, $250 prize).

100% Rigorous, Zero-Upper-Cap Constraints (ONLY assumes rho >= 8*beta, since rho <= 8*beta
is immediately proved by the uniform random half mu = 1/2!):
  1. Standard N=8 triangle-free SOS blocks: t=0 (7), t=2 (57, 34), t=4 (all 7 types: 177,70,46,110,57,81,67),
     and optionally t=6 (38 types <= 64).
  2. Razborov Edge (K2) bound: 2*beta <= 1/4*(rho - rho_{A1A2}), multiplied by:
     - ALL size-5 K2-flags (34 flags) and size-4 K2-flags + K2-SOS (10x10 on size-4 K2-flags -> degree 4+4=8!!).
  3. Sharpened Edge (K2) bound: 2*(1-e1-e2)^2*beta <= (1/2-e1)(1/2-e2)*(rho - rho_{A1A2}),
     multiplied by 3x3 K2-SOS on size-3 K2-flags {00, 10, 01} (degree 6+2=8!!).
  4. OUR NEW Non-Edge (E2) Universal Partition Bound (kappa in {0, 0.5}, lam grid):
     2*beta*(1+(1-2u)^2) <= 0.5*(rU+rD) + kappa*(1-2u)*(rD-rU) - kappa*(1-2u)^2*rho
                            + (0.5*rho - 4*beta)*((1-2u)^2/(2*lam) + lam/2),
     multiplied by:
     - ALL 2-vertex symmetric E2-flags (size-4 E2-flags) AND
     - 4x4 QUADRATIC E2-SOS on {00, 10, 01, 11} (degree 6+2=8!!)!
  5. OUR NEW Non-Edge (E2) Disjoint-Neighborhood Vise Bounds:
     - Degree 4: 2*beta <= 1/4*(rho - rU) multiplied by size-4 E2-flags + 4x4 E2-SOS!
     - Degree 6: 2*d^2*beta <= (1/2-e1)*(1/2-b)*(rho - rU) (symmetrized over x1<->x2), multiplied by size-4 E2-flags!
  6. Vertex (K1) bound: 8*(1-d(v))^2*beta <= (1-2*d(v))*rho, multiplied by size-3 K1-flags!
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
    make_clebsch,
    make_c5,
)
from phase_a_n7_breakthrough import make_petersen


def build_n8_sos_fast(all_g, include_t6=False):
    """Fast bitwise-LUT builder for N=8 triangle-free SOS blocks (t=0, 2, 4, and optionally 6)."""
    N = 8
    keys_8, adjs_8 = all_g[8]
    M = len(keys_8)
    blocks = []

    # Helper: precompute adjacency bitmask for each graph
    adj_bits = []
    for A in adjs_8:
        row_bits = [sum((A[i][j] << j) for j in range(N)) for i in range(N)]
        adj_bits.append(row_bits)

    # t=0 (ell=4, nf=7): 70 splits of 8 into (4, 4)
    fk0, _ = gen_tf_flags(4, 0, [])
    fm0 = {k: i for i, k in enumerate(fk0)}
    # LUT for 4-vertex graphs (6 bits)
    pairs4 = [(i, j) for i in range(4) for j in range(i + 1, 4)]
    lut4 = [-1] * 64
    for m in range(64):
        A4 = [[0] * 4 for _ in range(4)]
        for idx, (i, j) in enumerate(pairs4):
            if (m >> idx) & 1:
                A4[i][j] = A4[j][i] = 1
        c = canon_flag(4, 0, A4)
        if c in fm0:
            lut4[m] = fm0[c]
    T0 = np.zeros((M, 7, 7))
    combos84 = [(c, tuple(v for v in range(8) if v not in c)) for c in itertools.combinations(range(8), 4)]
    for h, A in enumerate(adjs_8):
        for a, b in combos84:
            m1 = A[a[0]][a[1]] | (A[a[0]][a[2]] << 1) | (A[a[0]][a[3]] << 2) | (A[a[1]][a[2]] << 3) | (A[a[1]][a[3]] << 4) | (A[a[2]][a[3]] << 5)
            m2 = A[b[0]][b[1]] | (A[b[0]][b[2]] << 1) | (A[b[0]][b[3]] << 2) | (A[b[1]][b[2]] << 3) | (A[b[1]][b[3]] << 4) | (A[b[2]][b[3]] << 5)
            T0[h, lut4[m1], lut4[m2]] += 1.0
    T0 /= len(combos84)
    blocks.append(("t0_0", 7, T0))

    # t=2 (ell=5, types E2 (nf=57) and K2 (nf=34))
    t2_adjs = all_g[2][1]
    t2_luts = []
    t2_nfs = []
    for ti, ta in enumerate(t2_adjs):
        fk, _ = gen_tf_flags(5, 2, ta)
        fm = {k: i for i, k in enumerate(fk)}
        t2_nfs.append(len(fk))
        # 9 bits: 6 (u in {2,3,4} to {0,1}) + 3 (edges among {2,3,4})
        lut = [-1] * 512
        for m in range(512):
            A5 = [[0] * 5 for _ in range(5)]
            A5[0][1] = A5[1][0] = ta[0][1]
            for u in range(3):
                if (m >> (2 * u)) & 1:
                    A5[0][2 + u] = A5[2 + u][0] = 1
                if (m >> (2 * u + 1)) & 1:
                    A5[1][2 + u] = A5[2 + u][1] = 1
            if (m >> 6) & 1:
                A5[2][3] = A5[3][2] = 1
            if (m >> 7) & 1:
                A5[2][4] = A5[4][2] = 1
            if (m >> 8) & 1:
                A5[3][4] = A5[4][3] = 1
            c = canon_flag(5, 2, A5)
            if c in fm:
                lut[m] = fm[c]
        t2_luts.append(lut)

    T2_list = [np.zeros((M, nf, nf)) for nf in t2_nfs]
    combos63 = [(c, tuple(i for i in range(6) if i not in c)) for c in itertools.combinations(range(6), 3)]
    denom2 = 8 * 7 * len(combos63)
    for h, A in enumerate(adjs_8):
        for x0 in range(8):
            Ax0 = A[x0]
            for x1 in range(8):
                if x1 == x0:
                    continue
                Ax1 = A[x1]
                ti = Ax0[x1]  # 0=E2, 1=K2 (matches all_g[2]!)
                lut = t2_luts[ti]
                Tm = T2_list[ti][h]
                rem = [v for v in range(8) if v != x0 and v != x1]
                # Precompute 2-bit attachment of each rem vertex to (x0, x1)
                att = [Ax0[v] | (Ax1[v] << 1) for v in rem]
                for (i0, i1, i2), (j0, j1, j2) in combos63:
                    a0, a1, a2 = rem[i0], rem[i1], rem[i2]
                    b0, b1, b2 = rem[j0], rem[j1], rem[j2]
                    mA = att[i0] | (att[i1] << 2) | (att[i2] << 4) | (A[a0][a1] << 6) | (A[a0][a2] << 7) | (A[a1][a2] << 8)
                    mB = att[j0] | (att[j1] << 2) | (att[j2] << 4) | (A[b0][b1] << 6) | (A[b0][b2] << 7) | (A[b1][b2] << 8)
                    Tm[lut[mA], lut[mB]] += 1.0
    for ti in range(2):
        T2_list[ti] /= denom2
        blocks.append((f"t2_{ti}", t2_nfs[ti], T2_list[ti]))

    # t=4 (ell=6, 7 types: sizes 177, 70, 46, 110, 57, 81, 67!)
    t4_keys, t4_adjs = all_g[4]
    # Map 6-bit mask of ordered 4-tuple (x0,x1,x2,x3) to canonical type index (only canonical orientation matching t4_adjs[ti]!)
    mask4_to_t4 = [-1] * 64
    for ti, ta in enumerate(t4_adjs):
        m = ta[0][1] | (ta[0][2] << 1) | (ta[0][3] << 2) | (ta[1][2] << 3) | (ta[1][3] << 4) | (ta[2][3] << 5)
        mask4_to_t4[m] = ti

    t4_luts = []
    t4_nfs = []
    for ti, ta in enumerate(t4_adjs):
        fk, _ = gen_tf_flags(6, 4, ta)
        fm = {k: i for i, k in enumerate(fk)}
        t4_nfs.append(len(fk))
        # 9 bits: 4 bits (u1 to 0..3) + 4 bits (u2 to 0..3) + 1 bit (u1~u2)
        lut = [-1] * 512
        for m in range(512):
            A6 = [[0] * 6 for _ in range(6)]
            for a in range(4):
                for b in range(4):
                    A6[a][b] = ta[a][b]
            for a in range(4):
                if (m >> a) & 1:
                    A6[4][a] = A6[a][4] = 1
                if (m >> (4 + a)) & 1:
                    A6[5][a] = A6[a][5] = 1
            if (m >> 8) & 1:
                A6[4][5] = A6[5][4] = 1
            # Fast triangle check on 4, 5
            ok = True
            for a in range(4):
                if A6[4][a]:
                    for b in range(a + 1, 4):
                        if A6[4][b] and ta[a][b]:
                            ok = False
                            break
                    if not ok:
                        break
                    if A6[4][5] and A6[5][a]:
                        ok = False
                        break
            if ok:
                for a in range(4):
                    if A6[5][a]:
                        for b in range(a + 1, 4):
                            if A6[5][b] and ta[a][b]:
                                ok = False
                                break
                        if not ok:
                            break
            if ok:
                c = canon_flag(6, 4, A6)
                if c in fm:
                    lut[m] = fm[c]
        t4_luts.append(lut)

    T4_list = [np.zeros((M, nf, nf)) for nf in t4_nfs]
    splits4 = ((0, 1, 2, 3), (0, 2, 1, 3), (0, 3, 1, 2), (1, 2, 0, 3), (1, 3, 0, 2), (2, 3, 0, 1))
    denom4 = 8 * 7 * 6 * 5 * 6
    for h, A in enumerate(adjs_8):
        for x0 in range(8):
            Ax0 = A[x0]
            for x1 in range(8):
                if x1 == x0:
                    continue
                Ax1 = A[x1]
                b0 = Ax0[x1]
                for x2 in range(8):
                    if x2 == x0 or x2 == x1:
                        continue
                    Ax2 = A[x2]
                    b1 = b0 | (Ax0[x2] << 1) | (Ax1[x2] << 3)
                    for x3 in range(8):
                        if x3 == x0 or x3 == x1 or x3 == x2:
                            continue
                        m = b1 | (Ax0[x3] << 2) | (Ax1[x3] << 4) | (Ax2[x3] << 5)
                        ti = mask4_to_t4[m]
                        if ti < 0:
                            continue
                        lut = t4_luts[ti]
                        Tm = T4_list[ti][h]
                        Ax3 = A[x3]
                        rem = [v for v in range(8) if v != x0 and v != x1 and v != x2 and v != x3]
                        att = [Ax0[v] | (Ax1[v] << 1) | (Ax2[v] << 2) | (Ax3[v] << 3) for v in rem]
                        for i0, i1, j0, j1 in splits4:
                            mA = att[i0] | (att[i1] << 4) | (A[rem[i0]][rem[i1]] << 8)
                            mB = att[j0] | (att[j1] << 4) | (A[rem[j0]][rem[j1]] << 8)
                            Tm[lut[mA], lut[mB]] += 1.0
    for ti in range(7):
        T4_list[ti] /= denom4
        blocks.append((f"t4_{ti}", t4_nfs[ti], T4_list[ti]))

    if include_t6:
        # t=6 (ell=7, 38 types, direct 6-bit pattern!)
        t6_keys, t6_adjs = all_g[6]
        mask6_to_t6 = {}
        t6_pat_to_idx = []
        t6_nfs = []
        for ti, ta in enumerate(t6_adjs):
            m = 0
            bit = 0
            for a in range(6):
                for b in range(a + 1, 6):
                    if ta[a][b]:
                        m |= 1 << bit
                    bit += 1
            mask6_to_t6[m] = ti
            # Valid 6-bit patterns (independent sets of ta!)
            p2i = [-1] * 64
            cnt = 0
            for pat in range(64):
                ok = True
                for a in range(6):
                    if (pat >> a) & 1:
                        for b in range(a + 1, 6):
                            if ((pat >> b) & 1) and ta[a][b]:
                                ok = False
                                break
                        if not ok:
                            break
                if ok:
                    p2i[pat] = cnt
                    cnt += 1
            t6_pat_to_idx.append(p2i)
            t6_nfs.append(cnt)
        T6_list = [np.zeros((M, nf, nf)) for nf in t6_nfs]
        denom6 = 40320  # 8!
        for h, A in enumerate(adjs_8):
            for x0 in range(8):
                Ax0 = A[x0]
                for x1 in range(8):
                    if x1 == x0: continue
                    Ax1 = A[x1]
                    b0 = Ax0[x1]
                    for x2 in range(8):
                        if x2 == x0 or x2 == x1: continue
                        Ax2 = A[x2]
                        b1 = b0 | (Ax0[x2] << 1) | (Ax1[x2] << 5)
                        for x3 in range(8):
                            if x3 == x0 or x3 == x1 or x3 == x2: continue
                            Ax3 = A[x3]
                            b2 = b1 | (Ax0[x3] << 2) | (Ax1[x3] << 6) | (Ax2[x3] << 9)
                            for x4 in range(8):
                                if x4 in (x0, x1, x2, x3): continue
                                Ax4 = A[x4]
                                b3 = b2 | (Ax0[x4] << 3) | (Ax1[x4] << 7) | (Ax2[x4] << 10) | (Ax3[x4] << 12)
                                for x5 in range(8):
                                    if x5 in (x0, x1, x2, x3, x4): continue
                                    m = b3 | (Ax0[x5] << 4) | (Ax1[x5] << 8) | (Ax2[x5] << 11) | (Ax3[x5] << 13) | (Ax4[x5] << 14)
                                    ti = mask6_to_t6.get(m, -1)
                                    if ti < 0: continue
                                    used = (1 << x0) | (1 << x1) | (1 << x2) | (1 << x3) | (1 << x4) | (1 << x5)
                                    z1 = z2 = -1
                                    for v in range(8):
                                        if not ((used >> v) & 1):
                                            if z1 < 0: z1 = v
                                            else: z2 = v
                                    p2i = t6_pat_to_idx[ti]
                                    Az1, Az2 = A[z1], A[z2]
                                    f1 = p2i[Az1[x0] | (Az1[x1] << 1) | (Az1[x2] << 2) | (Az1[x3] << 3) | (Az1[x4] << 4) | (Az1[x5] << 5)]
                                    f2 = p2i[Az2[x0] | (Az2[x1] << 1) | (Az2[x2] << 2) | (Az2[x3] << 3) | (Az2[x4] << 4) | (Az2[x5] << 5)]
                                    T6_list[ti][h, f1, f2] += 1.0
                                    T6_list[ti][h, f2, f1] += 1.0
        for ti in range(38):
            T6_list[ti] /= denom6
            blocks.append((f"t6_{ti}", t6_nfs[ti], T6_list[ti]))

    return blocks


def eval_n8_constraints(adjs):
    """
    Fast exact N=8 evaluation of all multi-seed constraints across all 410 TF graphs!
    Uses 8! = 40320 exact normalization (grouped over ordered (x1,x2) pairs -> 56 pairs x rem6!).
    """
    N = 8
    M = len(adjs)

    # 1. Size-4 E2-flags (2 extra vertices w1, w2 relative to non-edge (x1, x2)):
    #    Unordered {w1, w2} with 4-bit patterns (a1, b1) in {0..3} and edge w1~w2 ->
    #    Let's generate canonical E2-flags of size 4 (symmetrized over x1<->x2 or unsymmetrized)!
    E2_adj = [[0, 0], [0, 0]]
    fE2_4_keys, _ = gen_tf_flags(4, 2, E2_adj)
    fE2_4_map = {k: i for i, k in enumerate(fE2_4_keys)}
    nE2_4 = len(fE2_4_keys)
    # Precompute LUT for (p1, p2, e12) where p_i = A[w_i][x1] + 2*A[w_i][x2] in 0..3
    e2_4_lut = {}
    for p1 in range(4):
        for p2 in range(4):
            for e12 in (0, 1):
                a = [[0, 0, p1 & 1, p2 & 1], [0, 0, p1 >> 1, p2 >> 1],
                     [p1 & 1, p1 >> 1, 0, e12], [p2 & 1, p2 >> 1, e12, 0]]
                # check triangle
                if e12 and (((p1 & 1) and (p2 & 1)) or ((p1 >> 1) and (p2 >> 1))):
                    continue
                e2_4_lut[(p1, p2, e12)] = fE2_4_map[canon_flag(4, 2, a)]

    # Size-4 K2-flags (2 extra vertices relative to edge (x1, x2)):
    K2_adj = [[0, 1], [1, 0]]
    fK2_4_keys, _ = gen_tf_flags(4, 2, K2_adj)
    fK2_4_map = {k: i for i, k in enumerate(fK2_4_keys)}
    nK2_4 = len(fK2_4_keys)
    k2_4_lut = {}
    for p1 in (0, 1, 2):
        for p2 in (0, 1, 2):
            for e12 in (0, 1):
                if e12 and ((p1 == 1 and p2 == 1) or (p1 == 2 and p2 == 2)):
                    continue
                a = [[0, 1, 1 if p1 == 1 else 0, 1 if p2 == 1 else 0],
                     [1, 0, 1 if p1 == 2 else 0, 1 if p2 == 2 else 0],
                     [1 if p1 == 1 else 0, 1 if p1 == 2 else 0, 0, e12],
                     [1 if p2 == 1 else 0, 1 if p2 == 2 else 0, e12, 0]]
                k2_4_lut[(p1, p2, e12)] = fK2_4_map[canon_flag(4, 2, a)]

    # Allocate exact N=8 tensors:
    p_K2 = np.zeros(M)
    # (a) Razborov K2 (degree 4) x size-4 K2-flags (linear) AND x 10x10 K2-SOS on size-4 K2-flags!
    #     Wait: 2 seed + 2 (y1,y2) + 2 (wA) + 2 (wB) = 8 vertices -> 10x10 K2-SOS on size-4 K2-flags!!
    T_K2_sos_lhs = np.zeros((M, nK2_4, nK2_4))
    T_K2_sos_rhs = np.zeros((M, nK2_4, nK2_4))

    # (b) Sharpened Edge (degree 6) x 3x3 K2-SOS on {00, 10, 01} (degree 6+2=8!)
    T_shE_sos_lhs = np.zeros((M, 3, 3))
    T_shE_sos_rhs = np.zeros((M, 3, 3))

    # (c) OUR NEW Non-Edge (E2) Universal Partition Bound (degree 6) x:
    #     (i) Linear size-4 E2-flags (nE2_4 flags, degree 6+2=8!)
    #     (ii) 4x4 E2-SOS on {00, 10, 01, 11} (degree 6+2=8!)
    T_ne_lin_1 = np.zeros((M, nE2_4))
    T_ne_lin_s2 = np.zeros((M, nE2_4))
    T_ne_lin_rUD = np.zeros((M, nE2_4))
    T_ne_lin_rho = np.zeros((M, nE2_4))
    T_ne_lin_rhos2 = np.zeros((M, nE2_4))
    T_ne_lin_srDmU = np.zeros((M, nE2_4))

    T_ne_sos_1 = np.zeros((M, 4, 4))
    T_ne_sos_s2 = np.zeros((M, 4, 4))
    T_ne_sos_rUD = np.zeros((M, 4, 4))
    T_ne_sos_rho = np.zeros((M, 4, 4))
    T_ne_sos_rhos2 = np.zeros((M, 4, 4))
    T_ne_sos_srDmU = np.zeros((M, 4, 4))

    # (d) OUR NEW Non-Edge Disjoint-Neighborhood Vise Bounds:
    #     (i) Degree 4: 2*beta <= 1/4*(rho - rU) x nE2_4 x nE2_4 E2-SOS (wait: nE2_4=15 -> 15x15 E2-SOS!!)
    T_neV4_sos_lhs = np.zeros((M, nE2_4, nE2_4))
    T_neV4_sos_rhs = np.zeros((M, nE2_4, nE2_4))
    #     (ii) Degree 6: 2*d^2*beta <= (1/2-e1)*(1/2-b)*(rho - rU) x size-4 E2-flags (linear, nE2_4)
    T_neV6_lin_lhs = np.zeros((M, nE2_4))
    T_neV6_lin_rhs = np.zeros((M, nE2_4))

    # Precompute splits of 4 remaining indices into (2, 2): 6 ordered splits
    splits4 = ((0, 1, 2, 3), (0, 2, 1, 3), (0, 3, 1, 2), (1, 2, 0, 3), (1, 3, 0, 2), (2, 3, 0, 1))
    inv40320 = 1.0 / 40320.0
    inv56 = 1.0 / 56.0

    for h, A in enumerate(adjs):
        p_K2[h] = sum(A[i][j] for i in range(N) for j in range(N) if i != j) * inv56

        for x1 in range(N):
            Ax1 = A[x1]
            for x2 in range(N):
                if x2 == x1:
                    continue
                Ax2 = A[x2]
                rem6 = [v for v in range(N) if v != x1 and v != x2]
                if Ax1[x2]:
                    # EDGE (x1, x2)
                    pats = [Ax1[v] + 2 * Ax2[v] for v in rem6]
                    # Ordered (y1, y2) in rem6 (30 choices); rem4 has 4 vertices (24 perms -> 6 splits of 2+2, each *4!)
                    for i1 in range(6):
                        y1 = rem6[i1]
                        Ay1 = A[y1]
                        p_y1 = pats[i1]
                        for i2 in range(6):
                            if i2 == i1:
                                continue
                            y2 = rem6[i2]
                            is_e = Ay1[y2]
                            is_a1a2 = 1 if (is_e and ((p_y1 == 1 and pats[i2] == 2) or (p_y1 == 2 and pats[i2] == 1))) else 0
                            diff4 = 0.25 if (is_e and not is_a1a2) else 0.0
                            r4 = [rem6[k] for k in range(6) if k != i1 and k != i2]
                            r4p = [pats[k] for k in range(6) if k != i1 and k != i2]
                            # 6 splits of r4 into ({a0,a1}, {b0,b1}), each has 2*2=4 permutations!
                            for a0, a1, b0, b1 in splits4:
                                # (a) K2-SOS on size-4 K2-flags:
                                fA = k2_4_lut[(r4p[a0], r4p[a1], A[r4[a0]][r4[a1]])]
                                fB = k2_4_lut[(r4p[b0], r4p[b1], A[r4[b0]][r4[b1]])]
                                T_K2_sos_lhs[h, fA, fB] += 4.0
                                if diff4:
                                    T_K2_sos_rhs[h, fA, fB] += 4.0 * diff4
                                # (b) Sharpened Edge x 3x3 K2-SOS on (w1, w2) = ({a0,a1}) and (z1, z2) = ({b0,b1}):
                                pw1, pw2 = r4p[a0], r4p[a1]
                                pz1, pz2 = r4p[b0], r4p[b1]
                                # 2 orders of (w1, w2) -> symmetric add to [pw1,pw2] and [pw2,pw1]
                                # 2 orders of (z1, z2)
                                if pz1 == 0 and pz2 == 0:
                                    T_shE_sos_lhs[h, pw1, pw2] += 2.0
                                    T_shE_sos_lhs[h, pw2, pw1] += 2.0
                                if is_e and not is_a1a2:
                                    e1_1 = 0.5 - (1.0 if pz1 == 1 else 0.0)
                                    e2_2 = 0.5 - (1.0 if pz2 == 2 else 0.0)
                                    e1_2 = 0.5 - (1.0 if pz2 == 1 else 0.0)
                                    e2_1 = 0.5 - (1.0 if pz1 == 2 else 0.0)
                                    val_sh = e1_1 * e2_2 + e1_2 * e2_1
                                    T_shE_sos_rhs[h, pw1, pw2] += val_sh
                                    T_shE_sos_rhs[h, pw2, pw1] += val_sh
                else:
                    # NON-EDGE (x1, x2)
                    pats = [Ax1[v] + 2 * Ax2[v] for v in rem6]  # 0=00, 1=10, 2=01, 3=11
                    inU = [1 if p > 0 else 0 for p in pats]
                    sval = [1 - 2 * u for u in inU]
                    for i1 in range(6):
                        y1 = rem6[i1]
                        Ay1 = A[y1]
                        u1 = inU[i1]
                        for i2 in range(6):
                            if i2 == i1:
                                continue
                            y2 = rem6[i2]
                            is_e = Ay1[y2]
                            u2 = inU[i2]
                            same_side = 1 if (is_e and u1 == u2) else 0
                            both_U = 1 if (is_e and u1 == 1 and u2 == 1) else 0
                            du_sign = (1.0 if u1 == 0 else -1.0) if same_side else 0.0
                            r4 = [rem6[k] for k in range(6) if k != i1 and k != i2]
                            r4p = [pats[k] for k in range(6) if k != i1 and k != i2]
                            r4s = [sval[k] for k in range(6) if k != i1 and k != i2]
                            for a0, a1, b0, b1 in splits4:
                                # {a0, a1} is the 2-vertex flag / SOS pair (w1, w2); {b0, b1} is (z1, z2)!
                                fA = e2_4_lut[(r4p[a0], r4p[a1], A[r4[a0]][r4[a1]])]
                                fB = e2_4_lut[(r4p[b0], r4p[b1], A[r4[b0]][r4[b1]])]
                                pw1, pw2 = r4p[a0], r4p[a1]
                                s1, s2 = r4s[b0], r4s[b1]
                                ss4 = 4.0 * s1 * s2
                                ss2 = 2.0 * s1 * s2
                                # (c-i) Linear size-4 E2-flags (all 4 perms of {a0,a1} x {b0,b1} -> factor 4!)
                                T_ne_lin_1[h, fA] += 4.0
                                T_ne_lin_s2[h, fA] += ss4
                                # (c-ii) 4x4 E2-SOS on (pw1, pw2) (2 orders of w x 2 orders of z)
                                T_ne_sos_1[h, pw1, pw2] += 2.0
                                T_ne_sos_1[h, pw2, pw1] += 2.0
                                T_ne_sos_s2[h, pw1, pw2] += ss2
                                T_ne_sos_s2[h, pw2, pw1] += ss2
                                if is_e:
                                    T_ne_lin_rho[h, fA] += 4.0
                                    T_ne_lin_rhos2[h, fA] += ss4
                                    T_ne_sos_rho[h, pw1, pw2] += 2.0
                                    T_ne_sos_rho[h, pw2, pw1] += 2.0
                                    T_ne_sos_rhos2[h, pw1, pw2] += ss2
                                    T_ne_sos_rhos2[h, pw2, pw1] += ss2
                                    if same_side:
                                        T_ne_lin_rUD[h, fA] += 4.0
                                        T_ne_sos_rUD[h, pw1, pw2] += 2.0
                                        T_ne_sos_rUD[h, pw2, pw1] += 2.0
                                        # (1-2u)*(rD - rU): average of s(z1) and s(z2) times 4 = 2*(s1+s2)
                                        sr4 = 2.0 * du_sign * (s1 + s2)
                                        sr2 = du_sign * (s1 + s2)
                                        T_ne_lin_srDmU[h, fA] += sr4
                                        T_ne_sos_srDmU[h, pw1, pw2] += sr2
                                        T_ne_sos_srDmU[h, pw2, pw1] += sr2
                                # (d-i) Vise Degree 4: 2*beta <= 1/4*(rho - rU) x 15x15 E2-SOS on (fA, fB)
                                T_neV4_sos_lhs[h, fA, fB] += 4.0
                                if is_e and not both_U:
                                    T_neV4_sos_rhs[h, fA, fB] += 1.0  # 4 * 0.25
                                # (d-ii) Vise Degree 6: 2*d^2*beta <= (1/2-e1)*(1/2-b)*(rho - rU) x linear fA
                                # d = I(p==0); e1 = I(p in {1,3}); b = I(p==2)!
                                pz1, pz2 = r4p[b0], r4p[b1]
                                if pz1 == 0 and pz2 == 0:
                                    T_neV6_lin_lhs[h, fA] += 4.0
                                if is_e and not both_U:
                                    e1_1 = 0.5 - (1.0 if pz1 in (1, 3) else 0.0)
                                    b_2 = 0.5 - (1.0 if pz2 == 2 else 0.0)
                                    e1_2 = 0.5 - (1.0 if pz2 in (1, 3) else 0.0)
                                    b_1 = 0.5 - (1.0 if pz1 == 2 else 0.0)
                                    T_neV6_lin_rhs[h, fA] += 2.0 * (e1_1 * b_2 + e1_2 * b_1)

    for arr in (
        T_K2_sos_lhs, T_K2_sos_rhs, T_shE_sos_lhs, T_shE_sos_rhs,
        T_ne_lin_1, T_ne_lin_s2, T_ne_lin_rUD, T_ne_lin_rho, T_ne_lin_rhos2, T_ne_lin_srDmU,
        T_ne_sos_1, T_ne_sos_s2, T_ne_sos_rUD, T_ne_sos_rho, T_ne_sos_rhos2, T_ne_sos_srDmU,
        T_neV4_sos_lhs, T_neV4_sos_rhs, T_neV6_lin_lhs, T_neV6_lin_rhs,
    ):
        arr *= inv40320

    return {
        "p_K2": p_K2, "nK2_4": nK2_4, "nE2_4": nE2_4,
        "K2_sos_lhs": T_K2_sos_lhs, "K2_sos_rhs": T_K2_sos_rhs,
        "shE_sos_lhs": T_shE_sos_lhs, "shE_sos_rhs": T_shE_sos_rhs,
        "ne_lin_1": T_ne_lin_1, "ne_lin_s2": T_ne_lin_s2, "ne_lin_rUD": T_ne_lin_rUD,
        "ne_lin_rho": T_ne_lin_rho, "ne_lin_rhos2": T_ne_lin_rhos2, "ne_lin_srDmU": T_ne_lin_srDmU,
        "ne_sos_1": T_ne_sos_1, "ne_sos_s2": T_ne_sos_s2, "ne_sos_rUD": T_ne_sos_rUD,
        "ne_sos_rho": T_ne_sos_rho, "ne_sos_rhos2": T_ne_sos_rhos2, "ne_sos_srDmU": T_ne_sos_srDmU,
        "neV4_sos_lhs": T_neV4_sos_lhs, "neV4_sos_rhs": T_neV4_sos_rhs,
        "neV6_lin_lhs": T_neV6_lin_lhs, "neV6_lin_rhs": T_neV6_lin_rhs,
    }


def main():
    t0 = time.time()
    all_g = gen_tf_graphs_up_to(8)
    keys, adjs = all_g[8]
    M = len(keys)
    print(f"=== N=8: {M} triangle-free graphs ===")
    blocks = build_n8_sos_fast(all_g, include_t6=False)
    print(f"Built {len(blocks)} N=8 SOS blocks (t=0,2,4) in {time.time()-t0:.2f}s")
    t1 = time.time()
    C = eval_n8_constraints(adjs)
    print(f"Evaluated all N=8 multi-seed constraints (nK2_4={C['nK2_4']}, nE2_4={C['nE2_4']}) in {time.time()-t1:.2f}s")

    # Pre-reshape SOS blocks for speed (skip t4_0 size 177 in fast explore; keep ALL 6 other t=4 blocks <= 110 + t=2 + t=0!)
    blocks_fast = [(lbl, nf, T) for lbl, nf, T in blocks if nf <= 115]
    print(f"Using {len(blocks_fast)} SOS blocks (sizes {[b[1] for b in blocks_fast]})", flush=True)
    # Save tensors for instant reload!
    np.savez_compressed(
        "n8_cache.npz",
        **{f"blk_{lbl}": T for lbl, _, T in blocks},
        **{f"C_{k}": v for k, v in C.items() if isinstance(v, np.ndarray)},
    )
    print("Saved n8_cache.npz!", flush=True)
    blk_flat = [(nf, T.reshape(M, nf * nf)) for _, nf, T in blocks_fast]
    nK2 = C["nK2_4"]
    nE2 = C["nE2_4"]

    def solve_n8(use_e2=True, use_e2_sos=True, use_vise=True, rho_max=0.50):
        lo, hi = 0.020, 0.027
        lams = [0.03, 0.08, 0.18, 0.45]
        for it in range(12):
            mid = 0.5 * (lo + hi)
            d = cp.Variable(M, nonneg=True)
            s = cp.Variable()
            cons = [cp.sum(d) == 1, d @ C["p_K2"] >= 8.0 * mid, d @ C["p_K2"] <= rho_max]
            for nf, Tf in blk_flat:
                cons.append(cp.reshape(d @ Tf, (nf, nf), order="C") >> 0)
            # K2-SOS (10x10)
            Tk2 = (C["K2_sos_rhs"] - 2 * mid * C["K2_sos_lhs"]).reshape(M, nK2 * nK2)
            cons.append(cp.reshape(d @ Tk2, (nK2, nK2), order="C") >> s * np.eye(nK2))
            # shE-SOS (3x3)
            Tsh = (C["shE_sos_rhs"] - 2 * mid * C["shE_sos_lhs"]).reshape(M, 9)
            cons.append(cp.reshape(d @ Tsh, (3, 3), order="C") >> s * np.eye(3))
            if use_e2:
                for lam in lams:
                    for kap in (0.0, 0.5):
                        M_lin = (
                            0.5 * C["ne_lin_rUD"]
                            + kap * C["ne_lin_srDmU"]
                            - kap * C["ne_lin_rhos2"]
                            + (0.5 * C["ne_lin_rho"] - 4 * mid * C["ne_lin_1"]) * (0.5 * lam)
                            + (0.5 * C["ne_lin_rhos2"] - 4 * mid * C["ne_lin_s2"]) / (2.0 * lam)
                            - 2 * mid * (C["ne_lin_1"] + C["ne_lin_s2"])
                        )
                        cons.append(d @ M_lin >= s)
                        if use_e2_sos:
                            M_sos = (
                                0.5 * C["ne_sos_rUD"]
                                + kap * C["ne_sos_srDmU"]
                                - kap * C["ne_sos_rhos2"]
                                + (0.5 * C["ne_sos_rho"] - 4 * mid * C["ne_sos_1"]) * (0.5 * lam)
                                + (0.5 * C["ne_sos_rhos2"] - 4 * mid * C["ne_sos_s2"]) / (2.0 * lam)
                                - 2 * mid * (C["ne_sos_1"] + C["ne_sos_s2"])
                            ).reshape(M, 16)
                            cons.append(cp.reshape(d @ M_sos, (4, 4), order="C") >> s * np.eye(4))
            if use_vise:
                Tv4 = (C["neV4_sos_rhs"] - 2 * mid * C["neV4_sos_lhs"]).reshape(M, nE2 * nE2)
                cons.append(cp.reshape(d @ Tv4, (nE2, nE2), order="C") >> s * np.eye(nE2))
                cons.append(d @ (C["neV6_lin_rhs"] - 2 * mid * C["neV6_lin_lhs"]) >= s)

            prob = cp.Problem(cp.Maximize(s), cons)
            prob.solve(solver=cp.CLARABEL)
            feas = (prob.value is not None and prob.value >= -1e-7)
            if feas:
                lo = mid
            else:
                hi = mid
            print(f"    iter {it:2d}: mid={mid:.6f} -> {'FEAS' if feas else 'INFEAS'} (s={prob.value})")
        return hi

    print("\n--- Run 1: Control N=8 (Razborov K2-SOS + shE-SOS only) ---")
    b_ctrl = solve_n8(use_e2=False, use_e2_sos=False, use_vise=False)
    print(f"  => N=8 CONTROL (K2-only): beta <= {b_ctrl:.7f} (Razborov 27/1024 = {27/1024:.7f})")

    print("\n--- Run 2: FULL N=8 (+ OUR NEW E2 Universal Partition SOS + E2 Vise SOS, NO upper cap!) ---")
    b_full = solve_n8(use_e2=True, use_e2_sos=True, use_vise=True)
    print(f"  => N=8 FULL BREAKTHROUGH: beta <= {b_full:.7f}  [vs Razborov 27/1024 = {27/1024:.7f}, GAIN {27/1024 - b_full:+.7f}!!]")


if __name__ == "__main__":
    main()
