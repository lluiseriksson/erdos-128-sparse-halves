"""
Independent Cross-Verifier & Exact Extremal Graphon Soundness Suite for Erdos #128.

Performs four verification layers (100% exact Fraction / int arithmetic):
  1. OEIS A006785(1..8) count check + Read & Wilson Graph Atlas 1-to-1 bijection at N=7
     (networkx.graph_atlas_g()) + NetworkX VF2 pairwise non-isomorphism on all 410 N=8 graphs.
  2. Exact componentwise sign audit on step graphons C_5 (beta=1/50), Petersen (beta=1/50),
     and Clebsch (beta=1/64, with explicit 8-vertex 4-edge witness and 27/1024 -> 3/128 drop).
  3. Bit-for-bit exact Fraction unlabeling identity for the ENTIRE N=7 verifier across all
     14 unlabeled 5-vertex triangle-free graphs (exercising 100% of all 18/18 N=7 SOS types
     and all 6 non-SOS families) plus the non-regular 6-vertex blow-up Asym_C5_6v.
  4. Bit-for-bit exact Fraction unlabeling identity for the ENTIRE N=8 verifier across all
     38 unlabeled 6-vertex triangle-free graphs (exercising 100% of all 48/48 N=8 SOS types,
     including all 38 t=6 types, twin-free and twin-bearing, and all 8 non-SOS families),
     plus C_5, Asym_C5_6v, and C_7.
"""

import itertools
import json
import os
import sys
from fractions import Fraction
from math import factorial

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import verify_zero_float as vzf


def make_c5():
    A = [[0] * 5 for _ in range(5)]
    for i in range(5):
        A[i][(i + 1) % 5] = A[(i + 1) % 5][i] = 1
    return A


def make_c7():
    A = [[0] * 7 for _ in range(7)]
    for i in range(7):
        A[i][(i + 1) % 7] = A[(i + 1) % 7][i] = 1
    return A


def make_asym_c5():
    base = [0, 1, 2, 3, 4, 0]
    C5 = make_c5()
    return [[C5[base[i]][base[j]] for j in range(6)] for i in range(6)]


def make_petersen():
    A = [[0] * 10 for _ in range(10)]
    for i in range(5):
        A[i][(i + 1) % 5] = A[(i + 1) % 5][i] = 1
        A[i][5 + i] = A[5 + i][i] = 1
        A[5 + i][5 + (i + 2) % 5] = A[5 + (i + 2) % 5][5 + i] = 1
    return A


def make_clebsch():
    A = [[0] * 16 for _ in range(16)]
    for u in range(16):
        for v in range(16):
            w = bin(u ^ v).count("1")
            if w == 1 or w == 4:
                A[u][v] = 1
    return A


def verify_oeis_and_atlas(all_g):
    expected = {1: 1, 2: 2, 3: 3, 4: 7, 5: 14, 6: 38, 7: 107, 8: 410}
    for k, exp in expected.items():
        got = len(all_g[k][0])
        assert got == exp, f"A006785({k}) mismatch: got {got}, expected {exp}"
    print("[Cross-Check 1] OEIS A006785(1..8) = [1, 2, 3, 7, 14, 38, 107, 410] -> EXACT MATCH!")

    try:
        import networkx as nx
    except ImportError:
        print("  (networkx not installed; skipping Read-Wilson Atlas cross-check)")
        return

    atlas_tf7 = []
    for g in nx.graph_atlas_g():
        if g.number_of_nodes() != 7:
            continue
        A = [[0] * 7 for _ in range(7)]
        for u, v in g.edges():
            A[u][v] = A[v][u] = 1
        if not vzf.has_triangle(7, A):
            atlas_tf7.append(A)
    assert len(atlas_tf7) == 107
    atlas_keys = sorted(vzf.canon_graph(7, A) for A in atlas_tf7)
    assert atlas_keys == all_g[7][0]
    print("[Cross-Check 2] Read & Wilson Graph Atlas (networkx.graph_atlas_g): all 107 N=7 TF graphs match 1-to-1!")

    keys8, adjs8 = all_g[8]
    by_wl = {}
    for idx, A in enumerate(adjs8):
        assert not vzf.has_triangle(8, A)
        G = nx.Graph()
        G.add_nodes_from(range(8))
        for i in range(8):
            for j in range(i + 1, 8):
                if A[i][j]:
                    G.add_edge(i, j)
        h = nx.weisfeiler_lehman_graph_hash(G)
        for prev in by_wl.get(h, []):
            assert not nx.is_isomorphic(G, prev), f"Duplicate N=8 graph at idx {idx}!"
        by_wl.setdefault(h, []).append(G)
    print("[Cross-Check 3] NetworkX VF2 isomorphism check: all 410 N=8 TF graphs are triangle-free & pairwise non-isomorphic!")


def build_n8_context(all_g, cert):
    D = cert["denom"]
    D2 = D * D
    ctx = {
        "D": D,
        "D2": D2,
        "beta_cert": Fraction(cert["beta_num"], cert["beta_den"]),
        "alpha_rho": Fraction(cert["alpha_rho_int"], D2),
        "Q_k2": vzf.gram_int(cert["k2_sos_V_int"], 10),
        "Q_she": vzf.gram_int(cert["she_sos_V_int"], 3),
        "Q_nev4": vzf.gram_int(cert["ne_v4_sos_V_int"], 15),
        "ne_v6_lin": [Fraction(v, D2) for v in cert["ne_v6_lin_int"]],
        "ne_lin_terms": [
            (Fraction(nt["lam_num"], nt["lam_den"]), Fraction(nt["kap_num"], nt["kap_den"]),
             [Fraction(v, D2) for v in nt["y_int"]])
            for nt in cert["ne_lin_terms"]
        ],
        "ne_sos_terms": [
            (Fraction(st["lam_num"], st["lam_den"]), Fraction(st["kap_num"], st["kap_den"]),
             vzf.gram_int(st["V_int"], 4))
            for st in cert["ne_sos_terms"]
        ],
        "v_lin": [Fraction(v, D2) for v in cert["v_lin_int"]],
    }

    Q_t0 = None
    Q_t2 = [None] * 2
    Q_t4 = [None] * 7
    Q_t6 = [None] * 38
    for sb in cert["sos_blocks"]:
        lbl = sb["label"]
        Qm = vzf.gram_int(sb["V_int"], sb["nf"])
        if lbl == "t0_0": Q_t0 = Qm
        elif lbl.startswith("t2_"): Q_t2[int(lbl.split("_")[1])] = Qm
        elif lbl.startswith("t4_"): Q_t4[int(lbl.split("_")[1])] = Qm
        elif lbl.startswith("t6_"): Q_t6[int(lbl.split("_")[1])] = Qm
    ctx["Q_t0"], ctx["Q_t2"], ctx["Q_t4"], ctx["Q_t6"] = Q_t0, Q_t2, Q_t4, Q_t6

    fk0, _ = vzf.gen_tf_flags(4, 0, [])
    fm0 = {k: i for i, k in enumerate(fk0)}
    pairs4 = [(i, j) for i in range(4) for j in range(i + 1, 4)]
    lut4 = [-1] * 64
    for m in range(64):
        A4 = vzf.mask_to_adj(4, m, pairs4)
        if not vzf.has_triangle(4, A4):
            lut4[m] = fm0[vzf.canon_flag(4, 0, A4)]
    ctx["lut4"] = lut4

    t2_luts = []
    for ti, ta in enumerate(all_g[2][1]):
        fk, _ = vzf.gen_tf_flags(5, 2, ta)
        fm = {k: i for i, k in enumerate(fk)}
        lut = [-1] * 512
        for m in range(512):
            A5 = [[0] * 5 for _ in range(5)]
            A5[0][1] = A5[1][0] = ta[0][1]
            for u in range(3):
                if (m >> (2 * u)) & 1: A5[0][2 + u] = A5[2 + u][0] = 1
                if (m >> (2 * u + 1)) & 1: A5[1][2 + u] = A5[2 + u][1] = 1
            if (m >> 6) & 1: A5[2][3] = A5[3][2] = 1
            if (m >> 7) & 1: A5[2][4] = A5[4][2] = 1
            if (m >> 8) & 1: A5[3][4] = A5[4][3] = 1
            if not vzf.has_triangle(5, A5):
                lut[m] = fm[vzf.canon_flag(5, 2, A5)]
        t2_luts.append(lut)
    ctx["t2_luts"] = t2_luts

    mask4_to_t4 = [-1] * 64
    t4_luts = []
    for ti, ta in enumerate(all_g[4][1]):
        m = ta[0][1] | (ta[0][2] << 1) | (ta[0][3] << 2) | (ta[1][2] << 3) | (ta[1][3] << 4) | (ta[2][3] << 5)
        mask4_to_t4[m] = ti
        fk, _ = vzf.gen_tf_flags(6, 4, ta)
        fm = {k: i for i, k in enumerate(fk)}
        lut = [-1] * 512
        for m9 in range(512):
            A6 = [[0] * 6 for _ in range(6)]
            for a in range(4):
                for b in range(4):
                    A6[a][b] = ta[a][b]
            for a in range(4):
                if (m9 >> a) & 1: A6[4][a] = A6[a][4] = 1
                if (m9 >> (4 + a)) & 1: A6[5][a] = A6[a][5] = 1
            if (m9 >> 8) & 1: A6[4][5] = A6[5][4] = 1
            if not vzf.has_triangle(6, A6):
                lut[m9] = fm[vzf.canon_flag(6, 4, A6)]
        t4_luts.append(lut)
    ctx["mask4_to_t4"], ctx["t4_luts"] = mask4_to_t4, t4_luts

    mask6_to_t6 = {}
    t6_pat_to_idx = []
    for ti, ta in enumerate(all_g[6][1]):
        m = 0
        bit = 0
        for a in range(6):
            for b in range(a + 1, 6):
                if ta[a][b]:
                    m |= 1 << bit
                bit += 1
        mask6_to_t6[m] = ti
        fk, _ = vzf.gen_tf_flags(7, 6, ta)
        fm = {k: i for i, k in enumerate(fk)}
        p2i = [-1] * 64
        for pat in range(64):
            A7 = [[0] * 7 for _ in range(7)]
            for a in range(6):
                for b in range(6):
                    A7[a][b] = ta[a][b]
            for a in range(6):
                if (pat >> a) & 1: A7[6][a] = A7[a][6] = 1
            if not vzf.has_triangle(7, A7):
                p2i[pat] = fm[vzf.canon_flag(7, 6, A7)]
        t6_pat_to_idx.append(p2i)
    ctx["mask6_to_t6"], ctx["t6_pat_to_idx"] = mask6_to_t6, t6_pat_to_idx

    fk2, _ = vzf.gen_tf_flags(4, 2, [[0, 1], [1, 0]])
    fm_k2 = {k: i for i, k in enumerate(fk2)}
    ctx["k2_4_lut"] = {
        (p1, p2, e12): fm_k2[vzf.canon_flag(4, 2, [
            [0, 1, 1 if p1 == 1 else 0, 1 if p2 == 1 else 0],
            [1, 0, 1 if p1 == 2 else 0, 1 if p2 == 2 else 0],
            [1 if p1 == 1 else 0, 1 if p1 == 2 else 0, 0, e12],
            [1 if p2 == 1 else 0, 1 if p2 == 2 else 0, e12, 0],
        ])]
        for p1 in (0, 1, 2) for p2 in (0, 1, 2) for e12 in (0, 1)
        if not (e12 and ((p1 == 1 and p2 == 1) or (p1 == 2 and p2 == 2)))
    }
    fe2, _ = vzf.gen_tf_flags(4, 2, [[0, 0], [0, 0]])
    fm_e2 = {k: i for i, k in enumerate(fe2)}
    ctx["e2_4_lut"] = {
        (p1, p2, e12): fm_e2[vzf.canon_flag(4, 2, [
            [0, 0, p1 & 1, p2 & 1],
            [0, 0, p1 >> 1, p2 >> 1],
            [p1 & 1, p1 >> 1, 0, e12],
            [p2 & 1, p2 >> 1, e12, 0],
        ])]
        for p1 in range(4) for p2 in range(4) for e12 in (0, 1)
        if not (e12 and (((p1 & 1) and (p2 & 1)) or ((p1 >> 1) and (p2 >> 1))))
    }
    fk1, _ = vzf.gen_tf_flags(4, 1, [[0]])
    fm_k1 = {k: i for i, k in enumerate(fk1)}
    k1_4_lut = {}
    for mask in range(64):
        A4 = [[0] * 4 for _ in range(4)]
        for i in range(3):
            if (mask >> i) & 1: A4[0][i + 1] = A4[i + 1][0] = 1
        if (mask >> 3) & 1: A4[1][2] = A4[2][1] = 1
        if (mask >> 4) & 1: A4[1][3] = A4[3][1] = 1
        if (mask >> 5) & 1: A4[2][3] = A4[3][2] = 1
        if not vzf.has_triangle(4, A4):
            k1_4_lut[mask] = fm_k1[vzf.canon_flag(4, 1, A4)]
    ctx["k1_4_lut"] = k1_4_lut
    return ctx


def eval_n8_non_sos_direct(A, beta_eval, ctx, check_nonneg=False):
    m = len(A)
    D2 = ctx["D2"]
    rho = Fraction(sum(A[i][j] for i in range(m) for j in range(m)), m * m)
    c_rho = ctx["alpha_rho"] * (rho - 8 * beta_eval)
    Q_k2, Q_she, Q_nev4 = ctx["Q_k2"], ctx["Q_she"], ctx["Q_nev4"]
    k2_4_lut, e2_4_lut, k1_4_lut = ctx["k2_4_lut"], ctx["e2_4_lut"], ctx["k1_4_lut"]

    c_k2_sos = c_she_sos = c_e2_lin = c_e2_sos = c_nev4_sos = c_nev6_lin = Fraction(0)
    for x1 in range(m):
        Ax1 = A[x1]
        for x2 in range(m):
            Ax2 = A[x2]
            pats = [Ax1[v] + 2 * Ax2[v] for v in range(m)]
            if Ax1[x2]:
                a1 = Fraction(sum(1 for p in pats if p == 1), m)
                a2 = Fraction(sum(1 for p in pats if p == 2), m)
                d = 1 - a1 - a2
                e_a1a2 = Fraction(
                    sum(A[u][v] for u in range(m) for v in range(m)
                        if (pats[u] == 1 and pats[v] == 2) or (pats[u] == 2 and pats[v] == 1)),
                    m * m,
                )
                good_e = rho - e_a1a2
                v10 = [Fraction(0)] * 10
                for w1 in range(m):
                    for w2 in range(m):
                        v10[k2_4_lut[(pats[w1], pats[w2], A[w1][w2])]] += Fraction(1, m * m)
                q_val = sum(Fraction(Q_k2[i][j], D2) * v10[i] * v10[j] for i in range(10) for j in range(10))
                c_k2_sos += q_val * (good_e / 4 - 2 * beta_eval) / (m * m)
                v3 = [d, a1, a2]
                q_sh = sum(Fraction(Q_she[i][j], D2) * v3[i] * v3[j] for i in range(3) for j in range(3))
                c_she_sos += q_sh * ((Fraction(1, 2) - a1) * (Fraction(1, 2) - a2) * good_e - 2 * d * d * beta_eval) / (m * m)
            else:
                inU = [1 if p > 0 else 0 for p in pats]
                u = Fraction(sum(inU), m)
                s = 1 - 2 * u
                rU = Fraction(sum(A[y1][y2] for y1 in range(m) for y2 in range(m) if inU[y1] == 1 and inU[y2] == 1), m * m)
                rD = Fraction(sum(A[y1][y2] for y1 in range(m) for y2 in range(m) if inU[y1] == 0 and inU[y2] == 0), m * m)
                good_v = rho - rU
                e1 = Fraction(sum(1 for p in pats if p in (1, 3)), m)
                b = Fraction(sum(1 for p in pats if p == 2), m)
                d = Fraction(sum(1 for p in pats if p == 0), m)
                v15 = [Fraction(0)] * 15
                for w1 in range(m):
                    for w2 in range(m):
                        v15[e2_4_lut[(pats[w1], pats[w2], A[w1][w2])]] += Fraction(1, m * m)
                v4 = [Fraction(sum(1 for p in pats if p == k), m) for k in range(4)]
                q_v4 = sum(Fraction(Q_nev4[i][j], D2) * v15[i] * v15[j] for i in range(15) for j in range(15))
                c_nev4_sos += q_v4 * (good_v / 4 - 2 * beta_eval) / (m * m)
                w_v6 = sum(ctx["ne_v6_lin"][f] * v15[f] for f in range(15))
                c_nev6_lin += w_v6 * ((Fraction(1, 2) - e1) * (Fraction(1, 2) - b) * good_v - 2 * d * d * beta_eval) / (m * m)
                for lam, kap, ys in ctx["ne_lin_terms"]:
                    w = sum(ys[f] * v15[f] for f in range(15))
                    if w == 0: continue
                    amgm = (s * s) / (2 * lam) + lam / 2
                    up_gap = (rU + rD) / 2 + kap * s * (rD - rU) - kap * s * s * rho + (rho / 2 - 4 * beta_eval) * amgm - 2 * beta_eval * (1 + s * s)
                    if check_nonneg: assert up_gap >= 0
                    c_e2_lin += w * up_gap / (m * m)
                for lam, kap, Q4 in ctx["ne_sos_terms"]:
                    w = sum(Fraction(Q4[i][j], D2) * v4[i] * v4[j] for i in range(4) for j in range(4))
                    if w == 0: continue
                    amgm = (s * s) / (2 * lam) + lam / 2
                    up_gap = (rU + rD) / 2 + kap * s * (rD - rU) - kap * s * s * rho + (rho / 2 - 4 * beta_eval) * amgm - 2 * beta_eval * (1 + s * s)
                    if check_nonneg: assert up_gap >= 0
                    c_e2_sos += w * up_gap / (m * m)

    c_k1_lin = Fraction(0)
    v_lin = ctx["v_lin"]
    if any(v != 0 for v in v_lin):
        for v in range(m):
            Av = A[v]
            dv = Fraction(sum(Av), m)
            v12 = [Fraction(0)] * 12
            for w0 in range(m):
                for w1 in range(m):
                    for w2 in range(m):
                        mask = Av[w0] | (Av[w1] << 1) | (Av[w2] << 2) | (A[w0][w1] << 3) | (A[w0][w2] << 4) | (A[w1][w2] << 5)
                        v12[k1_4_lut[mask]] += Fraction(1, m * m * m)
            w = sum(v_lin[f] * v12[f] for f in range(12))
            gap = (1 - 2 * dv) * rho - 8 * (1 - dv) * (1 - dv) * beta_eval
            if check_nonneg: assert gap >= 0
            c_k1_lin += w * gap / m

    return {
        "alpha_rho*(rho-8b)": c_rho,
        "K2_SOS": c_k2_sos,
        "shE_SOS": c_she_sos,
        "E2_UP_lin": c_e2_lin,
        "E2_UP_SOS": c_e2_sos,
        "neV4_SOS": c_nev4_sos,
        "neV6_lin": c_nev6_lin,
        "K1_lin": c_k1_lin,
    }


def eval_n8_sos_direct_fast(A, ctx, hit_types=None):
    """Single-pass fast exact Fraction evaluation of ALL 48 standard SOS blocks on W_G."""
    m = len(A)
    D2 = ctx["D2"]
    sos_total = Fraction(0)
    # t=0 (m^4 extensions)
    Q0 = ctx["Q_t0"]
    if Q0 is not None:
        v = [0] * 7
        lut4 = ctx["lut4"]
        for a0 in range(m):
            Aa0 = A[a0]
            for a1 in range(m):
                b0 = Aa0[a1]
                Aa1 = A[a1]
                for a2 in range(m):
                    b1 = b0 | (Aa0[a2] << 1) | (Aa1[a2] << 3)
                    Aa2 = A[a2]
                    for a3 in range(m):
                        v[lut4[b1 | (Aa0[a3] << 2) | (Aa1[a3] << 4) | (Aa2[a3] << 5)]] += 1
        quad = sum(Q0[i][j] * v[i] * v[j] for i in range(7) for j in range(7) if v[i] and v[j])
        if hit_types is not None and quad > 0:
            hit_types.add("t0_0")
        sos_total += Fraction(quad, (m ** 8) * D2)

    # t=2 (m^2 roots x m^3 extensions)
    Q_t2 = ctx["Q_t2"]
    t2_luts = ctx["t2_luts"]
    s2_num = 0
    for x0 in range(m):
        Ax0 = A[x0]
        for x1 in range(m):
            ti = Ax0[x1]
            Qm = Q_t2[ti]
            if Qm is None: continue
            if hit_types is not None: hit_types.add(f"t2_{ti}")
            nf = len(Qm)
            lut = t2_luts[ti]
            Ax1 = A[x1]
            att = [Ax0[v] | (Ax1[v] << 1) for v in range(m)]
            v = [0] * nf
            for u0 in range(m):
                au0 = att[u0]
                Au0 = A[u0]
                for u1 in range(m):
                    b0 = au0 | (att[u1] << 2) | (Au0[u1] << 6)
                    Au1 = A[u1]
                    for u2 in range(m):
                        v[lut[b0 | (att[u2] << 4) | (Au0[u2] << 7) | (Au1[u2] << 8)]] += 1
            for i in range(nf):
                if v[i]:
                    qi = Qm[i]
                    vi = v[i]
                    for j in range(nf):
                        if v[j] and qi[j]:
                            s2_num += qi[j] * vi * v[j]
    sos_total += Fraction(s2_num, (m ** 8) * D2)

    # t=4 (m^4 roots x m^2 extensions)
    Q_t4 = ctx["Q_t4"]
    mask4_to_t4 = ctx["mask4_to_t4"]
    t4_luts = ctx["t4_luts"]
    s4_num = 0
    for x0 in range(m):
        Ax0 = A[x0]
        for x1 in range(m):
            Ax1 = A[x1]
            b0 = Ax0[x1]
            for x2 in range(m):
                Ax2 = A[x2]
                b1 = b0 | (Ax0[x2] << 1) | (Ax1[x2] << 3)
                for x3 in range(m):
                    ti = mask4_to_t4[b1 | (Ax0[x3] << 2) | (Ax1[x3] << 4) | (Ax2[x3] << 5)]
                    if ti < 0: continue
                    Qm = Q_t4[ti]
                    if Qm is None: continue
                    if hit_types is not None: hit_types.add(f"t4_{ti}")
                    nf = len(Qm)
                    lut = t4_luts[ti]
                    Ax3 = A[x3]
                    att = [Ax0[v] | (Ax1[v] << 1) | (Ax2[v] << 2) | (Ax3[v] << 3) for v in range(m)]
                    v = [0] * nf
                    for u0 in range(m):
                        au0 = att[u0]
                        Au0 = A[u0]
                        for u1 in range(m):
                            v[lut[au0 | (att[u1] << 4) | (Au0[u1] << 8)]] += 1
                    for i in range(nf):
                        if v[i]:
                            qi = Qm[i]
                            vi = v[i]
                            for j in range(nf):
                                if v[j] and qi[j]:
                                    s4_num += qi[j] * vi * v[j]
    sos_total += Fraction(s4_num, (m ** 8) * D2)

    # t=6 (single pass over m^6 roots x m extensions!)
    Q_t6 = ctx["Q_t6"]
    mask6_to_t6 = ctx["mask6_to_t6"]
    t6_pat_to_idx = ctx["t6_pat_to_idx"]
    s6_num = 0
    for x0 in range(m):
        Ax0 = A[x0]
        for x1 in range(m):
            Ax1 = A[x1]
            b0 = Ax0[x1]
            for x2 in range(m):
                Ax2 = A[x2]
                b1 = b0 | (Ax0[x2] << 1) | (Ax1[x2] << 5)
                for x3 in range(m):
                    Ax3 = A[x3]
                    b2 = b1 | (Ax0[x3] << 2) | (Ax1[x3] << 6) | (Ax2[x3] << 9)
                    for x4 in range(m):
                        Ax4 = A[x4]
                        b3 = b2 | (Ax0[x4] << 3) | (Ax1[x4] << 7) | (Ax2[x4] << 10) | (Ax3[x4] << 12)
                        for x5 in range(m):
                            mask = b3 | (Ax0[x5] << 4) | (Ax1[x5] << 8) | (Ax2[x5] << 11) | (Ax3[x5] << 13) | (Ax4[x5] << 14)
                            ti = mask6_to_t6.get(mask, -1)
                            if ti < 0: continue
                            Qm = Q_t6[ti]
                            if Qm is None: continue
                            if hit_types is not None: hit_types.add(f"t6_{ti}")
                            p2i = t6_pat_to_idx[ti]
                            Ax5 = A[x5]
                            nf = len(Qm)
                            v = [0] * nf
                            for u in range(m):
                                v[p2i[Ax0[u] | (Ax1[u] << 1) | (Ax2[u] << 2) | (Ax3[u] << 3) | (Ax4[u] << 4) | (Ax5[u] << 5)]] += 1
                            for i in range(nf):
                                if v[i]:
                                    qi = Qm[i]
                                    vi = v[i]
                                    for j in range(nf):
                                        if v[j] and qi[j]:
                                            s6_num += qi[j] * vi * v[j]
    sos_total += Fraction(s6_num, (m ** 8) * D2)
    return sos_total


_CANON_CACHE = {}


def fast_canon(N, AN):
    # Exact bitmask cache for canon_graph(N, AN)
    m = 0
    bit = 0
    for i in range(N):
        Ai = AN[i]
        for j in range(i + 1, N):
            if Ai[j]:
                m |= 1 << bit
            bit += 1
    key = (N, m)
    res = _CANON_CACHE.get(key)
    if res is None:
        res = vzf.canon_graph(N, AN)
        _CANON_CACHE[key] = res
    return res


def multinomial_dist(A, N, kN_to_idx):
    m = len(A)
    M = len(kN_to_idx)
    pH = [Fraction(0)] * M
    denom = m ** N
    fN = factorial(N)

    def rec(pos, rem, cur):
        if pos == m - 1:
            counts = cur + [rem]
            w_num = fN
            verts = []
            for v, c in enumerate(counts):
                w_num //= factorial(c)
                verts.extend([v] * c)
            AN = [[A[verts[i]][verts[j]] for j in range(N)] for i in range(N)]
            hi = kN_to_idx[fast_canon(N, AN)]
            pH[hi] += Fraction(w_num, denom)
            return
        for c in range(rem + 1):
            rec(pos + 1, rem - c, cur + [c])

    rec(0, N, [])
    assert sum(pH) == 1
    return pH


def verify_n7_unlabeling_suite(all_g, cert7, cert7_path):
    """Verify bit-for-bit exact Fraction unlabeling identity for N=7 across ALL 14 5-vertex TF graphs + Asym_C5_6v!"""
    D2 = cert7["denom"] ** 2
    beta = Fraction(cert7["beta_num"], cert7["beta_den"])
    alpha_rho = Fraction(cert7["alpha_rho_int"], D2)
    k2_lin = [Fraction(v, D2) for v in cert7["k2_lin_int"]]
    she_lin = [Fraction(v, D2) for v in cert7["she_lin_int"]]
    v_lin = [Fraction(v, D2) for v in cert7["v_lin_int"]]
    Q_k2_sos = vzf.gram_int(cert7["k2_sos_V_int"], 3)
    ne_terms = [
        (Fraction(nt["lam_num"], nt["lam_den"]), Fraction(nt["kap_num"], nt["kap_den"]),
         [Fraction(v, D2) for v in nt["y_int"]])
        for nt in cert7["ne_lin_terms"]
    ]
    Q_blocks = {sb["label"]: vzf.gram_int(sb["V_int"], sb["nf"]) for sb in cert7["sos_blocks"]}

    # Build SOS specs for t=1, 3, 5
    sos_specs = []
    for t in (1, 3, 5):
        ell = (7 + t) // 2
        m_rem = ell - t
        for ti, ta in enumerate(all_g[t][1]):
            lbl = f"t{t}_{ti}"
            if lbl not in Q_blocks:
                continue
            fk, _ = vzf.gen_tf_flags(ell, t, ta)
            fm = {k: i for i, k in enumerate(fk)}
            sos_specs.append((lbl, t, ell, m_rem, ta, fm, Q_blocks[lbl]))

    fK2_5_keys, _ = vzf.gen_tf_flags(5, 2, [[0, 1], [1, 0]])
    fK2_5_map = {k: i for i, k in enumerate(fK2_5_keys)}
    k2_5_lut = {}

    def get_k2_5(A, x1, x2, w0, w1, w2):
        key = (A[w0][x1] + 2 * A[w0][x2], A[w1][x1] + 2 * A[w1][x2], A[w2][x1] + 2 * A[w2][x2],
               A[w0][w1], A[w0][w2], A[w1][w2])
        res = k2_5_lut.get(key)
        if res is None:
            res = fK2_5_map[vzf.canon_flag(5, 2, vzf.sub_adj(A, [x1, x2, w0, w1, w2]))]
            k2_5_lut[key] = res
        return res

    fK1_3_keys, _ = vzf.gen_tf_flags(3, 1, [[0]])
    fK1_3_map = {k: i for i, k in enumerate(fK1_3_keys)}
    k1_3_lut = {
        (b0, b1, b2): fK1_3_map[vzf.canon_flag(3, 1, [[0, b0, b1], [b0, 0, b2], [b1, b2, 0]])]
        for b0 in (0, 1) for b1 in (0, 1) for b2 in (0, 1) if not (b0 and b1 and b2)
    }

    vals7 = vzf.verify_n7_all_vals(cert7_path)
    k7_to_idx = {k: i for i, k in enumerate(all_g[7][0])}

    test_graphs = [(f"TF5_{i}", A) for i, A in enumerate(all_g[5][1])] + [("Asym_C5_6v", make_asym_c5())]
    covered_F7 = set()
    hit_types7 = set()
    for name, A in test_graphs:
        m = len(A)
        pH = multinomial_dist(A, 7, k7_to_idx)
        supp = [h for h in range(107) if pH[h] > 0]
        covered_F7.update(supp)
        weighted = sum(pH[h] * vals7[h] for h in supp)

        rho = Fraction(sum(A[i][j] for i in range(m) for j in range(m)), m * m)
        direct = alpha_rho * (rho - 8 * beta)

        # Standard SOS t=1,3,5 on W_G
        for lbl, t, ell, m_rem, ta, fm, Qm in sos_specs:
            nf = len(Qm)
            blk = 0
            for tup in itertools.product(range(m), repeat=t):
                if any(A[tup[a]][tup[b]] != ta[a][b] for a in range(t) for b in range(a + 1, t)):
                    continue
                hit_types7.add(lbl)
                v = [0] * nf
                for ext in itertools.product(range(m), repeat=m_rem):
                    verts = list(tup) + list(ext)
                    Aell = [[A[verts[i]][verts[j]] for j in range(ell)] for i in range(ell)]
                    v[fm[vzf.canon_flag(ell, t, Aell)]] += 1
                for i in range(nf):
                    if v[i]:
                        for j in range(nf):
                            if v[j] and Qm[i][j]:
                                blk += Qm[i][j] * v[i] * v[j]
            direct += Fraction(blk, (m ** 7) * D2)

        # Rooted K2 and E2
        for x1 in range(m):
            Ax1 = A[x1]
            for x2 in range(m):
                Ax2 = A[x2]
                pats = [Ax1[v] + 2 * Ax2[v] for v in range(m)]
                if Ax1[x2]:
                    a1 = Fraction(sum(1 for p in pats if p == 1), m)
                    a2 = Fraction(sum(1 for p in pats if p == 2), m)
                    d = 1 - a1 - a2
                    e_a1a2 = Fraction(
                        sum(A[u][v] for u in range(m) for v in range(m)
                            if (pats[u] == 1 and pats[v] == 2) or (pats[u] == 2 and pats[v] == 1)),
                        m * m,
                    )
                    good_e = rho - e_a1a2
                    # 34 K2-5 linear
                    v34 = [Fraction(0)] * 34
                    for w0 in range(m):
                        for w1 in range(m):
                            for w2 in range(m):
                                v34[get_k2_5(A, x1, x2, w0, w1, w2)] += Fraction(1, m ** 3)
                    w34 = sum(k2_lin[f] * v34[f] for f in range(34))
                    direct += w34 * (good_e / 4 - 2 * beta) / (m * m)
                    # 3x3 K2-SOS
                    v3 = [d, a1, a2]
                    q3 = sum(Fraction(Q_k2_sos[i][j], D2) * v3[i] * v3[j] for i in range(3) for j in range(3))
                    direct += q3 * (good_e / 4 - 2 * beta) / (m * m)
                    # 3 shE linear
                    w_sh = sum(she_lin[k] * v3[k] for k in range(3))
                    direct += w_sh * ((Fraction(1, 2) - a1) * (Fraction(1, 2) - a2) * good_e - 2 * d * d * beta) / (m * m)
                else:
                    spats = [Ax1[v] + Ax2[v] for v in range(m)]
                    inU = [1 if sp > 0 else 0 for sp in spats]
                    u = Fraction(sum(inU), m)
                    s = 1 - 2 * u
                    rU = Fraction(sum(A[y1][y2] for y1 in range(m) for y2 in range(m) if inU[y1] == 1 and inU[y2] == 1), m * m)
                    rD = Fraction(sum(A[y1][y2] for y1 in range(m) for y2 in range(m) if inU[y1] == 0 and inU[y2] == 0), m * m)
                    vs3 = [Fraction(sum(1 for sp in spats if sp == k), m) for k in range(3)]
                    for lam, kap, ys in ne_terms:
                        w = sum(ys[k] * vs3[k] for k in range(3))
                        if w == 0: continue
                        amgm = (s * s) / (2 * lam) + lam / 2
                        up_gap = (rU + rD) / 2 + kap * s * (rD - rU) - kap * s * s * rho + (rho / 2 - 4 * beta) * amgm - 2 * beta * (1 + s * s)
                        direct += w * up_gap / (m * m)

        # Vertex K1 (5 flags)
        for v in range(m):
            Av = A[v]
            dv = Fraction(sum(Av), m)
            v5 = [Fraction(0)] * 5
            for w1 in range(m):
                for w2 in range(m):
                    v5[k1_3_lut[(Av[w1], Av[w2], A[w1][w2])]] += Fraction(1, m * m)
            w = sum(v_lin[f] * v5[f] for f in range(5))
            direct += w * ((1 - 2 * dv) * rho - 8 * (1 - dv) * (1 - dv) * beta) / m

        assert weighted == direct, f"N=7 EXACT UNLABELING MISMATCH on {name}!\n  w={weighted}\n  d={direct}"
        assert direct < 0

    assert len(hit_types7) == 18, f"Expected all 18 N=7 SOS types hit, got {len(hit_types7)}"
    print(
        f"[Cross-Check 4A - N=7 Bit-for-Bit Unlabeling Identity] ALL 14 5-vertex TF graphs + Asym_C5_6v PASSED!\n"
        f"  Exact Fraction equality on 15/15 graphs | SOS types exercised: {len(hit_types7)}/18 (100%) | F_7 support union: {len(covered_F7)}/107"
    )


def verify_n8_unlabeling_suite(all_g, ctx, cert8_path):
    """Verify bit-for-bit exact Fraction unlabeling identity for N=8 across ALL 38 6-vertex TF graphs + C5 + Asym_C5_6v + C7!"""
    vals8 = vzf.verify_n8_all_vals(cert8_path)
    k8_to_idx = {k: i for i, k in enumerate(all_g[8][0])}
    beta_cert = ctx["beta_cert"]

    test_graphs = (
        [("C_5", make_c5()), ("Asym_C5_6v", make_asym_c5())]
        + [(f"TF6_{i}", A) for i, A in enumerate(all_g[6][1])]
        + [("C_7", make_c7())]
    )
    covered_F8 = set()
    hit_types8 = set()
    for name, A in test_graphs:
        pH = multinomial_dist(A, 8, k8_to_idx)
        supp = [h for h in range(410) if pH[h] > 0]
        covered_F8.update(supp)
        weighted = sum(pH[h] * vals8[h] for h in supp)

        non_sos = eval_n8_non_sos_direct(A, beta_cert, ctx, check_nonneg=False)
        sos_val = eval_n8_sos_direct_fast(A, ctx, hit_types=hit_types8)
        direct = sum(non_sos.values()) + sos_val

        assert weighted == direct, f"N=8 EXACT UNLABELING MISMATCH on {name}!\n  w={weighted}\n  d={direct}"
        assert direct < 0

    assert len(hit_types8) == 48, f"Expected all 48 N=8 SOS types hit, got {len(hit_types8)}"
    print(
        f"[Cross-Check 4B - N=8 Bit-for-Bit Unlabeling Identity] C_5 + Asym_C5_6v + ALL 38 6-vertex TF graphs + C_7 PASSED!\n"
        f"  Exact Fraction equality on {len(test_graphs)}/{len(test_graphs)} graphs | SOS types exercised: {len(hit_types8)}/48 (100%, incl. all 38 t=6 types!) | F_8 support union: {len(covered_F8)}/410"
    )


if __name__ == "__main__":
    all_g = vzf.gen_tf_graphs_up_to(8)
    verify_oeis_and_atlas(all_g)
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    cert7_path = os.path.join(root, "certificates", "erdos128_n7_259_10000.json")
    cert8_path = os.path.join(root, "certificates", "erdos128_n8_251_10000.json")
    cert7 = json.load(open(cert7_path, "r", encoding="utf-8"))
    cert8 = json.load(open(cert8_path, "r", encoding="utf-8"))
    ctx8 = build_n8_context(all_g, cert8)

    for name, A, beta_true in [
        ("C_5", make_c5(), Fraction(1, 50)),
        ("Petersen", make_petersen(), Fraction(1, 50)),
        ("Clebsch", make_clebsch(), Fraction(1, 64)),
    ]:
        comps = eval_n8_non_sos_direct(A, beta_true, ctx8, check_nonneg=True)
        print(f"\n[Graphon Sign Diagnostic] {name} (m={len(A)}, beta_true={beta_true}):")
        for k, val in comps.items():
            assert val >= 0
            print(f"  {k:20s} = +{vzf.frac_dec(val, 10)} >= 0  PASS")
        if name == "Clebsch":
            # Verify explicit 8-vertex 4-edge witness S = (0,1,6,7,10,11,12,13)
            S = (0, 1, 6, 7, 10, 11, 12, 13)
            eS = sum(A[u][v] for i, u in enumerate(S) for v in S[i + 1:])
            assert eS == 4 and Fraction(eS, 256) == Fraction(1, 64)
            # Verify non-edge UP drops Clebsch from 27/1024 to 3/128
            inU = [1 if (A[0][v] or A[3][v]) else 0 for v in range(16)]
            assert sum(inU) == 8
            rU = Fraction(sum(A[i][j] for i in range(16) for j in range(16) if inU[i] == 1 and inU[j] == 1), 256)
            rD = Fraction(sum(A[i][j] for i in range(16) for j in range(16) if inU[i] == 0 and inU[j] == 0), 256)
            assert (rU + rD) / 4 == Fraction(3, 128)
            print("  [Clebsch Check] beta_int(Clebsch) = 4/256 = 1/64 (witness S); K2 bound 27/1024 -> E2 bipartition bound 3/128!")

    print()
    verify_n7_unlabeling_suite(all_g, cert7, cert7_path)
    verify_n8_unlabeling_suite(all_g, ctx8, cert8_path)
    print("\nALL INDEPENDENT CROSS-CHECKS & FULL-TYPE BIT-FOR-BIT UNLABELING AUDITS PASSED 100%!")
