"""
Independent, 100% ZERO-FLOAT, pure Python stdlib verifier for the exact rational
Flag Algebra certificates of Erdos Problem #128 (Sparse Halves in Triangle-Free Graphs):
  - N=7 (107 triangle-free graphs): beta(G) <= 259/10000 = 0.0259
  - N=8 (410 triangle-free graphs): beta(G) <= 251/10000 = 0.0251

Strict guarantees:
  - Uses ONLY Python standard library (fractions.Fraction, arbitrary-precision int).
  - ZERO floating-point literals, ZERO calls to float(), ZERO numpy/scipy/cvxpy.
  - Self-audits its own AST for 0 float literals and 0 float names before verifying.
  - Generates all unlabeled triangle-free graphs (107 for N=7, 410 for N=8) from scratch.
  - Forms every PSD matrix constructively as Q = V^T V in exact original flag coordinates.
  - Verifies nonnegativity of all linear/density multipliers and exact strict negativity
    L(H) <= -eps < 0 on EVERY SINGLE triangle-free graph H (107 at N=7; 410 at N=8)!
"""

import ast
import hashlib
import itertools
import json
import os
from fractions import Fraction
from math import comb, lcm


def mask_to_adj(n, mask, pairs):
    adj = [[0] * n for _ in range(n)]
    for idx, (i, j) in enumerate(pairs):
        if (mask >> idx) & 1:
            adj[i][j] = adj[j][i] = 1
    return adj


def has_triangle(n, adj):
    for i in range(n):
        Ai = adj[i]
        for j in range(i + 1, n):
            if Ai[j]:
                Aj = adj[j]
                for k in range(j + 1, n):
                    if Ai[k] and Aj[k]:
                        return True
    return False


def canon_graph(n, adj):
    degs = [sum(adj[i]) for i in range(n)]
    if sum(degs) == 0:
        return 0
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


def gram_int(V, n):
    """Exact integer Gram matrix V^T @ V of size (n x n) from integer rows V."""
    Q = [[0] * n for _ in range(n)]
    for row in V:
        assert len(row) == n
        nz = [(i, row[i]) for i in range(n) if row[i] != 0]
        for i, ri in nz:
            qi = Q[i]
            for j, rj in nz:
                qi[j] += ri * rj
    return Q


def frac_dec(fr, digits=10):
    """Format exact Fraction as decimal string using pure integer arithmetic (ZERO float!)."""
    sign = "-" if fr < 0 else ""
    fr = abs(fr)
    scaled = (fr.numerator * (10 ** digits)) // fr.denominator
    ip = scaled // (10 ** digits)
    fp = scaled % (10 ** digits)
    return f"{sign}{ip}.{fp:0{digits}d}"


_N7_VALS_CACHE = {}


def verify_n7(cert_path, return_all=False):
    with open(cert_path, "rb") as f:
        raw = f.read()
    sha = hashlib.sha256(raw).hexdigest()
    cert = json.loads(raw.decode("utf-8"))
    assert cert["N"] == 7 and cert["scale"] == 5040
    SCALE = 5040
    D = cert["denom"]
    D2 = D * D
    beta = Fraction(cert["beta_num"], cert["beta_den"])

    print(f"[N=7 Zero-Float Verifier] cert={os.path.basename(cert_path)}")
    print(f"  SHA-256: {sha}")
    print(f"  Target bound: beta <= {beta} = {frac_dec(beta, 6)}")

    alpha_rho = Fraction(cert["alpha_rho_int"], D2)
    assert alpha_rho >= 0
    k2_lin = [Fraction(v, D2) for v in cert["k2_lin_int"]]
    assert len(k2_lin) == 34 and all(v >= 0 for v in k2_lin)
    she_lin = [Fraction(v, D2) for v in cert["she_lin_int"]]
    assert len(she_lin) == 3 and all(v >= 0 for v in she_lin)
    v_lin = [Fraction(v, D2) for v in cert["v_lin_int"]]
    assert len(v_lin) == 5 and all(v >= 0 for v in v_lin)

    Q_k2_sos = gram_int(cert["k2_sos_V_int"], 3) if cert["k2_sos_V_int"] else [[0] * 3 for _ in range(3)]
    ne_terms = []
    for nt in cert["ne_lin_terms"]:
        lam = Fraction(nt["lam_num"], nt["lam_den"])
        kap = Fraction(nt["kap_num"], nt["kap_den"])
        assert lam > 0 and Fraction(0) <= kap <= Fraction(1, 2)
        ys = [Fraction(v, D2) for v in nt["y_int"]]
        assert len(ys) == 3 and all(v >= 0 for v in ys)
        ne_terms.append((lam, kap, ys))

    all_g = gen_tf_graphs_up_to(7)
    keys7, adjs7 = all_g[7]
    M = len(keys7)
    assert M == 107

    # Constructive Gram matrices for all active SOS blocks
    Q_blocks = {}
    total_sq = 0
    for sb in cert["sos_blocks"]:
        Q_blocks[sb["label"]] = gram_int(sb["V_int"], sb["nf"])
        total_sq += len(sb["V_int"])

    # Build SOS specs (t=1, 3, 5)
    sos_specs = []
    for t in (1, 3, 5):
        ell = (7 + t) // 2
        m_rem = ell - t
        t_adjs = all_g[t][1]
        denom = 1
        for k in range(t):
            denom *= 7 - k
        denom *= comb(7 - t, m_rem)
        mult = SCALE // denom
        for ti, ta in enumerate(t_adjs):
            lbl = f"t{t}_{ti}"
            if lbl not in Q_blocks:
                continue
            fk, _ = gen_tf_flags(ell, t, ta)
            assert len(fk) == len(Q_blocks[lbl])
            fm = {k: i for i, k in enumerate(fk)}
            sos_specs.append((t, ell, m_rem, mult, ta, fm, Q_blocks[lbl]))

    # LUTs for K2-5 flags and K1-3 flags
    fK2_5_keys, _ = gen_tf_flags(5, 2, [[0, 1], [1, 0]])
    fK2_5_map = {k: i for i, k in enumerate(fK2_5_keys)}
    assert len(fK2_5_keys) == 34
    k2_5_lut = {}

    def get_k2_5(A, x1, x2, w0, w1, w2):
        key = (
            A[w0][x1] + 2 * A[w0][x2],
            A[w1][x1] + 2 * A[w1][x2],
            A[w2][x1] + 2 * A[w2][x2],
            A[w0][w1], A[w0][w2], A[w1][w2],
        )
        res = k2_5_lut.get(key)
        if res is None:
            res = fK2_5_map[canon_flag(5, 2, sub_adj(A, [x1, x2, w0, w1, w2]))]
            k2_5_lut[key] = res
        return res

    fK1_3_keys, _ = gen_tf_flags(3, 1, [[0]])
    fK1_3_map = {k: i for i, k in enumerate(fK1_3_keys)}
    assert len(fK1_3_keys) == 5
    k1_3_lut = {}
    for b0 in (0, 1):
        for b1 in (0, 1):
            for b2 in (0, 1):
                if not (b0 and b1 and b2):
                    k1_3_lut[(b0, b1, b2)] = fK1_3_map[canon_flag(3, 1, [[0, b0, b1], [b0, 0, b2], [b1, b2, 0]])]

    # Precombine exact rational coefficients across all ne_terms per pw in {0, 1, 2}!
    # For each pw, L_ne_pw = c_1*ne_1 + c_s2*ne_s2 + c_rUD*ne_rUD + c_rho*ne_rho + c_rhos2*ne_rhos2 + c_sr*srDmU
    ne_c1 = [Fraction(0)] * 3
    ne_cs2 = [Fraction(0)] * 3
    ne_crUD = [Fraction(0)] * 3
    ne_crho = [Fraction(0)] * 3
    ne_crhos2 = [Fraction(0)] * 3
    ne_csr = [Fraction(0)] * 3
    for lam, kap, ys in ne_terms:
        half_lam = lam / 2
        inv_2lam = Fraction(1, 2) / lam
        for pw in range(3):
            y = ys[pw]
            if y == 0:
                continue
            ne_crUD[pw] += y * Fraction(1, 2)
            ne_csr[pw] += y * kap
            ne_crho[pw] += y * Fraction(1, 2) * half_lam
            ne_crhos2[pw] += y * (Fraction(1, 2) * inv_2lam - kap)
            ne_c1[pw] += y * (-2 * beta - 4 * beta * half_lam)
            ne_cs2[pw] += y * (-2 * beta - 4 * beta * inv_2lam)

    max_val = None
    min_val = None
    all_vals = []
    for h, A in enumerate(adjs7):
        # 1. Edge density term: alpha_rho * (p_K2 - 8*beta)
        e_ord = sum(A[i][j] for i in range(7) for j in range(7) if i != j)
        val = alpha_rho * (Fraction(e_ord, 42) - 8 * beta)

        # 2. Standard SOS blocks (exact integer sum divided by SCALE * D2)
        sos_int = 0
        for t, ell, m_rem, mult, ta, fm, Qm in sos_specs:
            s_blk = 0
            for tup in itertools.permutations(range(7), t):
                if any(A[tup[a]][tup[b]] != ta[a][b] for a in range(t) for b in range(a + 1, t)):
                    continue
                rem = [v for v in range(7) if v not in tup]
                tl = list(tup)
                for A_set in itertools.combinations(rem, m_rem):
                    A_list = list(A_set)
                    B_list = [v for v in rem if v not in A_set]
                    i1 = fm[canon_flag(ell, t, sub_adj(A, tl + A_list))]
                    i2 = fm[canon_flag(ell, t, sub_adj(A, tl + B_list))]
                    s_blk += Qm[i1][i2]
            sos_int += mult * s_blk
        val += Fraction(sos_int, SCALE * D2)

        # 3. Rooted K2 + E2 constraints (accumulated at scale 5040)
        k2_acc = Fraction(0)
        k2_sos_lhs = 0
        k2_sos_rhs4 = 0
        she_acc = Fraction(0)
        ne_acc = Fraction(0)
        for x1 in range(7):
            Ax1 = A[x1]
            for x2 in range(7):
                if x2 == x1:
                    continue
                Ax2 = A[x2]
                rem5 = [v for v in range(7) if v != x1 and v != x2]
                if Ax1[x2]:
                    pats = [Ax1[v] + 2 * Ax2[v] for v in rem5]
                    for i1 in range(5):
                        y1 = rem5[i1]
                        Ay1 = A[y1]
                        py1 = pats[i1]
                        for i2 in range(5):
                            if i2 == i1:
                                continue
                            y2 = rem5[i2]
                            is_e = Ay1[y2]
                            is_a1a2 = 1 if (is_e and ((py1 == 1 and pats[i2] == 2) or (py1 == 2 and pats[i2] == 1))) else 0
                            good_e = 1 if (is_e and not is_a1a2) else 0
                            r3 = [rem5[k] for k in range(5) if k != i1 and k != i2]
                            r3p = [pats[k] for k in range(5) if k != i1 and k != i2]
                            fi = get_k2_5(A, x1, x2, r3[0], r3[1], r3[2])
                            yk = k2_lin[fi]
                            if yk != 0:
                                k2_acc += yk * (Fraction(6 * good_e, 4) - 12 * beta)
                            for a in range(3):
                                pa = r3p[a]
                                for b in range(3):
                                    if b != a:
                                        qab = Q_k2_sos[pa][r3p[b]]
                                        if qab != 0:
                                            k2_sos_lhs += qab
                                            if good_e:
                                                k2_sos_rhs4 += qab
                            for wi in range(3):
                                pw = r3p[wi]
                                ys = she_lin[pw]
                                if ys == 0:
                                    continue
                                if wi == 0:
                                    pz1, pz2 = r3p[1], r3p[2]
                                elif wi == 1:
                                    pz1, pz2 = r3p[0], r3p[2]
                                else:
                                    pz1, pz2 = r3p[0], r3p[1]
                                if pz1 == 0 and pz2 == 0:
                                    she_acc -= ys * (4 * beta)
                                if good_e:
                                    e1_1 = Fraction(1, 2) - (1 if pz1 == 1 else 0)
                                    e2_2 = Fraction(1, 2) - (1 if pz2 == 2 else 0)
                                    e1_2 = Fraction(1, 2) - (1 if pz2 == 1 else 0)
                                    e2_1 = Fraction(1, 2) - (1 if pz1 == 2 else 0)
                                    she_acc += ys * (e1_1 * e2_2 + e1_2 * e2_1)
                else:
                    spats = [Ax1[v] + Ax2[v] for v in rem5]
                    inU = [1 if sp > 0 else 0 for sp in spats]
                    sval = [1 - 2 * u for u in inU]
                    for i1 in range(5):
                        y1 = rem5[i1]
                        Ay1 = A[y1]
                        u1 = inU[i1]
                        for i2 in range(5):
                            if i2 == i1:
                                continue
                            y2 = rem5[i2]
                            is_e = Ay1[y2]
                            u2 = inU[i2]
                            same_side = 1 if (is_e and u1 == u2) else 0
                            du_sign = (1 if u1 == 0 else -1) if same_side else 0
                            r3i = [k for k in range(5) if k != i1 and k != i2]
                            for wi_pos in range(3):
                                pw = spats[r3i[wi_pos]]
                                if wi_pos == 0:
                                    z1i, z2i = r3i[1], r3i[2]
                                elif wi_pos == 1:
                                    z1i, z2i = r3i[0], r3i[2]
                                else:
                                    z1i, z2i = r3i[0], r3i[1]
                                s1, s2 = sval[z1i], sval[z2i]
                                ss2 = 2 * s1 * s2
                                ne_acc += 2 * ne_c1[pw] + ss2 * ne_cs2[pw]
                                if is_e:
                                    ne_acc += 2 * ne_crho[pw] + ss2 * ne_crhos2[pw]
                                    if same_side:
                                        ne_acc += 2 * ne_crUD[pw] + du_sign * (s1 + s2) * ne_csr[pw]

        val += (k2_acc + she_acc + ne_acc) / SCALE
        val += (Fraction(k2_sos_rhs4, 4) - 2 * beta * k2_sos_lhs) / (SCALE * D2)

        # 4. Vertex K1 constraints (scale 5040)
        v_acc = Fraction(0)
        for v in range(7):
            Av = A[v]
            rem6 = [u for u in range(7) if u != v]
            for a in range(6):
                w1 = rem6[a]
                for b in range(a + 1, 6):
                    w2 = rem6[b]
                    yv = v_lin[k1_3_lut[(Av[w1], Av[w2], A[w1][w2])]]
                    if yv == 0:
                        continue
                    rem4 = [rem6[k] for k in range(6) if k != a and k != b]
                    for i1 in range(4):
                        y1 = rem4[i1]
                        Ay1 = A[y1]
                        for i2 in range(4):
                            if i2 == i1:
                                continue
                            is_e = Ay1[rem4[i2]]
                            z = [rem4[k] for k in range(4) if k != i1 and k != i2]
                            m1 = 1 - Av[z[0]]
                            m2 = 1 - Av[z[1]]
                            v_acc -= yv * (32 * beta * m1 * m2)
                            if is_e:
                                v_acc += yv * (2 * ((1 - 2 * Av[z[0]]) + (1 - 2 * Av[z[1]])))
        val += v_acc / SCALE

        all_vals.append(val)
        if max_val is None or val > max_val:
            max_val = val
        if min_val is None or val < min_val:
            min_val = val

    assert max_val < 0, f"N=7 FAILED: max_val = {max_val}"
    if not return_all:
        print(f"  ALL 107 triangle-free 7-vertex graphs STRICTLY NEGATIVE! ({len(sos_specs)} SOS blocks, {total_sq} squares)")
        print(f"  Exact max L(H) = -{frac_dec(-max_val, 10)} < 0  (min = {frac_dec(min_val, 6)}) -> PASS!")
        print(f"  Exact rational eps = {-max_val}")
        return max_val
    return all_vals


def verify_n7_all_vals(cert_path):
    if cert_path not in _N7_VALS_CACHE:
        _N7_VALS_CACHE[cert_path] = verify_n7(cert_path, return_all=True)
    return _N7_VALS_CACHE[cert_path]


_N8_VALS_CACHE = {}


def verify_n8(cert_path, return_all=False):
    with open(cert_path, "rb") as f:
        raw = f.read()
    sha = hashlib.sha256(raw).hexdigest()
    cert = json.loads(raw.decode("utf-8"))
    assert cert["N"] == 8 and cert["scale"] == 40320
    SCALE = 40320
    D = cert["denom"]
    D2 = D * D
    beta = Fraction(cert["beta_num"], cert["beta_den"])

    print(f"\n[N=8 Zero-Float Verifier] cert={os.path.basename(cert_path)}")
    print(f"  SHA-256: {sha}")
    print(f"  Target bound: beta <= {beta} = {frac_dec(beta, 6)}")

    alpha_rho = Fraction(cert["alpha_rho_int"], D2)
    assert alpha_rho >= 0
    ne_v6_lin = [Fraction(v, D2) for v in cert["ne_v6_lin_int"]]
    assert len(ne_v6_lin) == 15 and all(v >= 0 for v in ne_v6_lin)
    v_lin = [Fraction(v, D2) for v in cert["v_lin_int"]]
    assert len(v_lin) == 12 and all(v >= 0 for v in v_lin)

    Q_k2_sos = gram_int(cert["k2_sos_V_int"], 10) if cert["k2_sos_V_int"] else [[0] * 10 for _ in range(10)]
    Q_she_sos = gram_int(cert["she_sos_V_int"], 3) if cert["she_sos_V_int"] else [[0] * 3 for _ in range(3)]
    Q_nev4_sos = gram_int(cert["ne_v4_sos_V_int"], 15) if cert["ne_v4_sos_V_int"] else [[0] * 15 for _ in range(15)]

    # Precombine exact rational coefficients for ne_lin_terms (15 E2-flags) and ne_sos_terms (4x4 E2-SOS)!
    ne_c1 = [Fraction(0)] * 15
    ne_cs2 = [Fraction(0)] * 15
    ne_crUD = [Fraction(0)] * 15
    ne_crho = [Fraction(0)] * 15
    ne_crhos2 = [Fraction(0)] * 15
    ne_csr = [Fraction(0)] * 15
    for nt in cert["ne_lin_terms"]:
        lam = Fraction(nt["lam_num"], nt["lam_den"])
        kap = Fraction(nt["kap_num"], nt["kap_den"])
        assert lam > 0 and Fraction(0) <= kap <= Fraction(1, 2)
        ys = [Fraction(v, D2) for v in nt["y_int"]]
        assert len(ys) == 15 and all(v >= 0 for v in ys)
        half_lam = lam / 2
        inv_2lam = Fraction(1, 2) / lam
        for f in range(15):
            y = ys[f]
            if y == 0:
                continue
            ne_crUD[f] += y * Fraction(1, 2)
            ne_csr[f] += y * kap
            ne_crho[f] += y * Fraction(1, 2) * half_lam
            ne_crhos2[f] += y * (Fraction(1, 2) * inv_2lam - kap)
            ne_c1[f] += y * (-2 * beta - 4 * beta * half_lam)
            ne_cs2[f] += y * (-2 * beta - 4 * beta * inv_2lam)

    nes_c1 = [[Fraction(0)] * 4 for _ in range(4)]
    nes_cs2 = [[Fraction(0)] * 4 for _ in range(4)]
    nes_crUD = [[Fraction(0)] * 4 for _ in range(4)]
    nes_crho = [[Fraction(0)] * 4 for _ in range(4)]
    nes_crhos2 = [[Fraction(0)] * 4 for _ in range(4)]
    nes_csr = [[Fraction(0)] * 4 for _ in range(4)]
    total_r_sq = len(cert["k2_sos_V_int"]) + len(cert["she_sos_V_int"]) + len(cert["ne_v4_sos_V_int"])
    for st in cert["ne_sos_terms"]:
        lam = Fraction(st["lam_num"], st["lam_den"])
        kap = Fraction(st["kap_num"], st["kap_den"])
        assert lam > 0 and Fraction(0) <= kap <= Fraction(1, 2)
        Qr = gram_int(st["V_int"], 4)
        total_r_sq += len(st["V_int"])
        half_lam = lam / 2
        inv_2lam = Fraction(1, 2) / lam
        for a in range(4):
            for b in range(4):
                q = Fraction(Qr[a][b], D2)
                if q == 0:
                    continue
                nes_crUD[a][b] += q * Fraction(1, 2)
                nes_csr[a][b] += q * kap
                nes_crho[a][b] += q * Fraction(1, 2) * half_lam
                nes_crhos2[a][b] += q * (Fraction(1, 2) * inv_2lam - kap)
                nes_c1[a][b] += q * (-2 * beta - 4 * beta * half_lam)
                nes_cs2[a][b] += q * (-2 * beta - 4 * beta * inv_2lam)

    # Scale ALL ne_c*, nes_c* to exact arbitrary-precision ints via their exact LCM!
    all_ne_fracs = (
        ne_c1 + ne_cs2 + ne_crUD + ne_crho + ne_crhos2 + ne_csr
        + [x for row in (nes_c1 + nes_cs2 + nes_crUD + nes_crho + nes_crhos2 + nes_csr) for x in row]
    )
    L_ne = lcm(*(fr.denominator for fr in all_ne_fracs))
    ne_c1_i = [int(fr * L_ne) for fr in ne_c1]
    ne_cs2_i = [int(fr * L_ne) for fr in ne_cs2]
    ne_crUD_i = [int(fr * L_ne) for fr in ne_crUD]
    ne_crho_i = [int(fr * L_ne) for fr in ne_crho]
    ne_crhos2_i = [int(fr * L_ne) for fr in ne_crhos2]
    ne_csr_i = [int(fr * L_ne) for fr in ne_csr]
    nes_c1_i = [[int(fr * L_ne) for fr in row] for row in nes_c1]
    nes_cs2_i = [[int(fr * L_ne) for fr in row] for row in nes_cs2]
    nes_crUD_i = [[int(fr * L_ne) for fr in row] for row in nes_crUD]
    nes_crho_i = [[int(fr * L_ne) for fr in row] for row in nes_crho]
    nes_crhos2_i = [[int(fr * L_ne) for fr in row] for row in nes_crhos2]
    nes_csr_i = [[int(fr * L_ne) for fr in row] for row in nes_csr]
    ne_v6_int = cert["ne_v6_lin_int"]

    # Generate all triangle-free graphs up to N=8 from scratch!
    all_g = gen_tf_graphs_up_to(8)
    keys8, adjs8 = all_g[8]
    M = len(keys8)
    assert M == 410

    # Constructive Gram matrices in ORIGINAL coordinates for every active standard SOS block!
    Q_t0 = None
    Q_t2 = [None] * 2
    Q_t4 = [None] * 7
    Q_t6 = [None] * 38
    total_sos_sq = 0
    for sb in cert["sos_blocks"]:
        lbl = sb["label"]
        Qm = gram_int(sb["V_int"], sb["nf"])
        total_sos_sq += len(sb["V_int"])
        if lbl == "t0_0":
            assert sb["nf"] == 7
            Q_t0 = Qm
        elif lbl.startswith("t2_"):
            Q_t2[int(lbl.split("_")[1])] = Qm
        elif lbl.startswith("t4_"):
            Q_t4[int(lbl.split("_")[1])] = Qm
        elif lbl.startswith("t6_"):
            Q_t6[int(lbl.split("_")[1])] = Qm
        else:
            raise ValueError(f"Unknown SOS block {lbl}")

    print(f"  Constructed exact integer Gram matrices from {total_sos_sq} SOS + {total_r_sq} rooted-SOS squares.")

    # Build fast exact LUTs for t=0, 2, 4, 6 + size-4 K2/E2/K1 flags!
    fk0, _ = gen_tf_flags(4, 0, [])
    fm0 = {k: i for i, k in enumerate(fk0)}
    pairs4 = [(i, j) for i in range(4) for j in range(i + 1, 4)]
    lut4 = [-1] * 64
    for m in range(64):
        A4 = mask_to_adj(4, m, pairs4)
        if not has_triangle(4, A4):
            lut4[m] = fm0[canon_flag(4, 0, A4)]

    t2_luts = []
    for ti, ta in enumerate(all_g[2][1]):
        fk, _ = gen_tf_flags(5, 2, ta)
        fm = {k: i for i, k in enumerate(fk)}
        if Q_t2[ti] is not None:
            assert len(Q_t2[ti]) == len(fk)
        lut = [-1] * 512
        for m in range(512):
            A5 = [[0] * 5 for _ in range(5)]
            A5[0][1] = A5[1][0] = ta[0][1]
            for u in range(3):
                if (m >> (2 * u)) & 1:
                    A5[0][2 + u] = A5[2 + u][0] = 1
                if (m >> (2 * u + 1)) & 1:
                    A5[1][2 + u] = A5[2 + u][1] = 1
            if (m >> 6) & 1: A5[2][3] = A5[3][2] = 1
            if (m >> 7) & 1: A5[2][4] = A5[4][2] = 1
            if (m >> 8) & 1: A5[3][4] = A5[4][3] = 1
            if not has_triangle(5, A5):
                lut[m] = fm[canon_flag(5, 2, A5)]
        t2_luts.append(lut)

    t4_adjs = all_g[4][1]
    mask4_to_t4 = [-1] * 64
    t4_luts = []
    for ti, ta in enumerate(t4_adjs):
        m = ta[0][1] | (ta[0][2] << 1) | (ta[0][3] << 2) | (ta[1][2] << 3) | (ta[1][3] << 4) | (ta[2][3] << 5)
        mask4_to_t4[m] = ti
        fk, _ = gen_tf_flags(6, 4, ta)
        fm = {k: i for i, k in enumerate(fk)}
        if Q_t4[ti] is not None:
            assert len(Q_t4[ti]) == len(fk)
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
            if not has_triangle(6, A6):
                lut[m9] = fm[canon_flag(6, 4, A6)]
        t4_luts.append(lut)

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
        fk, _ = gen_tf_flags(7, 6, ta)
        fm = {k: i for i, k in enumerate(fk)}
        if Q_t6[ti] is not None:
            assert len(Q_t6[ti]) == len(fk)
        p2i = [-1] * 64
        for pat in range(64):
            A7 = [[0] * 7 for _ in range(7)]
            for a in range(6):
                for b in range(6):
                    A7[a][b] = ta[a][b]
            for a in range(6):
                if (pat >> a) & 1:
                    A7[6][a] = A7[a][6] = 1
            if not has_triangle(7, A7):
                p2i[pat] = fm[canon_flag(7, 6, A7)]
        t6_pat_to_idx.append(p2i)

    # Size-4 K2, E2, K1 LUTs
    fk2, _ = gen_tf_flags(4, 2, [[0, 1], [1, 0]])
    fm_k2 = {k: i for i, k in enumerate(fk2)}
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
                k2_4_lut[(p1, p2, e12)] = fm_k2[canon_flag(4, 2, a)]

    fe2, _ = gen_tf_flags(4, 2, [[0, 0], [0, 0]])
    fm_e2 = {k: i for i, k in enumerate(fe2)}
    e2_4_lut = {}
    for p1 in range(4):
        for p2 in range(4):
            for e12 in (0, 1):
                if e12 and (((p1 & 1) and (p2 & 1)) or ((p1 >> 1) and (p2 >> 1))):
                    continue
                a = [[0, 0, p1 & 1, p2 & 1], [0, 0, p1 >> 1, p2 >> 1],
                     [p1 & 1, p1 >> 1, 0, e12], [p2 & 1, p2 >> 1, e12, 0]]
                e2_4_lut[(p1, p2, e12)] = fm_e2[canon_flag(4, 2, a)]

    fk1, _ = gen_tf_flags(4, 1, [[0]])
    fm_k1 = {k: i for i, k in enumerate(fk1)}
    k1_4_lut = {}
    for m in range(64):
        A4 = [[0] * 4 for _ in range(4)]
        for i in range(3):
            if (m >> i) & 1: A4[0][i + 1] = A4[i + 1][0] = 1
        if (m >> 3) & 1: A4[1][2] = A4[2][1] = 1
        if (m >> 4) & 1: A4[1][3] = A4[3][1] = 1
        if (m >> 5) & 1: A4[2][3] = A4[3][2] = 1
        if not has_triangle(4, A4):
            k1_4_lut[m] = fm_k1[canon_flag(4, 1, A4)]

    combos84 = [(c, tuple(v for v in range(8) if v not in c)) for c in itertools.combinations(range(8), 4)]
    combos63 = [(c, tuple(i for i in range(6) if i not in c)) for c in itertools.combinations(range(6), 3)]
    combos73 = [(c, tuple(i for i in range(7) if i not in c)) for c in itertools.combinations(range(7), 3)]
    splits4 = ((0, 1, 2, 3), (0, 2, 1, 3), (0, 3, 1, 2), (1, 2, 0, 3), (1, 3, 0, 2), (2, 3, 0, 1))

    max_val = None
    min_val = None
    all_vals = []
    for h, A in enumerate(adjs8):
        # 1. Edge density term: alpha_rho * (p_K2 - 8*beta)
        e_ord = sum(A[i][j] for i in range(8) for j in range(8) if i != j)
        val = alpha_rho * (Fraction(e_ord, 56) - 8 * beta)

        # 2. Standard SOS blocks (all scaled to 40320!)
        sos_int = 0
        # (a) t=0 (70 splits -> mult 40320/70 = 576)
        if Q_t0 is not None:
            s0 = 0
            for a, b in combos84:
                m1 = A[a[0]][a[1]] | (A[a[0]][a[2]] << 1) | (A[a[0]][a[3]] << 2) | (A[a[1]][a[2]] << 3) | (A[a[1]][a[3]] << 4) | (A[a[2]][a[3]] << 5)
                m2 = A[b[0]][b[1]] | (A[b[0]][b[2]] << 1) | (A[b[0]][b[3]] << 2) | (A[b[1]][b[2]] << 3) | (A[b[1]][b[3]] << 4) | (A[b[2]][b[3]] << 5)
                s0 += Q_t0[lut4[m1]][lut4[m2]]
            sos_int += 576 * s0

        # (b) t=2 (56 * 20 = 1120 splits -> mult 40320/1120 = 36)
        s2 = 0
        for x0 in range(8):
            Ax0 = A[x0]
            for x1 in range(8):
                if x1 == x0: continue
                ti = Ax0[x1]
                Qm = Q_t2[ti]
                if Qm is None: continue
                lut = t2_luts[ti]
                Ax1 = A[x1]
                rem = [v for v in range(8) if v != x0 and v != x1]
                att = [Ax0[v] | (Ax1[v] << 1) for v in rem]
                for (i0, i1, i2), (j0, j1, j2) in combos63:
                    a0, a1, a2 = rem[i0], rem[i1], rem[i2]
                    b0, b1, b2 = rem[j0], rem[j1], rem[j2]
                    mA = att[i0] | (att[i1] << 2) | (att[i2] << 4) | (A[a0][a1] << 6) | (A[a0][a2] << 7) | (A[a1][a2] << 8)
                    mB = att[j0] | (att[j1] << 2) | (att[j2] << 4) | (A[b0][b1] << 6) | (A[b0][b2] << 7) | (A[b1][b2] << 8)
                    s2 += Qm[lut[mA]][lut[mB]]
        sos_int += 36 * s2

        # (c) t=4 (1680 * 6 = 10080 splits -> mult 40320/10080 = 4)
        s4 = 0
        for x0 in range(8):
            Ax0 = A[x0]
            for x1 in range(8):
                if x1 == x0: continue
                Ax1 = A[x1]
                b0 = Ax0[x1]
                for x2 in range(8):
                    if x2 == x0 or x2 == x1: continue
                    Ax2 = A[x2]
                    b1 = b0 | (Ax0[x2] << 1) | (Ax1[x2] << 3)
                    for x3 in range(8):
                        if x3 == x0 or x3 == x1 or x3 == x2: continue
                        ti = mask4_to_t4[b1 | (Ax0[x3] << 2) | (Ax1[x3] << 4) | (Ax2[x3] << 5)]
                        if ti < 0: continue
                        Qm = Q_t4[ti]
                        if Qm is None: continue
                        lut = t4_luts[ti]
                        Ax3 = A[x3]
                        rem = [v for v in range(8) if v != x0 and v != x1 and v != x2 and v != x3]
                        att = [Ax0[v] | (Ax1[v] << 1) | (Ax2[v] << 2) | (Ax3[v] << 3) for v in rem]
                        for i0, i1, j0, j1 in splits4:
                            mA = att[i0] | (att[i1] << 4) | (A[rem[i0]][rem[i1]] << 8)
                            mB = att[j0] | (att[j1] << 4) | (A[rem[j0]][rem[j1]] << 8)
                            s4 += Qm[lut[mA]][lut[mB]]
        sos_int += 4 * s4

        # (d) t=6 (20160 ordered 6-tuples x 2 orders of {z1,z2} = 40320 -> mult 1, factor 2 since Q6 symmetric!)
        if any(q is not None for q in Q_t6):
            s6 = 0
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
                                    Qm = Q_t6[ti]
                                    if Qm is None: continue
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
                                    s6 += 2 * Qm[f1][f2]
            sos_int += s6

        val += Fraction(sos_int, SCALE * D2)

        # 3. Rooted K2 & E2 terms (scale 40320, 100% pure arbitrary-precision int!)
        k2_lhs = 0
        k2_rhs4 = 0
        she_lhs = 0
        she_rhs4 = 0  # scaled by 4 so (1/2 - e1)*(1/2 - e2) * 4 = (1 - 2*e1)*(1 - 2*e2) is EXACT INTEGER!
        v4_lhs = 0
        v4_rhs4 = 0
        v6_lhs = 0
        v6_rhs2 = 0
        ne_acc_i = 0
        for x1 in range(8):
            Ax1 = A[x1]
            for x2 in range(8):
                if x2 == x1: continue
                Ax2 = A[x2]
                rem6 = [v for v in range(8) if v != x1 and v != x2]
                if Ax1[x2]:
                    pats = [Ax1[v] + 2 * Ax2[v] for v in rem6]
                    for i1 in range(6):
                        y1 = rem6[i1]
                        Ay1 = A[y1]
                        py1 = pats[i1]
                        for i2 in range(6):
                            if i2 == i1: continue
                            y2 = rem6[i2]
                            is_e = Ay1[y2]
                            is_a1a2 = 1 if (is_e and ((py1 == 1 and pats[i2] == 2) or (py1 == 2 and pats[i2] == 1))) else 0
                            good_e = 1 if (is_e and not is_a1a2) else 0
                            r4 = [rem6[k] for k in range(6) if k != i1 and k != i2]
                            r4p = [pats[k] for k in range(6) if k != i1 and k != i2]
                            for a0, a1, b0, b1 in splits4:
                                fA = k2_4_lut[(r4p[a0], r4p[a1], A[r4[a0]][r4[a1]])]
                                fB = k2_4_lut[(r4p[b0], r4p[b1], A[r4[b0]][r4[b1]])]
                                qk = Q_k2_sos[fA][fB]
                                if qk != 0:
                                    k2_lhs += 4 * qk
                                    if good_e:
                                        k2_rhs4 += 4 * qk
                                pw1, pw2 = r4p[a0], r4p[a1]
                                qsh = Q_she_sos[pw1][pw2]
                                if qsh != 0:
                                    pz1, pz2 = r4p[b0], r4p[b1]
                                    if pz1 == 0 and pz2 == 0:
                                        she_lhs += 4 * qsh
                                    if good_e:
                                        e1_1 = 1 - (2 if pz1 == 1 else 0)
                                        e2_2 = 1 - (2 if pz2 == 2 else 0)
                                        e1_2 = 1 - (2 if pz2 == 1 else 0)
                                        e2_1 = 1 - (2 if pz1 == 2 else 0)
                                        she_rhs4 += 2 * qsh * (e1_1 * e2_2 + e1_2 * e2_1)
                else:
                    pats = [Ax1[v] + 2 * Ax2[v] for v in rem6]
                    inU = [1 if p > 0 else 0 for p in pats]
                    sval = [1 - 2 * u for u in inU]
                    for i1 in range(6):
                        y1 = rem6[i1]
                        Ay1 = A[y1]
                        u1 = inU[i1]
                        for i2 in range(6):
                            if i2 == i1: continue
                            y2 = rem6[i2]
                            is_e = Ay1[y2]
                            u2 = inU[i2]
                            same_side = 1 if (is_e and u1 == u2) else 0
                            both_U = 1 if (is_e and u1 == 1 and u2 == 1) else 0
                            good_v = 1 if (is_e and not both_U) else 0
                            du_sign = (1 if u1 == 0 else -1) if same_side else 0
                            r4 = [rem6[k] for k in range(6) if k != i1 and k != i2]
                            r4p = [pats[k] for k in range(6) if k != i1 and k != i2]
                            r4s = [sval[k] for k in range(6) if k != i1 and k != i2]
                            for a0, a1, b0, b1 in splits4:
                                fA = e2_4_lut[(r4p[a0], r4p[a1], A[r4[a0]][r4[a1]])]
                                fB = e2_4_lut[(r4p[b0], r4p[b1], A[r4[b0]][r4[b1]])]
                                pw1, pw2 = r4p[a0], r4p[a1]
                                s1, s2 = r4s[b0], r4s[b1]
                                ss4 = 4 * s1 * s2
                                # (c-i) E2 linear + (c-ii) E2 4x4 SOS (pure int!)
                                ne_acc_i += 4 * (ne_c1_i[fA] + nes_c1_i[pw1][pw2]) + ss4 * (ne_cs2_i[fA] + nes_cs2_i[pw1][pw2])
                                if is_e:
                                    ne_acc_i += 4 * (ne_crho_i[fA] + nes_crho_i[pw1][pw2]) + ss4 * (ne_crhos2_i[fA] + nes_crhos2_i[pw1][pw2])
                                    if same_side:
                                        ne_acc_i += 4 * (ne_crUD_i[fA] + nes_crUD_i[pw1][pw2]) + 2 * du_sign * (s1 + s2) * (ne_csr_i[fA] + nes_csr_i[pw1][pw2])
                                # (d-i) Vise V4 15x15 SOS
                                qv4 = Q_nev4_sos[fA][fB]
                                if qv4 != 0:
                                    v4_lhs += 4 * qv4
                                    if good_v:
                                        v4_rhs4 += 4 * qv4
                                # (d-ii) Vise V6 linear
                                yv6 = ne_v6_int[fA]
                                if yv6 != 0:
                                    pz1, pz2 = r4p[b0], r4p[b1]
                                    if pz1 == 0 and pz2 == 0:
                                        v6_lhs += 4 * yv6
                                    if good_v:
                                        e1_1 = 1 - (2 if pz1 in (1, 3) else 0)
                                        b_2 = 1 - (2 if pz2 == 2 else 0)
                                        e1_2 = 1 - (2 if pz2 in (1, 3) else 0)
                                        b_1 = 1 - (2 if pz1 == 2 else 0)
                                        v6_rhs2 += yv6 * (e1_1 * b_2 + e1_2 * b_1)

        val += (Fraction(k2_rhs4 + she_rhs4 + v4_rhs4 + 2 * v6_rhs2, 4) - 2 * beta * (k2_lhs + she_lhs + v4_lhs + v6_lhs)) / (SCALE * D2)
        val += Fraction(ne_acc_i, SCALE * L_ne)

        # 4. Vertex K1 constraints (scale 40320)
        v_acc = Fraction(0)
        if any(v != 0 for v in v_lin):
            for v in range(8):
                Av = A[v]
                rem7 = [u for u in range(8) if u != v]
                av_r = [Av[u] for u in rem7]
                for (a0, a1, a2), (b0, b1, b2, b3) in combos73:
                    w0, w1, w2 = rem7[a0], rem7[a1], rem7[a2]
                    m = av_r[a0] | (av_r[a1] << 1) | (av_r[a2] << 2) | (A[w0][w1] << 3) | (A[w0][w2] << 4) | (A[w1][w2] << 5)
                    yv = v_lin[k1_4_lut[m]]
                    if yv == 0:
                        continue
                    r4 = (rem7[b0], rem7[b1], rem7[b2], rem7[b3])
                    r4a = (av_r[b0], av_r[b1], av_r[b2], av_r[b3])
                    lhs_i = 0
                    rhs_i = 0
                    for i1 in range(4):
                        Ay1 = A[r4[i1]]
                        for i2 in range(4):
                            if i2 == i1: continue
                            is_e = Ay1[r4[i2]]
                            z = [p for p in range(4) if p != i1 and p != i2]
                            lhs_i += 2 * (1 - r4a[z[0]]) * (1 - r4a[z[1]])
                            if is_e:
                                rhs_i += (1 - 2 * r4a[z[0]]) + (1 - 2 * r4a[z[1]])
                    v_acc += yv * (6 * rhs_i - 48 * beta * lhs_i)
            val += v_acc / SCALE

        all_vals.append(val)
        if max_val is None or val > max_val:
            max_val = val
        if min_val is None or val < min_val:
            min_val = val

    assert max_val < 0, f"N=8 FAILED: max_val = {max_val}"
    if not return_all:
        print(f"  ALL 410 triangle-free 8-vertex graphs STRICTLY NEGATIVE!!")
        print(f"  Exact max L(H) = -{frac_dec(-max_val, 10)} < 0  (min = {frac_dec(min_val, 6)}) -> PASS!")
        print(f"  Exact rational eps = {-max_val}")
        return max_val
    return all_vals


def verify_n8_all_vals(cert_path):
    if cert_path not in _N8_VALS_CACHE:
        _N8_VALS_CACHE[cert_path] = verify_n8(cert_path, return_all=True)
    return _N8_VALS_CACHE[cert_path]


def ast_audit_self(path):
    with open(path, "r", encoding="utf-8") as f:
        src = f.read()
    tree = ast.parse(src, filename=path)
    float_lits = 0
    float_names = 0
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, type(1 / 2)):
            float_lits += 1
        if isinstance(node, ast.Name) and node.id == "float":
            float_names += 1
    assert float_lits == 0 and float_names == 0, f"AST audit failed: lits={float_lits}, names={float_names}"
    print(f"[AST Zero-Float Audit] {os.path.basename(path)}: float_literals=0, float_names=0 -> PASS")


if __name__ == "__main__":
    here = os.path.dirname(os.path.abspath(__file__))
    ast_audit_self(os.path.abspath(__file__))
    root = os.path.dirname(here)
    verify_n7(os.path.join(root, "certificates", "erdos128_n7_259_10000.json"))
    verify_n8(os.path.join(root, "certificates", "erdos128_n8_251_10000.json"))
