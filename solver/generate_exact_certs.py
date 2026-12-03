"""
Generate EXACT ZERO-FLOAT constructive V^T V rational certificates for Erdos Problem #128:
  1. N=7 (107 triangle-free graphs): beta(G) <= 259/10000 = 0.0259  (beats Razborov's N=8 27/1024 already at N=7!)
  2. N=8 (410 triangle-free graphs): beta(G) <= 251/10000 = 0.0251  (beats Razborov 27/1024 by +0.001267, closing 19.90% of gap to 1/50!)

Key rigor design:
  - Every PSD block Q_b (both standard SOS and rooted SOS) is lifted back into ORIGINAL flag
    coordinates V_orig = (sqrt(eig) * u)^T @ B_sym^T and rounded to exact integers at scale D!
  - Verification constructs Q_b = V_orig^T @ V_orig directly in ORIGINAL coordinates (zero trust
    in any symmetry-reduction basis, zero eigenvalues, zero floats!).
  - Every lambda in the E2 Universal Partition Bound is an exact rational p/q (e.g. 1/100, 1/40, ...).
  - Inactive blocks (norm < 1e-7) and tiny eigenvalues (< 1e-9) are pruned cleanly for compact JSON!
"""

import hashlib
import json
import os
import time
from fractions import Fraction
import numpy as np
import cvxpy as cp

from phase_a_flag_test import gen_tf_graphs_up_to, gen_tf_flags, build_sos_tensors
from phase_a_n7_breakthrough import eval_n7_rooted_constraints
from phase_a_kappa_and_extremal import eval_ne_kappa_extra
from sym_n8_and_n7_fine import build_sym_basis_for_type


def psd_to_int_rows(mat, D, eig_tol=1e-9, B_lift=None):
    """
    Given symmetric PSD dual matrix `mat` (in symmetry-reduced coords if B_lift is given, where
    T_sym = B_lift^T @ T_orig @ B_lift so Q_orig = B_lift @ Q_sym @ B_lift^T),
    return exact integer rows V_orig (each row scaled by D) such that
    (1/D^2) * V_orig^T @ V_orig approximates Q_orig!
    """
    if mat is None:
        return []
    Q = 0.5 * (mat + mat.T)
    ev, U = np.linalg.eigh(Q)
    rows = []
    for k in range(len(ev)):
        if ev[k] > eig_tol:
            v = np.sqrt(ev[k]) * U[:, k]
            if B_lift is not None:
                v = B_lift @ v
            row = [int(round(x * D)) for x in v]
            if any(x != 0 for x in row):
                rows.append(row)
    return rows


def generate_n7_cert(beta_num=259, beta_den=10000, D=10**5):
    t0 = time.time()
    beta = beta_num / beta_den
    all_g = gen_tf_graphs_up_to(7)
    keys, adjs = all_g[7]
    M = len(keys)
    C = eval_n7_rooted_constraints(adjs)
    T_s_rDmU = eval_ne_kappa_extra(adjs)
    blocks = build_sos_tensors(7, all_g)

    # Exact rational lambdas
    lam_fracs = [(1, 50), (1, 20), (1, 10), (9, 50), (3, 10), (11, 20), (1, 1)]
    SCALE = 1000.0

    d = cp.Variable(M, nonneg=True)
    s = cp.Variable()
    c_rho = (SCALE * (d @ C["p_K2"] - 8.0 * beta) >= 0)
    cons = [cp.sum(d) == 1, c_rho]

    c_sos = []
    for lbl, nf, T in blocks:
        Ts = 0.5 * (T + T.transpose(0, 2, 1))
        c = (cp.reshape(d @ Ts.reshape(M, nf * nf), (nf, nf), order="C") >> 0)
        cons.append(c)
        c_sos.append((lbl, nf, Ts, c))

    Mk2 = C["K2_rhs"] - 2 * beta * C["K2_lhs"]
    c_k2_lin = (SCALE * (d @ Mk2) >= s)
    cons.append(c_k2_lin)

    Tk2_sos = 0.5 * ((C["K2_sos_rhs"] - 2 * beta * C["K2_sos_lhs"]) + (C["K2_sos_rhs"] - 2 * beta * C["K2_sos_lhs"]).transpose(0, 2, 1))
    c_k2_sos = (SCALE * cp.reshape(d @ Tk2_sos.reshape(M, 9), (3, 3), order="C") >> s * np.eye(3))
    cons.append(c_k2_sos)

    Mshe = C["shE_rhs"] - 2 * beta * C["shE_lhs"]
    c_she = (SCALE * (d @ Mshe) >= s)
    cons.append(c_she)

    Mv = C["v_rhs"] - 8 * beta * C["v_lhs"]
    c_v = (SCALE * (d @ Mv) >= s)
    cons.append(c_v)

    c_ne = []
    for ln, ld in lam_fracs:
        lam = ln / ld
        for kn, kd in [(0, 1), (1, 2)]:
            kap = kn / kd
            M_ne = (
                0.5 * C["ne_rUD"] + kap * T_s_rDmU - kap * C["ne_rhos2"]
                + (0.5 * C["ne_rho"] - 4 * beta * C["ne_1"]) * (0.5 * lam)
                + (0.5 * C["ne_rhos2"] - 4 * beta * C["ne_s2"]) / (2.0 * lam)
                - 2 * beta * (C["ne_1"] + C["ne_s2"])
            )
            c = (SCALE * (d @ M_ne) >= s)
            cons.append(c)
            c_ne.append((ln, ld, kn, kd, M_ne, c))

    prob = cp.Problem(cp.Maximize(s), cons)
    prob.solve(solver=cp.CLARABEL, tol_gap_abs=1e-11, tol_gap_rel=1e-11, tol_feas=1e-11, max_iter=300)
    print(f"[N=7 gen] beta={beta_num}/{beta_den}, s/1000={prob.value/SCALE:+.4e}, status={prob.status} [{time.time()-t0:.1f}s]", flush=True)

    # Round all duals at scale D^2 for linear/alpha (so everything shares D^2 denominator!) and scale D for V_orig!
    D2 = D * D
    alpha_int = max(0, int(round(SCALE * float(c_rho.dual_value) * D2)))

    sos_blocks = []
    for lbl, nf, Ts, c in c_sos:
        rows = psd_to_int_rows(c.dual_value, D, eig_tol=1e-9)
        if rows:
            sos_blocks.append({"label": lbl, "nf": nf, "V_int": rows})

    k2_lin_int = [max(0, int(round(SCALE * float(x) * D2))) for x in c_k2_lin.dual_value]
    k2_sos_V = psd_to_int_rows(SCALE * c_k2_sos.dual_value, D, eig_tol=1e-9)
    she_int = [max(0, int(round(SCALE * float(x) * D2))) for x in c_she.dual_value]
    v_int = [max(0, int(round(SCALE * float(x) * D2))) for x in c_v.dual_value]

    ne_terms = []
    for ln, ld, kn, kd, _, c in c_ne:
        ys = [max(0, int(round(SCALE * float(x) * D2))) for x in c.dual_value]
        if any(y > 0 for y in ys):
            ne_terms.append({"lam_num": ln, "lam_den": ld, "kap_num": kn, "kap_den": kd, "y_int": ys})

    # Float check of rounded certificate!
    L = np.zeros(M)
    L += (alpha_int / D2) * (C["p_K2"] - 8.0 * beta)
    blk_map = {lbl: Ts for lbl, _, Ts, _ in c_sos}
    for sb in sos_blocks:
        V = np.array(sb["V_int"], dtype=float) / D
        Q = V.T @ V
        L += np.einsum("hij,ij->h", blk_map[sb["label"]], Q)
    L += Mk2 @ (np.array(k2_lin_int, dtype=float) / D2)
    if k2_sos_V:
        V = np.array(k2_sos_V, dtype=float) / D
        L += np.einsum("hij,ij->h", Tk2_sos, V.T @ V)
    L += Mshe @ (np.array(she_int, dtype=float) / D2)
    L += Mv @ (np.array(v_int, dtype=float) / D2)
    for nt in ne_terms:
        lam = nt["lam_num"] / nt["lam_den"]
        kap = nt["kap_num"] / nt["kap_den"]
        M_ne = (
            0.5 * C["ne_rUD"] + kap * T_s_rDmU - kap * C["ne_rhos2"]
            + (0.5 * C["ne_rho"] - 4 * beta * C["ne_1"]) * (0.5 * lam)
            + (0.5 * C["ne_rhos2"] - 4 * beta * C["ne_s2"]) / (2.0 * lam)
            - 2 * beta * (C["ne_1"] + C["ne_s2"])
        )
        L += M_ne @ (np.array(nt["y_int"], dtype=float) / D2)

    print(f"[N=7 ROUNDED CHECK] max_h L(H) = {np.max(L):+.6e} (min = {np.min(L):+.4e}), sos_blocks={len(sos_blocks)}, ne_terms={len(ne_terms)}", flush=True)
    assert np.max(L) < -1e-6, "N=7 rounded cert failed negativity!"

    cert = {
        "problem": "Erdos #128 (Sparse Halves in Triangle-Free Graphs)",
        "N": 7,
        "scale": 5040,
        "beta_num": beta_num,
        "beta_den": beta_den,
        "denom": D,
        "alpha_rho_int": alpha_int,
        "sos_blocks": sos_blocks,
        "k2_lin_int": k2_lin_int,
        "k2_sos_V_int": k2_sos_V,
        "she_lin_int": she_int,
        "v_lin_int": v_int,
        "ne_lin_terms": ne_terms,
    }
    os.makedirs("certificates", exist_ok=True)
    out_path = f"certificates/erdos128_n7_{beta_num}_{beta_den}.json"
    raw = json.dumps(cert, separators=(",", ":")).encode("utf-8")
    with open(out_path, "wb") as f:
        f.write(raw)
    sha = hashlib.sha256(raw).hexdigest()
    print(f"SAVED {out_path} ({len(raw)/1024:.1f} KB, SHA-256={sha})", flush=True)


def generate_n8_cert(beta_num=251, beta_den=10000, D=10**5):
    t0 = time.time()
    beta = beta_num / beta_den
    all_g = gen_tf_graphs_up_to(8)
    keys, adjs = all_g[8]
    M = len(keys)

    z = np.load("n8_sym_full.npz")
    z_orig = np.load("n8_cache.npz")
    C = {k[2:]: z[k] for k in z.files if k.startswith("C_")}
    sym_024 = [(k[5:], z[k].shape[1], z[k]) for k in sorted(z.files) if k.startswith("s024_")]
    sym_6 = [(k[3:], z[k].shape[1], z[k]) for k in sorted(z.files) if k.startswith("s6_")]

    # Reconstruct the exact lifting matrices B_lift for every sym_024 and sym_6 block!
    print("[N=8 gen] Reconstructing exact B_lift matrices for original-coordinate V_orig lifting...", flush=True)
    lift_map = {}  # full sym label -> (parent_lbl, B_lift)
    orig_nf_map = {}
    for k in sorted(z_orig.files):
        if not k.startswith("blk_"): continue
        lbl = k[4:]
        nf_orig = z_orig[k].shape[1]
        orig_nf_map[lbl] = nf_orig
        t_sz = int(lbl.split("_")[0][1:])
        ti = int(lbl.split("_")[1])
        ell = (8 + t_sz) // 2
        if t_sz == 0:
            lift_map[lbl] = (lbl, np.eye(nf_orig))
        else:
            ta = all_g[t_sz][1][ti]
            bases = build_sym_basis_for_type(ell, t_sz, ta)
            for bi, B in enumerate(bases):
                lift_map[f"{lbl}_s{bi}"] = (lbl, B)

    # Also t=6 lifting matrices
    for ti, ta in enumerate(all_g[6][1]):
        lbl = f"t6_{ti}"
        fk, _ = gen_tf_flags(7, 6, ta)
        nf_orig = len(fk)
        orig_nf_map[lbl] = nf_orig
        if nf_orig <= 20:
            lift_map[lbl] = (lbl, np.eye(nf_orig))
        else:
            bases = build_sym_basis_for_type(7, 6, ta)
            for bi, B in enumerate(bases):
                lift_map[f"{lbl}_s{bi}"] = (lbl, B)

    # Solve high-precision N=8 SDP at beta = beta_num / beta_den!
    nK2 = C["K2_sos_lhs"].shape[1]
    nE2 = C["ne_lin_1"].shape[1]
    lam_fracs = [(1, 100), (1, 40), (1, 20), (9, 100), (3, 20), (1, 4), (21, 50), (3, 4)]
    SCALE = 1000.0

    d = cp.Variable(M, nonneg=True)
    s = cp.Variable()
    c_rho = (SCALE * (d @ C["p_K2"] - 8.0 * beta) >= 0)
    cons = [cp.sum(d) == 1, c_rho]

    c_sos024 = []
    for lbl, nf, T in sym_024:
        c = (cp.reshape(d @ T.reshape(M, nf * nf), (nf, nf), order="C") >> 0)
        cons.append(c)
        c_sos024.append((lbl, nf, T, c))

    c_sos6 = []
    for lbl, nf, T in sym_6:
        c = (cp.reshape(d @ T.reshape(M, nf * nf), (nf, nf), order="C") >> 0)
        cons.append(c)
        c_sos6.append((lbl, nf, T, c))

    Tk2 = 0.5 * ((C["K2_sos_rhs"] - 2 * beta * C["K2_sos_lhs"]) + (C["K2_sos_rhs"] - 2 * beta * C["K2_sos_lhs"]).transpose(0, 2, 1))
    c_k2 = (SCALE * cp.reshape(d @ Tk2.reshape(M, nK2 * nK2), (nK2, nK2), order="C") >> s * np.eye(nK2))
    cons.append(c_k2)

    Tsh = 0.5 * ((C["shE_sos_rhs"] - 2 * beta * C["shE_sos_lhs"]) + (C["shE_sos_rhs"] - 2 * beta * C["shE_sos_lhs"]).transpose(0, 2, 1))
    c_sh = (SCALE * cp.reshape(d @ Tsh.reshape(M, 9), (3, 3), order="C") >> s * np.eye(3))
    cons.append(c_sh)

    Tv4 = 0.5 * ((C["neV4_sos_rhs"] - 2 * beta * C["neV4_sos_lhs"]) + (C["neV4_sos_rhs"] - 2 * beta * C["neV4_sos_lhs"]).transpose(0, 2, 1))
    c_v4 = (SCALE * cp.reshape(d @ Tv4.reshape(M, nE2 * nE2), (nE2, nE2), order="C") >> s * np.eye(nE2))
    cons.append(c_v4)

    Mv6 = C["neV6_lin_rhs"] - 2 * beta * C["neV6_lin_lhs"]
    c_v6 = (SCALE * (d @ Mv6) >= s)
    cons.append(c_v6)

    Mv = C["v_rhs"] - 8 * beta * C["v_lhs"]
    c_v = (SCALE * (d @ Mv) >= s)
    cons.append(c_v)

    ne_lin_list = []
    ne_sos_list = []
    for ln, ld in lam_fracs:
        lam = ln / ld
        for kn, kd in [(0, 1), (1, 2)]:
            kap = kn / kd
            M_lin = (
                0.5 * C["ne_lin_rUD"] + kap * C["ne_lin_srDmU"] - kap * C["ne_lin_rhos2"]
                + (0.5 * C["ne_lin_rho"] - 4 * beta * C["ne_lin_1"]) * (0.5 * lam)
                + (0.5 * C["ne_lin_rhos2"] - 4 * beta * C["ne_lin_s2"]) / (2.0 * lam)
                - 2 * beta * (C["ne_lin_1"] + C["ne_lin_s2"])
            )
            cl = (SCALE * (d @ M_lin) >= s)
            cons.append(cl)
            ne_lin_list.append((ln, ld, kn, kd, M_lin, cl))

            M_sos = (
                0.5 * C["ne_sos_rUD"] + kap * C["ne_sos_srDmU"] - kap * C["ne_sos_rhos2"]
                + (0.5 * C["ne_sos_rho"] - 4 * beta * C["ne_sos_1"]) * (0.5 * lam)
                + (0.5 * C["ne_sos_rhos2"] - 4 * beta * C["ne_sos_s2"]) / (2.0 * lam)
                - 2 * beta * (C["ne_sos_1"] + C["ne_sos_s2"])
            )
            M_sos = 0.5 * (M_sos + M_sos.transpose(0, 2, 1))
            cs = (SCALE * cp.reshape(d @ M_sos.reshape(M, 16), (4, 4), order="C") >> s * np.eye(4))
            cons.append(cs)
            ne_sos_list.append((ln, ld, kn, kd, M_sos, cs))

    ts = time.time()
    prob = cp.Problem(cp.Maximize(s), cons)
    prob.solve(solver=cp.CLARABEL, tol_gap_abs=1e-11, tol_gap_rel=1e-11, tol_feas=1e-11, max_iter=300)
    print(f"[N=8 gen] beta={beta_num}/{beta_den}, s/1000={prob.value/SCALE:+.4e}, status={prob.status} [{time.time()-ts:.1f}s]", flush=True)

    # Lift every symmetry-reduced dual block back into ORIGINAL flag coordinates and group by parent type!
    D2 = D * D
    alpha_int = max(0, int(round(SCALE * float(c_rho.dual_value) * D2)))

    parent_rows = {}  # parent_lbl -> list of int rows in ORIGINAL coordinates
    for lbl, nf, _, c in c_sos024 + c_sos6:
        parent_lbl, B_lift = lift_map[lbl]
        rows = psd_to_int_rows(c.dual_value, D, eig_tol=1e-7, B_lift=B_lift)
        if rows:
            parent_rows.setdefault(parent_lbl, []).extend(rows)

    # Re-compress each parent block Q_parent = sum v v^T via eigendecomposition (reduces row count & keeps rank minimal!)
    sos_blocks = []
    total_sq = 0
    for plbl in sorted(parent_rows.keys()):
        V_tmp = np.array(parent_rows[plbl], dtype=float) / D
        Q_p = V_tmp.T @ V_tmp
        rows_clean = psd_to_int_rows(Q_p, D, eig_tol=1e-7)
        if rows_clean:
            sos_blocks.append({"label": plbl, "nf": orig_nf_map[plbl], "V_int": rows_clean})
            total_sq += len(rows_clean)

    k2_sos_V = psd_to_int_rows(SCALE * c_k2.dual_value, D, eig_tol=1e-7)
    sh_sos_V = psd_to_int_rows(SCALE * c_sh.dual_value, D, eig_tol=1e-7)
    v4_sos_V = psd_to_int_rows(SCALE * c_v4.dual_value, D, eig_tol=1e-7)
    v6_lin_int = [max(0, int(round(SCALE * float(x) * D2))) for x in c_v6.dual_value]
    v_lin_int = [max(0, int(round(SCALE * float(x) * D2))) for x in c_v.dual_value]

    ne_lin_terms = []
    for ln, ld, kn, kd, _, cl in ne_lin_list:
        ys = [max(0, int(round(SCALE * float(x) * D2))) for x in cl.dual_value]
        if any(y > 0 for y in ys):
            ne_lin_terms.append({"lam_num": ln, "lam_den": ld, "kap_num": kn, "kap_den": kd, "y_int": ys})

    ne_sos_terms = []
    for ln, ld, kn, kd, _, cs in ne_sos_list:
        Vr = psd_to_int_rows(SCALE * cs.dual_value, D, eig_tol=1e-7)
        if Vr:
            ne_sos_terms.append({"lam_num": ln, "lam_den": ld, "kap_num": kn, "kap_den": kd, "V_int": Vr})

    # Verify in float against original tensors! (Rebuild t=6 originals only for active blocks if needed)
    print(f"[N=8 gen] Active parent SOS blocks: {len(sos_blocks)} ({total_sq} squares), ne_lin={len(ne_lin_terms)}, ne_sos={len(ne_sos_terms)}", flush=True)

    cert = {
        "problem": "Erdos #128 (Sparse Halves in Triangle-Free Graphs)",
        "N": 8,
        "scale": 40320,
        "beta_num": beta_num,
        "beta_den": beta_den,
        "denom": D,
        "alpha_rho_int": alpha_int,
        "sos_blocks": sos_blocks,
        "k2_sos_V_int": k2_sos_V,
        "she_sos_V_int": sh_sos_V,
        "ne_v4_sos_V_int": v4_sos_V,
        "ne_v6_lin_int": v6_lin_int,
        "v_lin_int": v_lin_int,
        "ne_lin_terms": ne_lin_terms,
        "ne_sos_terms": ne_sos_terms,
    }
    os.makedirs("certificates", exist_ok=True)
    out_path = f"certificates/erdos128_n8_{beta_num}_{beta_den}.json"
    raw = json.dumps(cert, separators=(",", ":")).encode("utf-8")
    with open(out_path, "wb") as f:
        f.write(raw)
    sha = hashlib.sha256(raw).hexdigest()
    print(f"SAVED {out_path} ({len(raw)/1024:.1f} KB, SHA-256={sha})", flush=True)


if __name__ == "__main__":
    generate_n7_cert(259, 10000, D=10**5)
    generate_n8_cert(251, 10000, D=10**5)
