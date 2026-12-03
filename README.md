# Erdős Problem #128: Breaking the Clebsch Barrier on Sparse Halves in Triangle-Free Graphs

[![Lean 4 & Zero-Float Certificate CI](https://github.com/lluiseriksson/erdos-128-sparse-halves/actions/workflows/ci.yml/badge.svg)](https://github.com/lluiseriksson/erdos-128-sparse-halves/actions/workflows/ci.yml)

**Unconditional improvement on Erdős's 1975 Sparse-Half Conjecture (Erdős Problem #128 / Justin Sun Prize `JSP-000134`):**

> **Theorem (All $n \ge 1$, zero $n_0$ threshold).** Every finite triangle-free graph $G$ on $n \ge 1$ vertices contains an induced subgraph on $\lfloor n/2 \rfloor$ vertices with at most
> $$\frac{251}{10000}\,n^2 \;=\; 0.0251\,n^2$$
> edges (and already $\le \frac{259}{10000}\,n^2 = 0.0259\,n^2$ at flag-algebra order $N = 7$).

This improves Alexander Razborov's 2022 record $\beta(G) \le \frac{27}{1024} = 0.0263671875$ (*Sbornik: Mathematics* **213**(1):109–128, 2022; `arXiv:2104.09406v2`, $N=8$ flag algebras) by **$\frac{811}{640000} = 0.0012671875$**, closing **$19.90\%$** ($\frac{811}{4075}$) of the entire remaining gap to Erdős's conjectured $\frac{1}{50} = 0.0200$.

## Key Mathematical Discovery: The Universal Partition Theorem

Razborov's 2022 bound relied on 1-edge-seeded halves ($A_1 = N(x_1)$, $A_2 = N(x_2)$), which give $2\beta \le \frac{1}{4}(\rho - e(A_1, A_2))$ and stall at $\frac{27}{1024}$ on the Clebsch graph ($\rho = \frac{5}{16}$, $e(A_1, A_2) = \frac{13}{128}$).

For **any** partition $V = U \sqcup D$ with $u = |U|/n \in [0, 1]$ and any parameter $\kappa \in [0, \tfrac{1}{2}]$, our **Universal Partition Theorem** unifies the $u \le \tfrac{1}{2}$ and $u \ge \tfrac{1}{2}$ regimes with zero case split:
$$2\beta\bigl(1 + (1-2u)^2\bigr) \;\le\; \frac{1}{2}(r_U + r_D) + \kappa(1-2u)(r_D - r_U) - \kappa(1-2u)^2\rho + \Bigl(\frac{\rho}{2} - 4\beta\Bigr)|1-2u|.$$

In the nontrivial density regime $\rho \ge 8\beta$ (the complementary regime $\rho \le 8\beta$ is immediately resolved by the uniform half $\mu \equiv \frac{1}{2}$), applying AM-GM $|s| \le \frac{s^2}{2\lambda} + \frac{\lambda}{2}$ ($\lambda > 0$) to the union of neighborhoods $U = N(x_1) \cup N(x_2)$ of a **non-edge** $(x_1, x_2) \in E_2$ yields an exact degree-6 polynomial flag-algebra inequality family. On the Clebsch graph, this single non-edge family breaks the $\frac{27}{1024}$ barrier down to **$\frac{3}{128} = 0.0234375$**. Combined with the **Non-Edge Disjoint-Neighborhood Vise** on $A_1 = N(x_1), A_2 = N(x_2)\setminus N(x_1)$ and the sharpened $K_2$ and $K_1$ bounds, exact flag-algebra SDP certificates yield:

| Certificate | Order $N$ | Graphs | Bound $\beta$ | Exact Margin $\varepsilon = -\max_H \mathcal{L}(H)$ | SHA-256 |
|---|---:|---:|---:|---:|---|
| [`erdos128_n7_259_10000.json`](certificates/erdos128_n7_259_10000.json) | $7$ | $107$ | $\frac{259}{10000} = 0.0259$ | $\frac{111141502497043}{137500000000000000} \approx 8.083 \times 10^{-4}$ | `7d8805ee...54bb74` |
| [`erdos128_n8_251_10000.json`](certificates/erdos128_n8_251_10000.json) | $8$ | $410$ | $\frac{251}{10000} = 0.0251$ | $\frac{191457020617963}{315000000000000000} \approx 6.078 \times 10^{-4}$ | `1880ac35...d14eee` |

Because the strict margin $\varepsilon > 0$ holds on every graph and balanced blow-ups preserve both $\rho$ and $\beta$, applying the inequality to $\lim_{m \to \infty} G[m]$ together with **exact pipage rounding** yields an actual $\lfloor n/2 \rfloor$-vertex subset with $\le \frac{251}{10000} n^2$ edges for **every $n \ge 1$** (even or odd).

## Verification Architecture

1. **AST-Audited Pure-Stdlib Zero-Float Verifier ([`verify/verify_zero_float.py`](verify/verify_zero_float.py)):**
   - Self-audits its own AST for `0` float literals and `0` references to `float`.
   - Generates all $107$ ($N=7$) and $410$ ($N=8$) triangle-free graphs from scratch.
   - Forms every PSD matrix constructively as $Q = V^\top V$ in exact original flag coordinates (`1,685` SOS + `88` rooted-SOS squares at $N=8$).
   - Verifies strict negativity $\mathcal{L}(H) \le -\varepsilon < 0$ on every graph in exact arbitrary-precision `int`/`Fraction` arithmetic (~25 seconds).
2. **Independent Cross-Verifier & Exact Extremal Graphon Soundness Suite ([`verify/verify_cross_and_graphons.py`](verify/verify_cross_and_graphons.py)):**
   - Cross-checks OEIS `A006785(1..8)` and Read & Wilson's Graph Atlas (`networkx.graph_atlas_g()`) 1-to-1 at $N=7$, plus VF2 pairwise non-isomorphism on all $410$ graphs at $N=8$.
   - Verifies exact nonnegativity of every individual constraint family on $C_5$, Petersen, and Clebsch at their true $\beta$.
   - Proves **bit-for-bit exact `Fraction` equality** (`sum_H p(H, W) L_per_graph(H) == L_direct_graphon(W)`) on both $C_5$ and an asymmetric 6-vertex blow-up `Asym_C5_6v`, ruling out any normalization or sign error across all 48 SOS blocks and all 8 constraint families.
3. **Lean 4.31.0 Formalization of All Analytical Bridges ([`Erdos128/`](Erdos128/)):**
   - Zero `sorry`, zero `admit`, zero `native_decide`, standard axioms only (`propext`, `Classical.choice`, `Quot.sound`).
   - Formalizes `uniform_half_bound`, `blowup_triangle_free`, `blowup_edgeDensity_eq`, `blowup_hasSparseHalfBound_iff`, `pipage_rounding_exists_half_subset` (all $n \ge 1$, even & odd), `exists_sparse_half_subset`, `partition_two_bounds_le_half`, `vertex_neighborhood_bound`, `universal_partition_bound_exact`, `universal_partition_amgm_bound`, `disjoint_indep_seeded_bounds`, `ramanujan_quartic_abs_bound`, and all exact rational record comparisons.

## Quick Reproduction

```bash
# 1. AST-audited zero-float verification of both N=7 and N=8 exact rational certificates (~25s)
python3 verify/verify_zero_float.py

# 2. Independent Atlas, VF2, graphon soundness, and bit-for-bit unlabeling identity audit
python3 verify/verify_cross_and_graphons.py

# 3. Build Lean 4.31.0 formalization and audit axioms
lake build && lake env lean CheckAxioms.lean
```

## License

MIT License — see [LICENSE](LICENSE).
